# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
import asyncio
import re

from app.config import settings
from app.core import cache, embeddings, rerank
from app.core.execution import trace_span
from app.kb import milvus_client

_CLAUSE = re.compile(r"[,，;；?？。]")
_MIN_CLAUSE = 4          # 太短的碎片(「怎么办」)当不了子查询


def split_clauses(query: str) -> list[str]:
    """把一问多意图的问题按标点拆成子句;拆不出两条就原样返回一条。

    「我在新疆下单 80 块钱,运费怎么算,会员的免运费能不能抵」这种一句话问三件事的,
    整句去检索时向量会被主语义带跑,只有一个意图能挤进前排。拆开各查一遍再轮转合并,
    每个意图都能占到名额。注意这招得配精排:子句各自的第一名要够准,合并才有意义,
    没有精排的单路检索拆完反而更吵(评估集实测:重排 +0.02、其余三路 -0.04 到 -0.06)。
    """
    parts = [p.strip() for p in _CLAUSE.split(query) if len(p.strip()) >= _MIN_CLAUSE]
    return parts if len(parts) >= 2 else [query]


def _merge_round_robin(lists: list[list[dict]]) -> list[dict]:
    """各子句轮流出一条,按 chunk id 去重;同一小节只留最靠前的那条,重复的挪到后面。"""
    out, seen_id, seen_sec, tail = [], set(), set(), []
    for i in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if i >= len(lst):
                continue
            h = lst[i]
            key = h.get("id") or (h.get("section_path", ""), h.get("question", ""))
            if key in seen_id:
                continue
            seen_id.add(key)
            sec = h.get("section_path") or ""
            if sec in seen_sec:
                tail.append(h)
            else:
                seen_sec.add(sec)
                out.append(h)
    return out + tail


def arrange_head_tail(items: list) -> list:
    """最相关放首、次相关放尾,其余按序居中(缓解 lost-in-the-middle)。"""
    if len(items) <= 2:
        return items
    return [items[0], *items[2:], items[1]]


async def warmup_knowledge() -> bool:
    """Probe an actual indexed question, so domain-specific corpora can start.

    An unrelated hardcoded query can return no hits from a healthy collection.
    No embedding/rerank/model call belongs in startup readiness.
    """
    def sample():
        client = milvus_client.get_client()
        name = settings.retrieval_collection
        milvus_client.ensure_collection(client, name)
        rows = client.query(name, filter="id >= 0", output_fields=["question"], limit=1)
        return rows[0].get("question") if rows else None
    question = await milvus_client.acall(sample)
    if not isinstance(question, str) or not question.strip():
        return False
    hits = await search_knowledge(question, strategy="bm25", top_k=1, split=False, use_cache=False)
    return bool(hits)


async def search_knowledge(
    query: str, strategy: str = "hybrid_rerank", top_k: int | None = None,
    category: str | None = None, client=None, collection: str | None = None,
    bm25_text: str | None = None, split: bool = True, use_cache: bool = True,
) -> list[dict]:
    """strategy: vector | bm25 | hybrid | hybrid_rerank。
    返回最终排序的 hit(hybrid_rerank 含 rerank_score);不做首尾组装(调用侧按需)。

    query:dense 向量化与重排用的标准问法。bm25_text:BM25/sparse 检索文本(默认同 query);
    调用侧传入「标准问法 + 同义词扩展」只作用于 BM25 一侧,不污染 dense query(spec §2)。

    所有 Milvus 同步调用(建集合/检索)经 milvus_client.acall 固定到专用单线程执行,
    客户端也在该线程惰性创建 —— 规避 gRPC 客户端跨线程共享在 async server 下的间歇空返回。
    """
    collection = collection or settings.retrieval_collection
    top_k = top_k or settings.rerank_top_k
    bt = bm25_text or query  # BM25 检索文本;dense 始终用干净的 query

    clauses = split_clauses(query) if split and settings.subquery_split else [query]
    cacheable = settings.cache_enabled and use_cache and client is None
    if len(clauses) == 1:
        if cacheable:
            return await cache.cached_retrieval(
                collection=collection, strategy=strategy, top_k=top_k, category=category,
                query=query, bm25_text=bt,
                loader=lambda: _search_leaf(query, strategy, top_k, category, client, collection, bt))
        return await _search_leaf(query, strategy, top_k, category, client, collection, bt)

    unique = list(dict.fromkeys(clauses))
    keys = {}
    results = {}
    semaphore = asyncio.Semaphore(settings.subquery_max_concurrency)

    if cacheable:
        version = await cache.get_kb_version(collection)

        async def lookup(c):
            async with semaphore:
                key, hits = await cache.lookup_retrieval(
                    version=version, collection=collection, strategy=strategy, top_k=top_k,
                    category=category, query=c, bm25_text=c)
                keys[c] = key
                if hits is not None:
                    results[c] = hits

        await _gather_cancel_on_error(lookup(c) for c in unique)

    missing = [c for c in unique if c not in results]
    vectors = {}
    if missing and strategy in ("vector", "hybrid", "hybrid_rerank"):
        async with trace_span("rag_embedding", {"batch_size": len(missing)}):
            vectors = dict(zip(missing, await embeddings.embed_texts(missing), strict=True))

    async def retrieve(c):
        async with semaphore:
            return await cache.load_retrieval(
                keys.get(c), lambda: _search_leaf(c, strategy, top_k, category, client, collection,
                                                  c, precomputed_vector=vectors.get(c)))

    fetched = await _gather_cancel_on_error(retrieve(c) for c in missing)
    results.update(zip(missing, fetched))
    # 按原始子句顺序轮转，重复子句复用结果，不按完成顺序排序。
    return _merge_round_robin([results[c] for c in clauses])[:top_k]


async def _gather_cancel_on_error(coros):
    """gather 默认会让兄弟任务继续运行；失败或取消后先收尾再传播原异常。"""
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _search_leaf(query: str, strategy: str, top_k: int, category: str | None,
                       client, collection: str, bt: str,
                       precomputed_vector: list[float] | None = None) -> list[dict]:
    vec = precomputed_vector
    if strategy != "bm25" and vec is None:
        async with trace_span("rag_embedding", {"batch_size": 1}):
            vec = await embeddings.embed_query(query)

    def work():
        c = client or milvus_client.get_client()
        milvus_client.ensure_collection(c, collection=collection)
        if strategy == "bm25":
            return milvus_client.bm25_search(c, bt, top_k, category, collection)
        if strategy == "vector":
            return milvus_client.dense_search(c, vec, top_k, category, collection)
        return milvus_client.hybrid_search(
            c, vec, bt, settings.recall_top_k, settings.recall_top_k, category, collection)

    async with trace_span("rag_milvus", {"top_k": top_k}):
        hits = await milvus_client.acall(work)
    if strategy in ("bm25", "vector"):
        return hits
    if strategy == "hybrid":
        return hits[:top_k]

    docs = [f"{h['question']} {h['answer']}" for h in hits]
    async with trace_span("rag_rerank", {"hit_count": len(hits)}):
        ranked = await rerank.rerank(query, docs, top_n=top_k)
    return [{**hits[idx], "rerank_score": score} for idx, score in ranked]
