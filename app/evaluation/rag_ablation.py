"""Isolated synthetic retrieval benchmark. Local scores are not provider metrics."""
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from app.core.rag_merge import _merge_round_robin, split_clauses

DATA = Path(__file__).resolve().parents[2] / "data" / "rag_ablation"
BUCKETS = {"exact_policy": 20, "semantic_paraphrase": 20, "multi_intent": 16,
           "conditional_edge": 12, "unanswerable": 12}
STRATEGIES = ("bm25", "vector", "hybrid_rrf", "hybrid_rerank", "hybrid_rerank_split")
# Fixed defaults on different score scales, not optimized against relevance labels.
LOCAL_THRESHOLDS = dict(zip(STRATEGIES, (5.0, 0.22, 0.030, 0.24, 0.24)))
ONLINE_THRESHOLDS = dict(zip(STRATEGIES, (5.0, 0.55, 0.030, 0.30, 0.30)))
RANKS = ("recall@3", "recall@5", "mrr@5", "ndcg@5")


def load_dataset(root=DATA):
    root = Path(root)
    meta = json.loads((root / "manifest.json").read_bytes())
    if (meta.get("version") != "rag-ablation-v1" or meta.get("buckets") != BUCKETS
            or meta.get("query_count") != 80 or not 36 <= meta.get("corpus_count", 0) <= 48):
        raise ValueError("invalid manifest")

    def read(name):
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta.get("sha256", {}).get(name):
            raise ValueError(f"sha256 mismatch: {name}")
        return raw.decode("utf8")

    docs = json.loads(read("corpus.json"))
    rows = [json.loads(line) for line in read("queries.jsonl").splitlines()]
    ids = {d["id"] for d in docs}
    if len(docs) != meta["corpus_count"] or len(ids) != len(docs):
        raise ValueError("corpus count or duplicate id")
    for doc in docs:
        if not all(isinstance(doc.get(k), str) and doc[k].strip()
                   for k in ("id", "category", "section_path", "question", "answer")):
            raise ValueError("invalid document")
        for key in ("keywords", "tags"):
            if not isinstance(doc.get(key), list) or not doc[key] or not all(
                    isinstance(x, str) and x.strip() for x in doc[key]):
                raise ValueError("invalid keywords or tags")
    if (len(rows) != 80 or len({q["id"] for q in rows}) != 80
            or len({q["query"] for q in rows}) != 80 or Counter(q["bucket"] for q in rows) != BUCKETS):
        raise ValueError("query distribution or duplicate")
    for q in rows:
        grades = q["relevant_ids"]
        if not all(isinstance(q[k], str) and q[k].strip() for k in ("id", "query")):
            raise ValueError("invalid query")
        if q["answerable"] is not (q["bucket"] != "unanswerable"):
            raise ValueError("invalid answerability")
        if not q["answerable"]:
            if grades != []:
                raise ValueError("unanswerable relevant_ids")
        elif (not isinstance(grades, dict) or not grades or not set(grades) <= ids
              or any(type(g) is not int or not 1 <= g <= 3 for g in grades.values())
              or (q["bucket"] == "multi_intent" and len(grades) < 2)):
            raise ValueError("invalid relevant_ids")
    return docs, rows


def ranking_metrics(ranked, grades):
    seen = set()
    gains = []
    for doc_id in ranked[:5]:
        gains.append(grades.get(doc_id, 0) if doc_id not in seen else 0)
        seen.add(doc_id)

    def dcg(values):
        return sum((2**v - 1) / math.log2(i + 2) for i, v in enumerate(values))

    ideal = dcg(sorted(grades.values(), reverse=True)[:5])
    return {"recall@3": sum(bool(v) for v in gains[:3]) / len(grades),
            "recall@5": sum(bool(v) for v in gains) / len(grades),
            "mrr@5": next((1/i for i, v in enumerate(gains, 1) if v), 0.0),
            "ndcg@5": dcg(gains) / ideal}


def prf(tp, fp, fn):
    return {"precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2*tp / (2*tp + fp + fn) if tp + fp + fn else 0.0}


def _aggregate(samples):
    times = sorted(s["ms"] for s in samples)
    ranked = [s["ranking"] for s in samples if s["answerable"]]
    counts = Counter((s["answerable"], s["predicted"]) for s in samples)
    fp, fn = counts[False, True], counts[True, False]
    return {"count": len(samples), "answerable_count": len(ranked),
            **{k: mean(r[k] for r in ranked) if ranked else None for k in RANKS},
            "answerability": prf(counts[True, True], fp, fn),
            "refusal": prf(counts[False, False], fn, fp),
            "p50_ms": times[math.ceil(len(times)*.50)-1],
            "p95_ms": times[math.ceil(len(times)*.95)-1]}


def _sample(q, hits, elapsed, threshold):
    ids = [str(h["id"]) for h in hits]
    scores = [h["score"] for h in hits]
    return {"id": q["id"], "bucket": q["bucket"], "answerable": q["answerable"],
            "predicted": bool(scores) and max(scores) >= threshold, "ms": elapsed,
            "ids": ids, "scores": scores,
            "ranking": ranking_metrics(ids, q["relevant_ids"]) if q["answerable"] else None}


def _report(samples, threshold):
    return {"threshold": threshold, "overall": _aggregate(samples),
            "buckets": {b: _aggregate([s for s in samples if s["bucket"] == b]) for b in BUCKETS},
            "samples": samples}


# Domain lexicon shared across the entire corpus. No access to query IDs or grades.
_CONCEPTS = [group.split() for group in (
    "退货 退掉 退回 反悔 后悔 不想要 无理由", "开箱 拆开 撕开 外包装 外箱 快递盒 纸箱",
    "定制 刻字 刻了 定做", "破损 损坏 碎 裂", "拍照 拍点 照片 举证 证据",
    "寄回 寄走 回寄 退件 审核通过", "运费 邮费 配送费 快递费", "普通地区 非偏远",
    "承担 谁出 算谁 谁负责 谁来出", "退款 打回 原路 退到 钱款", "换货 换新 调个",
    "缺货 没货 库存不足", "包邮 免邮 免运费 凑单", "新疆 西藏 偏远", "实付 折后 实际支付",
    "跨店 拼单 两家 两个店 不同店铺 铺子", "地址 改址 改地方 填成 拦截", "预售 预订",
    "金卡 会员", "优惠券 满减券 用券 退券", "积分 攒的分", "到期 失效 作废 清零 有效期 过期",
    "抵扣 抵现 折抵 封顶 抵掉", "等级 哪一级 权益 待遇", "收纳盒 盒子 文具",
    "尺寸 长宽高 大小 多大", "材质 材料 做的", "库存 余量 剩几个", "售价 多少钱 现价 价格",
    "发票 电子票 开票 报销", "抬头 公司 企业 单位 税号", "红冲 重开 写错 改票",
    "保修 质保 免费维修", "进水 进液 摔坏 跌落 掉水", "保修卡 小卡片 购买证明 网购记录",
    "换件 部件 更换零件", "物流 快递 包裹 查件", "停滞 没更新 无更新 没有新扫描",
    "签收 没收到 未收到 没见着 代收 取走", "丢件 遗失 丢失", "赔付 理赔 赔偿",
    "期限 几天 多久 最迟", "容量 毫升 容积", "充电 接口 电源 供电")]


def _terms(text):
    return re.findall(r"[a-z]+[0-9]*|[0-9]+", text.lower()) + [
        m[1] for m in re.finditer(r"(?=([\u4e00-\u9fff]{2}))", text)]


def _vector(text):
    values = dict.fromkeys(_terms(text), 1.0)
    values.update({"char:" + c: 0.35 for c in text if "\u4e00" <= c <= "\u9fff"})
    for i, terms in enumerate(_CONCEPTS):
        if any(t in text for t in terms):
            values[f"concept:{i}"] = 3.0
    norm = math.sqrt(sum(v*v for v in values.values())) or 1
    return {k: v/norm for k, v in values.items()}


class LocalIndex:
    def __init__(self, docs):
        self.docs = docs
        texts = [" ".join([d["question"], d["answer"], *d["keywords"]]) for d in docs]
        self.tf = [Counter(_terms(t)) for t in texts]
        self.avg = mean(t.total() for t in self.tf)
        df = Counter(t for row in self.tf for t in row)
        self.idf = {t: math.log(1 + (len(docs)-n+.5)/(n+.5)) for t, n in df.items()}
        self.vecs = [_vector(t) for t in texts]
        self.focus = [_vector(d["question"] + " " + " ".join(d["keywords"])) for d in docs]

    def _bm25(self, query):
        scores = []
        terms = sorted(set(_terms(query)))
        for row in self.tf:
            k = 1.2 * (.25 + .75 * row.total() / self.avg)
            scores.append(sum(self.idf[t] * row[t] * 2.2 / (row[t] + k)
                              for t in terms if t in row))
        return scores

    def search(self, query, strategy, *, context=None):
        if strategy == "hybrid_rerank_split":
            clauses = split_clauses(query)
            if len(clauses) > 1:
                # A clause can be elliptical. Keep the whole utterance as context for
                # local reranking; recall and interleaving still operate per clause.
                context = _vector(query)
                return _merge_round_robin([self.search(c, "hybrid_rerank", context=context)
                                           for c in clauses])[:5]
        lexical = self._bm25(query) if strategy != "vector" else None
        vector = _vector(query) if strategy != "bm25" else None

        def cosine(doc, source=vector):
            return sum(v * doc.get(k, 0) for k, v in source.items())

        dense = [cosine(v) for v in self.vecs] if vector is not None else None
        candidates = range(len(self.docs))
        if strategy in ("bm25", "vector"):
            scores = lexical if strategy == "bm25" else dense
        else:
            scores = Counter()
            for channel in (lexical, dense):
                for rank, i in enumerate(sorted(candidates, key=channel.__getitem__, reverse=True)[:20], 1):
                    if channel[i] > 0:
                        scores[i] += 1 / (60 + rank)
            candidates = sorted(scores, key=scores.get, reverse=True)[:12]
            if strategy != "hybrid_rrf":
                # Match the document's question/keywords separately to reduce answer boilerplate bias.
                scores = {i: .50*cosine(self.focus[i]) + .30*dense[i] + .20*lexical[i]/(lexical[i]+6)
                          for i in candidates}
                if context:
                    scores = {i: (score + cosine(self.vecs[i], context)) / 2
                              for i, score in scores.items()}
        order = sorted(candidates, key=scores.__getitem__, reverse=True)[:5]
        return [{"id": self.docs[i]["id"], "section_path": self.docs[i]["section_path"],
                 "score": scores[i]} for i in order]


def calibrate_threshold(scores_and_labels):
    """Scan all distinct top scores. Missing hits always predict refusal."""
    pairs = list(scores_and_labels)
    grid = {score for score, _ in pairs if score is not None}
    if not grid or not all(math.isfinite(score) for score in grid):
        raise ValueError("expected finite development scores")
    grid.add(math.nextafter(max(grid), math.inf))

    def macro_f1(threshold):
        counts = Counter((label, score is not None and score >= threshold) for score, label in pairs)
        fp, fn = counts[False, True], counts[True, False]
        return (prf(counts[True, True], fp, fn)["f1"] + prf(counts[False, False], fn, fp)["f1"]) / 2

    return max(sorted(grid), key=macro_f1)


def _calibrated_rrf(entry):
    samples = entry["samples"]
    threshold = calibrate_threshold((max(s["scores"], default=None), s["answerable"]) for s in samples)
    adjusted = [{**s, "predicted": bool(s["scores"]) and max(s["scores"]) >= threshold} for s in samples]
    return {**_report(adjusted, threshold),
            "default": {"threshold": entry["threshold"], "overall": entry["overall"]},
            "calibration": "开发集校准口径，非留出集泛化"}


def run_offline_ablation(root=DATA, *, calibrate_rrf=True):
    docs, queries = load_dataset(root)
    index = LocalIndex(docs)
    results = {}
    for strategy, threshold in LOCAL_THRESHOLDS.items():
        samples = []
        for q in queries:
            start = time.perf_counter()
            hits = index.search(q["query"], strategy)
            samples.append(_sample(q, hits, (time.perf_counter()-start)*1000, threshold))
        results[strategy] = _report(samples, threshold)
    if calibrate_rrf:
        results["hybrid_rrf"] = _calibrated_rrf(results["hybrid_rrf"])
    return {"mode": "offline_local_scorer", "strategies": results}


async def run_online_ablation(collection: str, root=DATA):
    """Only evaluate an explicitly preloaded, matching collection. Never populate it implicitly."""
    if not collection or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", collection):
        raise ValueError("online mode requires an explicit collection name")
    from app.config import settings
    from app.core import retrieval
    from app.kb import milvus_client

    docs, queries = load_dataset(root)
    if not settings.subquery_split or settings.cache_enabled:
        raise ValueError("在线消融需要 SUBQUERY_SPLIT=true 和 CACHE_ENABLED=false")

    def check_collection():
        client = milvus_client.get_client()
        if not client.has_collection(collection):
            raise ValueError("请预先导入独立的消融集合")
        client.load_collection(collection)
        rows = client.query(collection, filter="", output_fields=["id", "question", "answer"],
                            limit=len(docs)+1, consistency_level="Strong")
        if ({str(r["id"]): (r["question"], r["answer"]) for r in rows}
                != {d["id"]: (d["question"], d["answer"]) for d in docs}):
            raise ValueError("集合内容或主键与 corpus.json 不一致")

    await milvus_client.acall(check_collection)
    results = {}
    for strategy, threshold in ONLINE_THRESHOLDS.items():
        samples = []
        name = {"hybrid_rrf": "hybrid", "hybrid_rerank_split": "hybrid_rerank"}.get(strategy, strategy)
        for q in queries:
            start = time.perf_counter()
            hits = await retrieval.search_knowledge(
                q["query"], strategy=name, collection=collection, top_k=5,
                split=strategy == "hybrid_rerank_split", use_cache=False)
            elapsed = (time.perf_counter()-start)*1000
            field = "rerank_score" if name == "hybrid_rerank" else "score"
            samples.append(_sample(q, [{"id": h["id"], "score": h[field]} for h in hits], elapsed, threshold))
        results[strategy] = _report(samples, threshold)
    return {"mode": "online_milvus", "collection": collection, "strategies": results}


def markdown(report):
    lines = [f"mode={report['mode']}", ""]
    if report["mode"] == "offline_local_scorer":
        lines += ["本地合成评测，未调用 BGE-M3、Milvus 或在线重排服务。", ""]
    rrf = report["strategies"]["hybrid_rrf"]
    if "default" in rrf:
        def macro(row):
            return (row["refusal"]["f1"] + row["answerability"]["f1"]) / 2

        lines += [rrf["calibration"] + "。仅对 hybrid_rrf 最大化可答与拒答宏平均 F1。",
                  f"RRF 默认阈值 {rrf['default']['threshold']}，校准阈值 {rrf['threshold']:.10f}。",
                  f"宏平均 F1 从 {macro(rrf['default']['overall']):.5f} 变为 {macro(rrf['overall']):.5f}。", ""]
    lines += ["按策略判答阈值 " + " / ".join(
        f"{s}={entry['threshold']}" for s, entry in report["strategies"].items()),
        "排序仅统计可回答题。分类按 P/R/F1 展示，分母为零时记 0。耗时单位为 ms。"]

    def fmt(value):
        return "—" if value is None else f"{value:.4f}"

    for bucket in ["overall", *BUCKETS]:
        lines += ["", f"### {bucket} ({80 if bucket == 'overall' else BUCKETS[bucket]})", "",
                  "|策略|R@3|R@5|MRR@5|NDCG@5|可答 P/R/F1|拒答 P/R/F1|P50|P95|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        entries = []
        for strategy, entry in report["strategies"].items():
            if "default" in entry and bucket == "overall":
                entries.append((strategy + " (默认)", entry["default"]))
                strategy += " (校准)"
            entries.append((strategy, entry))
        for strategy, entry in entries:
            row = entry["overall"] if bucket == "overall" else entry["buckets"][bucket]
            fields = [strategy, *(fmt(row[k]) for k in RANKS)]
            for key in ("answerability", "refusal"):
                fields.append("/".join(f"{row[key][k]:.3f}" for k in ("precision", "recall", "f1")))
            fields.extend(f"{row[k]:.3f}" for k in ("p50_ms", "p95_ms"))
            lines.append("|" + "|".join(fields) + "|")
    return "\n".join(lines)
