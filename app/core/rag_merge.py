"""Pure clause splitting and interleaving shared by serving and offline evaluation."""
import re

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
