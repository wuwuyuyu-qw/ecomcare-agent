import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from collections import Counter

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.evaluation import rag_ablation as ab


def test_manifest_and_buckets():
    docs, queries = ab.load_dataset()
    assert len(docs) == 40 and len(queries) == 80
    assert Counter(q["bucket"] for q in queries) == {
        "exact_policy": 20, "semantic_paraphrase": 20, "multi_intent": 16,
        "conditional_edge": 12, "unanswerable": 12}
    assert sum(q["answerable"] for q in queries) == 68
    assert all(set(q["relevant_ids"]) <= {d["id"] for d in docs} for q in queries)


def test_reject_tamper_and_dangling_even_after_rehash(request):
    temp = tempfile.TemporaryDirectory()
    request.addfinalizer(temp.cleanup)
    root = Path(temp.name) / "copy"
    shutil.copytree(ab.DATA, root)
    path = root / "queries.jsonl"
    rows = path.read_text(encoding="utf8").splitlines()
    rows[0] = json.dumps({**json.loads(rows[0]), "relevant_ids": {"missing": 3}})
    path.write_text("\n".join(rows), encoding="utf8")
    with pytest.raises(ValueError, match="sha256"):
        ab.load_dataset(root)
    manifest = root / "manifest.json"
    meta = json.loads(manifest.read_bytes())
    meta["sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(ValueError, match="relevant_ids"):
        ab.load_dataset(root)


def test_metrics_known_ranks():
    grades = {"a": 3, "b": 1}
    scores = ab.ranking_metrics(["x", "b", "y", "a", "z"], grades)
    assert scores["recall@3"] == 0.5 and scores["recall@5"] == 1
    assert scores["mrr@5"] == 0.5
    assert scores["ndcg@5"] == pytest.approx((1/math.log2(3) + 7/math.log2(5)) / (7 + 1/math.log2(3)))
    assert ab.ranking_metrics(["a", "b"], grades)["ndcg@5"] == 1
    assert not any(ab.ranking_metrics([], grades).values())
    assert ab.prf(0, 0, 0) == {"precision": 0, "recall": 0, "f1": 0}
    assert ab.prf(2, 2, 1)["f1"] == pytest.approx(4/7)


def test_offline_all_strategies_and_buckets():
    report = ab.run_offline_ablation()
    assert report["mode"] == "offline_local_scorer"
    rows = report["strategies"]
    assert set(rows) == {"bm25", "vector", "hybrid_rrf", "hybrid_rerank", "hybrid_rerank_split"}
    for result in rows.values():
        assert set(result["buckets"]) == set(ab.BUCKETS)
        assert result["overall"]["count"] == 80
        assert result["overall"]["answerable_count"] == 68
        assert result["overall"]["p95_ms"] >= result["overall"]["p50_ms"] >= 0
        assert result["buckets"]["unanswerable"]["recall@5"] is None
        assert 0 <= result["overall"]["refusal"]["f1"] <= 1
    best = rows["hybrid_rerank_split"]["overall"]
    for name in ("bm25", "vector"):
        assert best["ndcg@5"] > rows[name]["overall"]["ndcg@5"]


def test_metrics_admin_only_and_no_secrets(monkeypatch):
    from app.api import observability
    app = FastAPI()
    app.include_router(observability.router)
    monkeypatch.setattr(settings, "redis_url", "redis://user:secret-test@localhost:6379/0")
    monkeypatch.setattr(settings, "chat_api_key", "secret-test")
    monkeypatch.setattr(settings, "cache_enabled", False)
    monkeypatch.setattr(settings, "rate_limit_enabled", False)
    path = "/api/observability/runtime-metrics"
    with TestClient(app) as client:
        assert client.get(path).status_code == 401
        app.dependency_overrides[observability.require_admin] = lambda: object()
        response = client.get(path)
        assert response.status_code == 200
        data = response.json()
        assert set(data) == {"cache", "lock", "rate_limit", "features",
                             "circuit_breakers", "model_router", "guardrails", "event_bus", "tool_router"}
        assert data["guardrails"]["enabled"] == settings.input_guardrail_enabled
        assert data["event_bus"]["enabled"] == settings.async_event_bus_enabled
        assert "rag_semantic_hits" in data["cache"] and "saved_schema_tokens" in data["tool_router"]
        assert "fallback" in data["model_router"]
        assert not data["cache"]["enabled"] and data["lock"]["backend"]
        assert data["features"]["hitl_ticket_write_enabled"] is settings.hitl_ticket_write_enabled
        assert data["rate_limit"]["user_rpm"] == settings.rate_limit_user_rpm
        assert all(k not in response.text.lower() for k in ("secret-test", "redis://", "api_key", "database_url"))
