import importlib

import pytest

from evaluations.schemas import FailureType, QueryType, Thresholds
from evaluations.service import METRICS, build_ragas_dataset, compare_scores, diagnose, load_golden
from samples import ensure_sample_files
from shared.core.config import settings


def scores(value: float) -> dict[str, float]:
    return {metric: value for metric in METRICS}


def test_low_recall_is_diagnosed_first_with_each_prescription():
    d = diagnose({"context_recall": 0.2, "context_precision": 0.4, "faithfulness": 0.9, "answer_relevancy": 0.8}, Thresholds())
    assert d.failure_type == FailureType.RETRIEVAL_FAILURE
    assert d.failed_metrics == ["context_recall", "context_precision"]
    assert "BM25" in d.prescriptions[0]
    assert "Re-ranking" in d.prescriptions[1]


def test_low_faithfulness_alone_is_generation_failure():
    d = diagnose({"context_recall": 1.0, "context_precision": 1.0, "faithfulness": 0.3, "answer_relevancy": 0.9}, Thresholds())
    assert d.failure_type == FailureType.GENERATION_FAILURE


def test_nan_score_is_never_a_pass():
    d = diagnose(scores(1.0) | {"context_recall": float("nan")}, Thresholds())
    assert d.failure_type == FailureType.EVALUATION_ERROR
    assert d.failed_metrics == ["context_recall"]


def test_all_metrics_above_threshold_pass():
    d = diagnose(scores(0.95), Thresholds())
    assert d.failure_type == FailureType.PASS
    assert d.prescriptions == []


def test_regression_pairs_samples_and_skips_nan():
    baseline = {"q1": scores(0.2), "q2": scores(0.4) | {"faithfulness": float("nan")}}
    improved = {"q1": scores(0.8), "q2": scores(0.6)}
    metrics, passed = compare_scores(baseline, improved, tolerance=0.0)
    assert metrics["context_recall"].improvement_delta == pytest.approx(0.4)
    assert metrics["faithfulness"].paired_samples == 1
    assert metrics["faithfulness"].improvement_delta == pytest.approx(0.6)
    assert passed is True


def test_regression_fails_when_any_metric_drops():
    _, passed = compare_scores({"q1": scores(0.5)}, {"q1": scores(0.9) | {"faithfulness": 0.4}}, tolerance=0.0)
    assert passed is False


def test_ragas_dataset_uses_four_v2_columns():
    dataset = build_ragas_dataset([{"question": "q", "contexts": ["c"], "answer": "a", "ground_truth": "g"}])
    assert dataset.column_names == ["user_input", "retrieved_contexts", "response", "reference"]
    assert dataset[0]["retrieved_contexts"] == ["c"]


def test_golden_set_filters_by_type_and_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    ensure_sample_files(tmp_path)
    assert len(load_golden(None, None)) == 12
    items = load_golden([QueryType.MULTI_HOP], 2)
    assert [item.query_type for item in items] == [QueryType.MULTI_HOP, QueryType.MULTI_HOP]


def test_vertexai_stub_makes_legacy_import_work():
    module = importlib.import_module("langchain_community.chat_models.vertexai")
    assert hasattr(module, "ChatVertexAI")
