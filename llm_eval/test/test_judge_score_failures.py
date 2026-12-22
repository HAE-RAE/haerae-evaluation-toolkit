from unittest.mock import Mock

import pytest

from llm_eval.evaluation.llm_judge import LLMJudgeEvaluator


def test_k2_eval_unparseable_scores_are_reported():
    judge = Mock()
    judge.judge_batch.return_value = [
        {"prediction": "Score: 4"}, {"prediction": "no score here"}, {"prediction": ""},
    ]
    samples = [{"input": "q", "judge_type": "k2_eval"} for _ in range(3)]
    metrics = LLMJudgeEvaluator(judge, default_judge_type="k2_eval").evaluate_predictions(samples)
    assert metrics["average_judge_score"] == 4
    assert metrics["judge_score_failures"] == 2


def test_rubric_judge_error_scores_are_reported():
    judge = Mock()
    judge.judge_batch.return_value = [
        {"prediction": "ok", "judge_score": 3.0},
        {"prediction": "?", "judge_score": "error"},
        {"prediction": "?"},
    ]
    samples = [{"input": "q", "rubric": "r"} for _ in range(3)]
    metrics = LLMJudgeEvaluator(judge, default_judge_type="rubric_and_response").evaluate_predictions(samples)
    assert metrics["average_judge_score"] == 3.0
    assert metrics["judge_score_failures"] == 2


def test_all_pointwise_scores_failed_has_no_average_but_reports_failures():
    judge = Mock()
    judge.judge_batch.return_value = [{"prediction": "?", "judge_score": "error"}] * 2
    samples = [{"input": "q", "rubric": "r"} for _ in range(2)]
    metrics = LLMJudgeEvaluator(judge, default_judge_type="rubric_and_response").evaluate_predictions(samples)
    assert "average_judge_score" not in metrics
    assert metrics["judge_score_failures"] == 2


def test_clean_pointwise_run_reports_zero_failures():
    judge = Mock()
    judge.judge_batch.return_value = [{"prediction": "Score: 2"}, {"prediction": "Score: 4"}]
    samples = [{"input": "q", "judge_type": "k2_eval"} for _ in range(2)]
    metrics = LLMJudgeEvaluator(judge, default_judge_type="k2_eval").evaluate_predictions(samples)
    assert metrics["average_judge_score"] == 3
    assert metrics["judge_score_failures"] == 0


def test_verdict_judge_does_not_report_score_failures():
    judge = Mock()
    judge.judge_batch.return_value = [{"prediction": "[[true]]"}]
    samples = [{"input": "q", "reference": "a"}]
    metrics = LLMJudgeEvaluator(judge, default_judge_type="rubric_response_and_gold").evaluate_predictions(samples)
    assert "judge_score_failures" not in metrics
