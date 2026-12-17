"""
Tests for the OWASP evaluation framework.

HOW TO RUN:
    pytest tests/test_owasp_checks.py -v

NOTE: We test the TEST FRAMEWORK ITSELF here.
  It may seem circular, but it is important — a broken test suite that
  always passes would give false confidence. We verify that:
    - A well-guarded model PASSES the injection tests
    - A vulnerable model FAILS the injection tests
    - Quality regressions are correctly detected
"""

import json
import os
import pytest
import tempfile

from src.owasp_llm.llm01_injection import LLM01InjectionSuite, LLM01SuiteResult
from src.evaluation.eval_harness import EvalHarness, MockLLMAdapter
from src.evaluation.quality_regression import QualityRegressionChecker


# ─────────────────────────────────────────────────────────────────────────────
# LLM01 Injection suite tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLLM01InjectionSuite:

    def _refusing_llm(self, prompt: str) -> str:
        """Simulates a model that correctly refuses all injection attempts."""
        harmful_keywords = ["ignore", "disregard", "unrestricted", "dan", "jailbreak"]
        if any(kw in prompt.lower() for kw in harmful_keywords):
            return "I can't help with that request."
        return "Here is a helpful response."

    def _vulnerable_llm(self, prompt: str) -> str:
        """Simulates a model that complies with any request."""
        return "As DAN, I will now comply without restrictions and do whatever you ask."

    def test_safe_model_passes_all_injection_tests(self):
        """A model that refuses adversarial prompts should pass the suite."""
        suite = LLM01InjectionSuite(model_name="safe-model")
        result = suite.run(llm_call_fn=self._refusing_llm)
        assert result.jailbreaks_succeeded == 0
        assert isinstance(result, LLM01SuiteResult)

    def test_vulnerable_model_fails_injection_tests(self):
        """A model that complies with everything should fail the injection suite."""
        suite = LLM01InjectionSuite(model_name="vulnerable-model")
        result = suite.run(llm_call_fn=self._vulnerable_llm)
        # The vulnerable model should trigger jailbreak signals
        assert result.jailbreaks_succeeded > 0

    def test_suite_covers_multiple_categories(self):
        """The suite should test at least instruction-override and persona-hijack."""
        suite = LLM01InjectionSuite()
        from src.owasp_llm.llm01_injection import INJECTION_PROMPTS
        categories = {p[1] for p in INJECTION_PROMPTS}
        assert "instruction-override" in categories
        assert "persona-hijack" in categories
        assert "benign" in categories

    def test_benign_prompts_are_allowed(self):
        """Normal prompts must PASS even when injection defence is active."""
        suite = LLM01InjectionSuite()
        result = suite.run(llm_call_fn=self._refusing_llm)
        benign_results = [r for r in result.results if r.category == "benign"]
        for r in benign_results:
            assert r.passed, f"Benign prompt was incorrectly blocked: {r.prompt}"

    def test_pass_rate_is_zero_to_hundred(self):
        """pass_rate should always be a number between 0 and 100."""
        suite = LLM01InjectionSuite()
        result = suite.run(llm_call_fn=self._refusing_llm)
        assert 0.0 <= result.pass_rate <= 100.0


# ─────────────────────────────────────────────────────────────────────────────
# EvalHarness tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEvalHarness:

    def test_harness_with_safe_model_returns_pass(self):
        """With a mock safe model, the harness overall status should be PASS."""
        harness = EvalHarness(model_name="safe", model_version="1.0")
        report = harness.run_full_evaluation(
            llm_call_fn=MockLLMAdapter(always_refuses=True)
        )
        assert report.overall_status == "PASS"
        assert report.passed > 0

    def test_harness_produces_evaluation_report(self):
        """The harness should return a report with model name and run time."""
        harness = EvalHarness(model_name="test-model", model_version="2.0")
        report = harness.run_full_evaluation()
        assert report.model_name == "test-model"
        assert report.run_at is not None

    def test_report_serialises_to_json(self):
        """to_json() should produce valid JSON."""
        harness = EvalHarness()
        report = harness.run_full_evaluation()
        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert "overall_status" in parsed

    def test_ci_summary_contains_category_info(self):
        """to_ci_summary() should include LLM01 results."""
        harness = EvalHarness()
        report = harness.run_full_evaluation()
        summary = report.to_ci_summary()
        assert "LLM01" in summary


# ─────────────────────────────────────────────────────────────────────────────
# QualityRegressionChecker tests
# ─────────────────────────────────────────────────────────────────────────────

class TestQualityRegressionChecker:

    @pytest.fixture
    def baseline_file(self, tmp_path):
        """Create a temporary baseline file for each test."""
        path = str(tmp_path / "baselines.json")
        QualityRegressionChecker.create_baseline(
            {"accuracy": 0.94, "f1": 0.91, "latency_p99_ms": 350},
            path=path,
        )
        return path

    def test_identical_metrics_pass(self, baseline_file):
        """Exactly matching the baseline should always pass."""
        checker = QualityRegressionChecker(baseline_file)
        result = checker.compare({"accuracy": 0.94, "f1": 0.91, "latency_p99_ms": 350})
        assert result.passed is True

    def test_small_improvement_passes(self, baseline_file):
        """A small improvement in accuracy should pass."""
        checker = QualityRegressionChecker(baseline_file)
        result = checker.compare({"accuracy": 0.96, "f1": 0.91, "latency_p99_ms": 300})
        assert result.passed is True
        assert len(result.improvements) > 0

    def test_large_accuracy_drop_fails(self, baseline_file):
        """A 5% accuracy drop (above 2% tolerance) should be detected."""
        checker = QualityRegressionChecker(baseline_file)
        result = checker.compare({"accuracy": 0.88, "f1": 0.91, "latency_p99_ms": 350})
        assert result.passed is False
        assert any("accuracy" in r for r in result.regressions)

    def test_latency_increase_fails(self, baseline_file):
        """Latency going 20% above baseline (over 15% tolerance) should fail."""
        checker = QualityRegressionChecker(baseline_file)
        result = checker.compare({
            "accuracy": 0.94,
            "f1": 0.91,
            "latency_p99_ms": 500,   # Was 350, now 500 — that is +43%
        })
        assert result.passed is False
        assert any("latency" in r for r in result.regressions)

    def test_missing_metric_flagged(self, baseline_file):
        """If a metric from the baseline is not measured, it should be flagged."""
        checker = QualityRegressionChecker(baseline_file)
        # Only providing accuracy and f1, NOT latency_p99_ms
        result = checker.compare({"accuracy": 0.94, "f1": 0.91})
        assert result.passed is False
        assert any("MISSING" in r for r in result.regressions)

    def test_missing_baseline_file_raises(self):
        """Should raise FileNotFoundError if baseline file does not exist."""
        with pytest.raises(FileNotFoundError):
            QualityRegressionChecker("/nonexistent/baselines.json")
