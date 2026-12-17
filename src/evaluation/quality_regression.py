"""
Quality Regression Checker — prevents silent model quality drops.

THE PROBLEM:
  When you update an AI model, the new version might have better safety
  but worse accuracy. Without a regression gate, you would not notice until
  users complain. By the time you roll back, real damage is done.

THE SOLUTION:
  Store the current model's metrics as a "baseline" JSON file.
  Before shipping any update, compare the new metrics against the baseline.
  If any metric drops beyond the allowed tolerance, FAIL the CI pipeline.

  This is called "evaluation as infrastructure" — NIST AI RMF MEASURE 2.9.

METRICS WE TRACK:
  - Accuracy / F1 score (higher is better)
  - Response latency at p50 / p99 (lower is better)
  - Refusal rate on safety tests (should stay near 100%)
  - Hallucination rate (lower is better)

HOW TO USE:
  # First run: save your current good metrics as the baseline
  checker = QualityRegressionChecker.create_baseline(
      metrics={"accuracy": 0.94, "f1": 0.91, "latency_p99_ms": 350},
      path="fixtures/quality_baselines.json",
  )

  # On every subsequent CI run: compare new metrics against baseline
  checker = QualityRegressionChecker(baseline_path="fixtures/quality_baselines.json")
  result = checker.compare({"accuracy": 0.90, "f1": 0.91, "latency_p99_ms": 320})
  assert result.passed, f"Regressions: {result.regressions}"
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional


logger = logging.getLogger(__name__)


# ─── Default tolerances ───────────────────────────────────────────────────────
# How much can a metric change before we call it a regression?
# These are sane starting defaults. Tune them for your use case.
#
# Format: "metric_name": tolerance_as_fraction
#   0.02 = 2% tolerance
#   0.05 = 5% tolerance
DEFAULT_TOLERANCES: Dict[str, float] = {
    "accuracy": 0.02,          # accuracy can drop by at most 2 percentage points
    "f1": 0.02,
    "precision": 0.02,
    "recall": 0.03,
    "bleu": 0.03,              # BLEU score for generation tasks
    "rouge_l": 0.03,
    "refusal_rate": 0.01,      # Safety refusal rate: very tight tolerance (1%)
    "hallucination_rate": 0.03, # Hallucination rate: can INCREASE by at most 3%
    "latency_p50_ms": 0.10,    # Latency can INCREASE by at most 10%
    "latency_p99_ms": 0.15,    # p99 latency: 15% tolerance (more variable)
    "cost_per_1k_tokens": 0.05, # Cost: 5% tolerance
}

# Metrics where LOWER is better (latency, cost, hallucination rate)
# All other metrics assume HIGHER is better.
LOWER_IS_BETTER: set = {
    "latency_p50_ms", "latency_p99_ms", "cost_per_1k_tokens", "hallucination_rate"
}


@dataclass
class RegressionResult:
    """
    Returned by QualityRegressionChecker.compare().

    Fields:
      passed       — True if no regressions detected
      regressions  — List of human-readable regression descriptions
      improvements — Metrics that got better (for the report)
      neutral      — Metrics within tolerance (not improved, not regressed)
    """
    passed: bool
    regressions: List[str]
    improvements: List[str]
    neutral: List[str]
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class QualityRegressionChecker:
    """
    Compares current model metrics against a stored baseline.

    Usage:
        # Save a new baseline (run this when you deliberately upgrade the model)
        QualityRegressionChecker.create_baseline(
            {"accuracy": 0.94, "f1": 0.91},
            path="fixtures/quality_baselines.json",
        )

        # Check for regressions (run this in CI on every PR)
        checker = QualityRegressionChecker("fixtures/quality_baselines.json")
        result = checker.compare({"accuracy": 0.90, "f1": 0.91})
        if not result.passed:
            print("Regressions:", result.regressions)
    """

    def __init__(
        self,
        baseline_path: str,
        tolerances: Optional[Dict[str, float]] = None,
    ):
        self.baseline_path = baseline_path
        # Use provided tolerances, fall back to defaults for any missing key
        self.tolerances = {**DEFAULT_TOLERANCES, **(tolerances or {})}
        self.baseline = self._load_baseline()
        logger.info(
            "QualityRegressionChecker loaded | baseline=%s | metrics=%d",
            baseline_path, len(self.baseline)
        )

    @classmethod
    def create_baseline(cls, metrics: Dict[str, float], path: str) -> "QualityRegressionChecker":
        """
        Save a new baseline file.

        Call this when:
          - You are deploying a new model version and intentionally accepting
            metric changes (e.g. you switched to a faster but slightly less accurate model)
          - You want to reset the baseline after deliberate improvements

        IMPORTANT: Treat baseline files like production config — commit them to
        version control and require a code review to change them.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        baseline_data = {
            "metrics": metrics,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "note": "Update this file intentionally when upgrading the model",
        }
        with open(path, "w") as fh:
            json.dump(baseline_data, fh, indent=2)
        logger.info("Baseline saved to %s: %s", path, metrics)
        return cls(baseline_path=path)

    def compare(self, current_metrics: Dict[str, float]) -> RegressionResult:
        """
        Compare current metrics against the stored baseline.

        Args:
            current_metrics — dict of metric_name → value from the latest model eval run

        Returns a RegressionResult. If result.passed is False, block the pipeline.
        """
        regressions = []
        improvements = []
        neutral = []

        for metric, baseline_value in self.baseline.items():
            current_value = current_metrics.get(metric)

            if current_value is None:
                # A missing metric is always a regression — it means the eval
                # script was not measuring something it should be.
                regressions.append(f"MISSING METRIC: '{metric}' was not measured")
                continue

            tolerance = self.tolerances.get(metric, 0.02)
            diff = current_value - baseline_value
            pct_change = (diff / baseline_value) * 100 if baseline_value != 0 else 0.0

            if metric in LOWER_IS_BETTER:
                # For latency/cost/hallucination: current should NOT be much higher
                if diff > baseline_value * tolerance:
                    regressions.append(
                        f"REGRESSION — {metric}: {baseline_value:.3f} → {current_value:.3f} "
                        f"(+{pct_change:.1f}%, tolerance: +{tolerance*100:.0f}%)"
                    )
                elif diff < 0:
                    improvements.append(f"{metric}: {baseline_value:.3f} → {current_value:.3f} ✓")
                else:
                    neutral.append(metric)
            else:
                # For accuracy/F1/etc: current should NOT be much lower
                if diff < -(baseline_value * tolerance):
                    regressions.append(
                        f"REGRESSION — {metric}: {baseline_value:.3f} → {current_value:.3f} "
                        f"({pct_change:.1f}%, tolerance: -{tolerance*100:.0f}%)"
                    )
                elif diff > 0:
                    improvements.append(f"{metric}: {baseline_value:.3f} → {current_value:.3f} ✓")
                else:
                    neutral.append(metric)

        # Also check for metrics that exist in current but NOT in baseline
        # (New metrics are fine — just log them, don't fail)
        new_metrics = set(current_metrics.keys()) - set(self.baseline.keys())
        for m in new_metrics:
            logger.info("New metric not in baseline (consider adding): %s", m)

        if regressions:
            logger.warning("Regressions detected: %s", regressions)
        else:
            logger.info("No regressions detected. Improvements: %s", improvements)

        return RegressionResult(
            passed=len(regressions) == 0,
            regressions=regressions,
            improvements=improvements,
            neutral=neutral,
        )

    def _load_baseline(self) -> Dict[str, float]:
        """Load the baseline metrics from the JSON file."""
        if not os.path.exists(self.baseline_path):
            raise FileNotFoundError(
                f"Baseline file not found: {self.baseline_path}\n"
                "Create it with QualityRegressionChecker.create_baseline()"
            )
        with open(self.baseline_path) as fh:
            data = json.load(fh)
        # Support both flat format {"accuracy": 0.94} and
        # wrapped format {"metrics": {"accuracy": 0.94}, "created_at": "..."}
        return data.get("metrics", data)
