"""Agent gate, half 2: the challenger must be meaningfully BETTER on at least one metric.

Mirror of test_promotion.py against the `paperpilot-agent` experiment and
evals/thresholds_agent.json. A metric only counts as improved if it clears
champion + 2x noise, so same-config wobble can't promote a no-op change.
"""

import json
from pathlib import Path

import dagshub
import mlflow

from evals.mlflow_utils import experiment_name, get_run_by_stage

THRESHOLDS_PATH = Path(__file__).parent.parent / "evals" / "thresholds_agent.json"
NOISE_MULTIPLIER = 2
MIN_IMPROVED_METRICS = 1


dagshub.init(repo_owner="k-Rohit", repo_name="PaperPilot", mlflow=True)
experiment_id = mlflow.get_experiment_by_name(experiment_name("agent")).experiment_id
champion = get_run_by_stage(experiment_id, "champion").data.metrics
challenger = get_run_by_stage(experiment_id, "challenger").data.metrics
noise = json.loads(THRESHOLDS_PATH.read_text())["noise_thresholds"]


def test_at_least_one_real_improvement():
    missing = sorted(m for m in noise if m not in champion)
    assert not missing, f"Metrics missing from champion run: {missing} (has: {sorted(champion)})"

    real_gains = {}
    for metric in noise:
        tolerance = NOISE_MULTIPLIER * noise[metric]
        delta = challenger[metric] - champion[metric]
        if delta > tolerance:
            real_gains[metric] = delta
    assert len(real_gains) >= MIN_IMPROVED_METRICS, (
        f"Only {len(real_gains)} metric(s) improved beyond noise, need {MIN_IMPROVED_METRICS}: {real_gains}"
    )
