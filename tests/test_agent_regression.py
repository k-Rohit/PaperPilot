"""Agent gate, half 1: the challenger must not be meaningfully WORSE than the champion.

Mirror of test_regression.py, but reads the `paperpilot-agent` experiment and
evals/thresholds_agent.json (8 gated metrics instead of 5: the DeepEval five plus the
three decision metrics). Efficiency counters and pass_rate are logged but not gated.
"""

import json
from pathlib import Path

import dagshub
import mlflow
import pytest

from evals.mlflow_utils import experiment_name, get_run_by_stage

THRESHOLDS_PATH = Path(__file__).parent.parent / "evals" / "thresholds_agent.json"
NOISE_MULTIPLIER = 2


dagshub.init(repo_owner="k-Rohit", repo_name="PaperPilot", mlflow=True)
experiment_id = mlflow.get_experiment_by_name(experiment_name("agent")).experiment_id
champion = get_run_by_stage(experiment_id, "champion").data.metrics
challenger = get_run_by_stage(experiment_id, "challenger").data.metrics
noise = json.loads(THRESHOLDS_PATH.read_text())["noise_thresholds"]


@pytest.mark.parametrize("metric", sorted(noise))
def test_no_regression(metric: str):
    if metric not in champion:
        pytest.fail(f"{metric} missing from champion run (has: {sorted(champion)})")
    tolerance = NOISE_MULTIPLIER * noise[metric]
    lower_bound = champion[metric] - tolerance
    assert challenger[metric] >= lower_bound, (
        f"{metric} regressed: challenger={challenger[metric]:.3f} < "
        f"champion={champion[metric]:.3f} - tolerance={tolerance:.3f} = {lower_bound:.3f}"
    )
