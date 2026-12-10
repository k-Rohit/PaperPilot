"""Run the agent eval suite and log one MLflow run on DagsHub.

Three groups of metrics:
  - decisions  : guardrail + tool routing accuracy, exact match, no judge
  - answers    : the same 5 DeepEval metrics as the RAG pipeline, on agent answers
  - efficiency : retrieval attempts / rewrite / live-fetch rates, logged not gated

Run from the repo root:
    uv run python -m evals.evaluate_agent
"""

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from statistics import mean

import dagshub
import mlflow
from deepeval import evaluate
from deepeval.dataset import EvaluationDataset
from deepeval.evaluate.configs import DisplayConfig
from langchain_core.messages import AIMessage

from evals.agent_evals.agent_runner import run_case
from evals.agent_evals.decision_metrics import evaluate_decisions, evaluate_tool_routing
from evals.component_evals.generator_metrics import generator_metrics
from evals.component_evals.retriever_metrics import retriever_metrics
from evals.eval_utils import (
    build_test_cases,
    collect_params,
    latest_eval_dataset_file,
    latest_goldens_file,
    latest_report,
    metrics_from_result,
)
from evals.mlflow_utils import demote_stale_challengers, experiment_name
from src.config import get_settings
from src.services.agents.nodes.utils import get_latest_tool_artifact

logger = logging.getLogger(__name__)

EVALUATION_DIR = Path(__file__).parent / "data" / "evaluation"
REPORTS_DIR = Path(__file__).parent / "reports"
DATASET_PREFIX = "agent"


async def answer_golden(golden, semaphore: asyncio.Semaphore) -> None:
    """Fill a golden's actual_output and retrieval_context by running it through the agent."""
    async with semaphore:
        state = await run_case(golden.input)

        answers = [m.content for m in state["messages"] if isinstance(m, AIMessage) and m.content]
        golden.actual_output = answers[-1] if answers else "No answer generated."

        # Chunk text lives on the latest ToolMessage's artifact; SourceItem has no text.
        golden.retrieval_context = [doc.page_content for doc in get_latest_tool_artifact(state["messages"])]

        golden.additional_metadata = {
            "retrieval_attempts": state.get("retrieval_attempts", 0),
            "rewritten": bool(state.get("rewritten_query")),
            "live_fetch_attempted": bool(state.get("live_fetch_attempted")),
        }


async def generate_agent_dataset() -> list[dict]:
    """Run every golden through the agent, save the filled dataset, return the per-case stats."""
    dataset = EvaluationDataset()
    dataset.add_goldens_from_json_file(str(latest_goldens_file()))
    logger.info(f"Running {len(dataset.goldens)} goldens through the agent")

    semaphore = asyncio.Semaphore(get_settings().deepeval.max_concurrent)
    await asyncio.gather(*(answer_golden(g, semaphore) for g in dataset.goldens))

    path = dataset.save_as(
        file_type="json",
        directory=str(EVALUATION_DIR),
        file_name=f"{DATASET_PREFIX}_{datetime.now():%Y%m%d_%H%M%S}",
    )
    logger.info(f"Saved agent evaluation dataset to {path}")
    return [g.additional_metadata for g in dataset.goldens]


def efficiency_metrics(stats: list[dict]) -> dict[str, float]:
    """Trajectory counters — logged for diagnosis, not gated."""
    return {
        "avg_retrieval_attempts": mean(s["retrieval_attempts"] for s in stats),
        "rewrite_rate": mean(s["rewritten"] for s in stats),
        "live_fetch_rate": mean(s["live_fetch_attempted"] for s in stats),
    }


def evaluate_agent_answers():
    """The 5 RAG metrics, run on the agent-generated dataset."""
    test_cases = build_test_cases(DATASET_PREFIX)
    metrics = retriever_metrics() + generator_metrics()
    print(f"Evaluating agent answers: {len(test_cases)} test cases × {len(metrics)} metrics")
    return evaluate(
        test_cases=test_cases,
        metrics=metrics,
        identifier="agent_all",
        hyperparameters={"pipeline": "agent", "top_k": get_settings().retrieval.top_k},
        display_config=DisplayConfig(file_type="md", file_output_dir=str(REPORTS_DIR)),
    )


def track_experiment(run_type: str) -> None:
    dagshub.init(repo_owner="k-Rohit", repo_name="PaperPilot", mlflow=True)

    experiment = mlflow.set_experiment(experiment_name("agent"))

    if run_type == "experiment":
        demoted = demote_stale_challengers(experiment.experiment_id)
        logger.info(f"Demoted {demoted} stale challenger(s)")

    with mlflow.start_run():
        mlflow.set_tags({"run_type": run_type, "pipeline": "agent"})

        # 1. decisions — cheap, no dataset needed
        decisions = asyncio.run(evaluate_decisions())
        routing = asyncio.run(evaluate_tool_routing())
        logger.info(f"Decision metrics: {decisions | routing}")

        # 2. answers — run the goldens through the agent, then grade them
        stats = asyncio.run(generate_agent_dataset())

        mlflow.log_params(collect_params(pipeline="agent", dataset_prefix=DATASET_PREFIX))
        logger.info("Parameters logged")

        result = evaluate_agent_answers()

        mlflow.log_metrics(
            {
                **decisions,
                **routing,
                **metrics_from_result(result),
                **efficiency_metrics(stats),
            }
        )
        logger.info("Metrics logged")

        mlflow.log_artifact(str(latest_eval_dataset_file(DATASET_PREFIX)))
        mlflow.log_artifact(str(latest_report()))
        logger.info("Artifacts logged")

        # Last, so a crash above never leaves a half-logged challenger.
        if run_type == "experiment":
            mlflow.set_tag("stage", "challenger")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)  # only this file's logger
    track_experiment(run_type="experiment")
