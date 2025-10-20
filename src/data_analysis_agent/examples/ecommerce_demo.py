"""Executable demo showcasing the data analysis agent on synthetic e-commerce data."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from ..core.agent import AnalysisTask, DataAnalysisAgent
from ..utils.logging_setup import get_logger

LOGGER = get_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def generate_ecommerce_data() -> pd.DataFrame:
    """Create a synthetic e-commerce dataset incorporating trend and seasonality."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=365, freq="D")
    base = 200 + np.linspace(0, 50, len(dates))
    seasonality = 40 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 30)
    noise = rng.normal(scale=20, size=len(dates))
    marketing_spend = rng.uniform(50, 150, size=len(dates))
    categories = rng.choice(["Electronics", "Fashion", "Home", "Sports"], size=len(dates))
    regions = rng.choice(["North", "South", "East", "West"], size=len(dates))
    sales = base + seasonality + 0.3 * marketing_spend + noise
    sales = np.asarray(sales)
    dataframe = pd.DataFrame(
        {
            "order_date": dates,
            "sales": sales.clip(min=0),
            "marketing_spend": marketing_spend,
            "category": categories,
            "region": regions,
        }
    )
    return dataframe


def ensure_dataset(path: Path) -> Path:
    """Persist generated dataset to the assets directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = generate_ecommerce_data()
    dataframe.to_csv(path, index=False)
    LOGGER.info("Synthetic dataset saved to %s", path)
    return path


def main() -> Dict[str, object]:
    """Run the end-to-end analysis demo and persist the report."""
    dataset_path = ensure_dataset(PROJECT_ROOT / "assets" / "data" / "ecommerce_sales.csv")
    agent = DataAnalysisAgent()
    task = AnalysisTask(
        task_id="ecommerce-2023",
        task_type="exploration",
        description="E-commerce sales analysis for 2023 planning.",
        data_source=str(dataset_path.relative_to(PROJECT_ROOT)),
        target_column="sales",
    )
    results = agent.process_task(task)
    report_path = PROJECT_ROOT / "reports" / "ecommerce_2023.md"
    report_path.write_text(results["report"], encoding="utf-8")
    visualizations = results["results"].get("visualizations", {})
    model_info = results["results"].get("model", {})
    evaluation = results["results"].get("evaluation", {})
    print(f"Report saved to: {report_path}")
    if visualizations:
        print("Generated visualizations:")
        for label, path in visualizations.items():
            print(f" - {label}: {path}")
    print(f"Best model: {model_info.get('best_model_name')}")
    print(f"Model metrics: {model_info.get('test_metrics')}")
    print(f"Evaluation score: {evaluation.get('overall_score')}")
    return {
        "report_path": report_path,
        "visualizations": visualizations,
        "model": model_info,
        "evaluation": evaluation,
    }


if __name__ == "__main__":
    main()
