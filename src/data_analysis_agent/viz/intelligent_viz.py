"""Intelligent visualization module producing key analytical plots."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional

import matplotlib
import pandas as pd


class VisualizationEngine:
    """Simple helper around matplotlib figure persistence."""

    def save(self, figure: "matplotlib.figure.Figure", path: Path) -> str:
        """Save the provided figure to disk."""
        from matplotlib import pyplot as plt  # Imported lazily for performance

        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        return str(path)


class IntelligentVisualization:
    """Generate a curated set of plots for a dataset."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt  # noqa: F401

        from data_analysis_agent.utils.logging_setup import get_logger

        self.logger = get_logger(__name__)
        self.engine = VisualizationEngine()
        self.base_dir = base_dir or Path("reports") / "figures"

    def auto_visualize(self, dataframe: pd.DataFrame, target: Optional[str]) -> Dict[str, str]:
        """Create a set of representative plots and return their file paths."""
        import seaborn as sns
        from matplotlib import pyplot as plt

        timestamp = int(time.time())
        outputs: Dict[str, str] = {}
        numeric_columns = dataframe.select_dtypes(include="number").columns
        categorical_columns = dataframe.select_dtypes(include=["object", "category"]).columns
        if len(numeric_columns) > 0:
            dataframe[numeric_columns].hist(figsize=(8, 4))
            fig = plt.gcf()
            path = self.base_dir / f"distributions_{timestamp}.png"
            outputs["distributions"] = self.engine.save(fig, path)
        if len(categorical_columns) > 0:
            fig, ax = plt.subplots(figsize=(8, 4))
            dataframe[categorical_columns].nunique().plot(kind="bar", ax=ax, title="Category Cardinality")
            path = self.base_dir / f"categorical_{timestamp}.png"
            outputs["categorical"] = self.engine.save(fig, path)
        if len(numeric_columns) >= 2:
            corr = dataframe[numeric_columns].corr()
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(corr, annot=False, cmap="viridis", ax=ax)
            ax.set_title("Correlation Heatmap")
            path = self.base_dir / f"correlation_heatmap_{timestamp}.png"
            outputs["correlation_heatmap"] = self.engine.save(fig, path)
        if target and target in dataframe.columns:
            fig, ax = plt.subplots(figsize=(8, 4))
            data_for_plot = dataframe.reset_index()
            sns.lineplot(data=data_for_plot, x=data_for_plot.index, y=target, ax=ax)
            ax.set_title(f"Target Trend: {target}")
            path = self.base_dir / f"target_analysis_{timestamp}.png"
            outputs["target_analysis"] = self.engine.save(fig, path)
        self.logger.info("Generated %d visualizations", len(outputs))
        return outputs
