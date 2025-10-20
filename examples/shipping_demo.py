# -*- coding: utf-8 -*-
"""
数据文件：data/Train.csv
目标列（常见字段名之一）：Reached.on.Time_Y.N   (1/0 或 Yes/No)
若你的文件字段不同，请将 target 改为实际列名。
任务类型：classification
"""
# --- make 'src' importable ---
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # 项目根目录
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))             # 关键：把 src/ 放到 sys.path 顶部
# --------------------------------

import sys
from pathlib import Path
# 添加项目根目录到 sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from pathlib import Path
from data_analysis_agent.core.agent import DataAnalysisAgent, AnalysisTask

import pandas as pd

def detect_target(csv_path: Path, candidates=("Reached.on.Time_Y.N", "reached_on_time", "is_ontime")) -> str:
    df = pd.read_csv(csv_path, nrows=5)
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"未在 {csv_path.name} 中找到常见目标列，请手动设置 target。列名示例：{list(df.columns)[:12]}")

def main():
    data_path = Path("D:\Data_Analysis\data\Train.csv")
    assert data_path.exists(), f"缺少数据文件：{data_path}"
    target_col = detect_target(data_path)

    agent = DataAnalysisAgent()

    task = AnalysisTask(
        task_id="shipping_ontime_v1",
        task_type="modeling",
        data_source=str(data_path),
        description="电商物流准时达预测",
        target_column=target_col,
        # parameters={}  # 可选参数
    )

    result = agent.process_task(task)
    print("\n=== Run Outputs ===")
    print("Status:", result.get("status"))
    print("Target:", target_col)
    print("Best model & metrics:", result.get("results", {}))
    print("Report path:", result.get("report"))
    print("Saved figures:", result.get("results", {}).get("figures"))
    print("Overall evaluation:", result.get("results", {}).get("overall_score"))
    print("Processing time (s):", result.get("processing_time"))

if __name__ == "__main__":
    main()
