# -*- coding: utf-8 -*-
"""
数据文件：data/Telco-Customer-Churn.csv
目标列：Churn   (Yes/No 或 1/0)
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
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

def main():
    ROOT = Path(__file__).resolve().parents[1]
    data_path = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    assert data_path.exists(), f"缺少数据文件：{data_path}"

    agent = DataAnalysisAgent()

    task = AnalysisTask(
        task_id="telco_churn_v1",
        task_type="modeling",
        data_source=str(data_path),
        description="客户流失预测",
        target_column="Churn",
        # parameters={}  # 可选参数
    )

    result = agent.process_task(task)
    print("\n=== Run Outputs ===")
    print("Status:", result.get("status"))
    print("Best model & metrics:", result.get("results", {}))
    print("Report path:", result.get("report"))
    print("Saved figures:", result.get("results", {}).get("figures"))
    print("Overall evaluation:", result.get("results", {}).get("overall_score"))
    print("Processing time (s):", result.get("processing_time"))

if __name__ == "__main__":
    main()
