# -*- coding: utf-8 -*-
"""
数据文件：data/UCI_Credit_Card.csv
目标列：default.payment.next.month  (0/1)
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


def main():
    ROOT = Path(__file__).resolve().parents[1]
    data_path = ROOT / "data" / "UCI_Credit_Card.csv"
    assert data_path.exists(), f"缺少数据文件：{data_path}"

    agent = DataAnalysisAgent()

    task = AnalysisTask(
        task_id="credit_default_v1",
        task_type="modeling",             # 建模任务
        data_source=str(data_path),
        description="信用卡违约预测",
        target_column="default.payment.next.month",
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
