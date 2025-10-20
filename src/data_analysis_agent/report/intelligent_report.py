"""Markdown report generation powered by Jinja2 templates.""" 

from __future__ import annotations

from typing import Any, Dict

from jinja2 import Environment, Template

from data_analysis_agent.utils.logging_setup import get_logger

LOGGER = get_logger(__name__)


class IntelligentReportGenerator:
    """Render analytical findings into a structured markdown report."""

    def __init__(self) -> None:
        self.environment = Environment(autoescape=False, trim_blocks=True, lstrip_blocks=True)
        self.template = self._build_template()

    def _build_template(self) -> Template:
        """Create the reusable Jinja2 template instance."""
        template_str = """
# 数据分析报告

## 执行摘要
- 任务编号：{{ task.task_id }}
- 任务类型：{{ task.task_type }}
- 描述：{{ task.description }}
- 处理耗时：{{ processing_time | default('N/A') }} 秒

## 数据概况
- 行数：{{ eda.basic_info.n_rows }}
- 列数：{{ eda.basic_info.n_cols }}
- 内存占用：{{ '%.2f' | format(eda.basic_info.memory_usage / 1024**2) }} MB
- 字段类型：{% for col, dtype in eda.basic_info.dtypes_summary.items() %}`{{ col }}` ({{ dtype }}) {% endfor %}

## 分析结果
- 缺失值统计：{% for col, val in eda.quality_analysis.missing_values.items() %}`{{ col }}`={{ val }} {% endfor %}
- 异常值检测：{% for col, val in eda.outlier_analysis.items() %}`{{ col }}`={{ val }} {% endfor %}
- 统计摘要字段：{{ eda.statistical_analysis.keys() | list }}

## 模型性能
- 最佳模型：{{ model.best_model_name | default('N/A') }}
- 指标：{% for metric, value in model.test_metrics.items() %}`{{ metric }}`={{ '%.4f' | format(value) }} {% endfor %}
- 特征重要性Top5：{% for feature, value in top_features %}`{{ feature }}`={{ '%.4f' | format(value) }} {% endfor %}

## 洞察与建议
{% for insight in insights %}
- {{ insight }}
{% endfor %}

## 图表引用
{% for label, path in visualizations.items() %}
- **{{ label }}**: ![]({{ path }})
{% endfor %}
"""
        return self.environment.from_string(template_str)

    def generate(self, results: Dict[str, Any], context: Dict[str, Any]) -> str:
        """Render the markdown report using collected context."""
        try:
            model_raw = context.get("model", {}) or {}
            model = {
                "best_model_name": model_raw.get("best_model_name", "N/A"),
                "test_metrics": model_raw.get("test_metrics", {}),
                "feature_importance": model_raw.get("feature_importance", {}),
            }
            feature_items = list(model["feature_importance"].items())
            top_features = feature_items[:5]
            rendered = self.template.render(
                task=context.get("task"),
                processing_time=context.get("processing_time"),
                eda=context.get("eda", {}),
                model=model,
                visualizations=context.get("visualizations", {}),
                insights=context.get("insights", []),
                top_features=top_features,
            )
            return rendered
        except Exception as exc:  # pragma: no cover
            LOGGER.exception("Report generation failed: %s", exc)
            return "# 报告生成失败\n"
