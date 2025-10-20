
# 数据分析报告

## 执行摘要
- 任务编号：ecommerce-2023
- 任务类型：exploration
- 描述：E-commerce sales analysis for 2023 planning.
- 处理耗时：2.7822362000000003 秒

## 数据概况
- 行数：365
- 列数：5
- 内存占用：0.05 MB
- 字段类型：`order_date` (datetime64[ns]) `sales` (float64) `marketing_spend` (float64) `category` (object) `region` (object) 
## 分析结果
- 缺失值统计：`order_date`=0 `sales`=0 `marketing_spend`=0 `category`=0 `region`=0 - 异常值检测：`sales`=0 `marketing_spend`=0 - 统计摘要字段：['order_date', 'sales', 'marketing_spend', 'category', 'region']

## 模型性能
- 最佳模型：xgb_regressor
- 指标：`mse`=2163.5394 `rmse`=46.5139 `r2`=-0.4381 `residual_std`=45.4450 - 特征重要性Top5：`cat__region_North`=0.1923 `cat__category_Sports`=0.1379 `cat__region_West`=0.1167 `cat__region_South`=0.1076 `cat__category_Home`=0.0971 
## 洞察与建议
- Key statistics computed for 5 features.
- Best model xgb_regressor achieved mse=2163.5394.
- Monitoring triggered alerts; review required.

## 图表引用
- **distributions**: ![](reports\figures\distributions_1760960722.png)
- **categorical**: ![](reports\figures\categorical_1760960722.png)
- **correlation_heatmap**: ![](reports\figures\correlation_heatmap_1760960722.png)
- **target_analysis**: ![](reports\figures\target_analysis_1760960722.png)
