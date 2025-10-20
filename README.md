# 🧠 Data Analysis Agent

一个基于 **大语言模型 (LLM)** 的智能数据分析 Agent 项目，支持从 0 到 1 完成数据清洗、可视化、建模与报告生成全过程。  
项目采用模块化架构，集成 **自动化特征工程、AutoML、任务编排与可解释性分析**，可在真实业务数据中实现端到端的分析与洞察。

---

## 🚀 项目亮点

- 🔧 **自动数据预处理**：支持缺失值、异常值检测与数据类型自动识别  
- 📊 **可视化智能生成**：根据数据类型自动输出分布图、相关性热力图  
- 🤖 **AutoML 模型选择与评估**：自动搜索最佳模型（支持 XGBoost、LightGBM、CatBoost）  
- 📈 **智能报告生成**：结合自然语言生成分析报告（Markdown + 图表）  
- 🧩 **Agent 架构**：多智能体协作（数据准备、建模、评估、报告、监控）  
- 🪶 **模块化设计**：易扩展，可快速替换模型或分析逻辑  
- 🧱 **生产级结构**：清晰目录、统一日志、报告可追溯  

---

## 🧰 技术栈

| 模块 | 技术 |
|------|------|
| 核心语言 | Python 3.10+ |
| 框架 | FastAPI / Typer / Gradio |
| 模型层 | scikit-learn, XGBoost, LightGBM, CatBoost |
| Agent编排 | LangChain / LlamaIndex |
| 数据处理 | pandas, numpy |
| 可视化 | matplotlib, seaborn, plotly |
| 报告输出 | Markdown / PDF (reportlab) |

---

## 📁 项目结构

```
data-analysis-agent/
├── src/
│   ├── data_analysis_agent/
│   │   ├── core/              # Agent核心逻辑（任务管理、工具集成）
│   │   ├── data/              # 数据加载与预处理模块
│   │   ├── viz/               # 智能可视化模块
│   │   ├── automl/            # 自动建模与调参模块
│   │   ├── report/            # 报告生成与导出模块
│   │   ├── monitor/           # 运行状态监控与异常告警
│   │   └── evaluator/         # 模型评估与结果解释
│   └── examples/
│       ├── ecommerce_demo.py  # 电商数据分析示例
│       └── finance_demo.py    # 金融风险分析示例
├── reports/                   # 输出的Markdown报告与图表
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ 环境配置

### 创建虚拟环境
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
source .venv/bin/activate  # Linux / macOS
```

### 安装依赖
```bash
pip install -r requirements.txt
```

---

## ▶️ 快速运行

### 方式一：命令行模式
```bash
python -m examples.ecommerce_demo
```

### 方式二：Agent 启动服务
```bash
python -m src.data_analysis_agent.app
```
服务启动后访问：  
👉 http://localhost:8000 （或 Gradio 界面）

---

## 📊 示例输出

执行完成后将自动生成：
- 📄 报告文件：`reports/ecommerce_2023.md`
- 📈 图表：`reports/figures/`
- 🧠 最优模型与指标：`xgb_regressor / R², RMSE, Residual Std`

---

## 📦 自定义扩展

| 功能 | 扩展方式 |
|------|-----------|
| 新数据源接入 | 在 `data/loader.py` 添加数据适配器 |
| 新模型 | 在 `automl/models.py` 注册 |
| 增强可视化 | 在 `viz/intelligent_viz.py` 扩展图表类型 |
| 自定义报告模板 | 修改 `report/intelligent_report.py` |

---

## 🧑‍💻 开发者指南

1. Fork 本仓库并创建新分支：
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. 提交变更：
   ```bash
   git commit -m "Add new module: intelligent_viz"
   git push origin feature/your-feature-name
   ```
3. 发起 Pull Request 🚀

---

## 🧩 TODO

- [ ] 增加自然语言问答式数据分析接口  
- [ ] 支持 SQL 数据源连接与查询  
- [ ] 接入 LLM（如 GPT-4 / Claude）进行报告解释  
- [ ] 部署到 HuggingFace / Streamlit Cloud  

---

## 🧾 License
本项目遵循 **MIT License**  
如需商用，请保留作者信息并注明来源。

---

### 👨‍💻 Author
**xiaowukong88**  
📧 zxh_021228@qq.com  
💬 「Data Analysis Agent」项目作者
