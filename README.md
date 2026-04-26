# MCP Neural Network Tool

面向 MCP 客户端的多目标神经网络训练与预测服务。项目基于 PyTorch、scikit-learn、Optuna 和 FastMCP，支持回归、分类、异步训练队列、交叉验证、模型管理，以及训练/预测 HTML 报告。

## 功能概览

- 回归训练：支持单目标和多目标回归。
- 分类训练：支持数值标签和字符串标签，自动编码类别。
- 异步任务队列：训练提交后立即返回 `model_id`，可轮询进度和结果。
- 超参数优化：使用 Optuna TPE；安装可选依赖后可使用 GP。
- 交叉验证与集成预测：保存每折模型，预测时对 CV 模型结果做集成。
- 报告输出：生成训练曲线、CV 图、Markdown 报告和交互式 HTML 报告。
- 文件预测和值预测：支持 CSV、Excel 和直接输入特征值。
- 模型管理：列出、查看、删除已训练模型。

## 环境要求

- Python 3.11+
- uv 0.7.20（当前开发环境）
- CUDA GPU 可选；没有 GPU 时会使用 CPU 训练。

## 安装

推荐使用 uv：

```bash
uv venv
uv pip install -r requirements.txt
uv pip install -e .
```

如果需要开发工具：

```bash
uv pip install -e ".[dev]"
```

如果需要 Gaussian Process 优化：

```bash
uv pip install -e ".[gp]"
```

也可以使用 pip：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` 是根据当前 uv 虚拟环境 `.venv` 的真实安装版本导出的固定版本依赖。

## 启动 MCP 工具

### 1. stdio 模式

适合 Codex Desktop、Claude Desktop 等通过标准输入输出启动 MCP Server 的客户端。

安装为可编辑包后，可以直接运行：

```bash
mcp-nn-server
```

或者不依赖 console script：

```bash
python -m mcp_nn_tool
```

MCP 客户端配置示例：

```json
{
  "mcpServers": {
    "mcp-nn-tool": {
      "command": "/Users/ysl/Desktop/Code/MCP_NN_Tool/.venv/bin/python",
      "args": ["-m", "mcp_nn_tool"],
      "cwd": "/Users/ysl/Desktop/Code/MCP_NN_Tool"
    }
  }
}
```

### 2. Streamable HTTP 模式

适合 Web 客户端、CherryStudio 或需要 HTTP 访问的场景。该模式同时提供 MCP 接口、健康检查、模型文件列表和下载服务。

```bash
python single_port_server.py
```

指定地址和端口：

```bash
python single_port_server.py --host 0.0.0.0 --port 8090
```

默认端点：

- MCP endpoint: `http://localhost:8090/mcp`
- Server info: `http://localhost:8090/api/info`
- Health check: `http://localhost:8090/api/health`
- Model files: `http://localhost:8090/api/models/list`
- File download: `http://localhost:8090/api/download/file/{path}`
- Static models: `http://localhost:8090/static/models/{path}`
- Static reports: `http://localhost:8090/static/reports/{path}`

## MCP 工具列表

### 训练

- `train_neural_network_regression`
  - 提交神经网络回归训练任务。
  - 主要参数：`training_file`、`target_columns`、`n_trials`、`cv_folds`、`num_epochs`、`algorithm`、`loss_function`。

- `train_classification_model_neural_network`
  - 提交神经网络分类训练任务。
  - 主要参数：`training_file`、`n_trials`、`cv_folds`、`num_epochs`、`algorithm`。

训练工具会立即返回 `model_id`。使用 `get_training_results(model_id)` 查询进度和最终结果。

### 预测

- `predict_from_file_neural_network`
  - 使用已训练模型对 CSV/Excel 文件做批量预测。

- `predict_from_values_neural_network`
  - 使用已训练模型对单条或多条特征值做预测。
  - 单条示例：`[1.0, 2.0, 3.0]`
  - 批量示例：`[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]`

### 模型管理

- `list_neural_network_models`
- `get_neural_network_model_info`
- `delete_neural_network_model`

### 训练队列

- `get_training_results`
- `list_training_tasks`
- `get_nn_queue_status`
- `cancel_nn_training_task`

## 数据格式

训练数据要求：

- CSV 或 Excel 文件。
- 特征列在前，目标列在最后。
- 数值特征。
- 不包含缺失值。

回归示例：

```csv
feature_1,feature_2,feature_3,target
1.0,2.5,3.2,10.5
2.1,3.6,4.1,12.3
```

多目标回归示例：

```csv
feature_1,feature_2,target_1,target_2
1.0,2.5,10.5,20.1
2.1,3.6,12.3,22.8
```

分类示例：

```csv
feature_1,feature_2,label
1.0,2.5,cat
2.1,3.6,dog
```

预测文件只需要包含训练时对应的特征列：

```csv
feature_1,feature_2,feature_3
1.5,2.8,3.5
2.3,4.1,4.8
```

## 使用流程

1. 启动 MCP Server。
2. 调用 `train_neural_network_regression` 或 `train_classification_model_neural_network` 提交训练任务。
3. 保存返回的 `model_id`。
4. 调用 `get_training_results` 查询任务状态。
5. 任务完成后，调用预测或模型管理工具。

训练任务状态：

- `pending`
- `running`
- `completed`
- `failed`
- `cancelled`

## 模型与报告产物

训练和预测产物默认写入：

```text
trained_models/{user_id}/{model_id}/
├── model_metadata.json
├── model_states.pth
├── best_params.json
├── scalers.pkl
├── column_names.json
├── hyperparameter_optimization_trials.csv
├── training_history.csv
├── training_curves.png
├── cv_predictions*.csv
├── cv_predictions_scatter*.png
├── academic_report.md
└── nn_training_report_*.html
```

预测报告会写入模型目录下的 `predictions/` 子目录；HTTP 模式还会提供下载链接和静态访问链接。

## 开发命令

```bash
black src/ --line-length 88
isort src/ --profile black
mypy src/
pytest
```

## Git 与安全说明

以下内容不会提交到 GitHub：

- `.env`、`.env.local` 等环境变量文件
- `.venv/` 虚拟环境
- `trained_model/`、`trained_models/` 训练模型产物
- `reports/` 报告产物
- `__pycache__/`、`.pytest_cache/` 等缓存目录

如果本地已经误跟踪了模型或缓存文件，需要单独执行 `git rm --cached` 后再提交。
