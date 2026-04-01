# YOLOv11 行人&车辆检测（Pedestrian / Vehicle Detection）

本项目基于 **Ultralytics YOLO** 完成 2 类目标检测：`Pedestrian`（行人）与 `Vehicle`（车辆）。仓库包含训练/验证/推理脚本与数据集配置文件；训练产物（`runs/`）与权重（`*.pt`）默认已忽略，不会提交到 GitHub。

## 1. 环境准备

- Python 3.10+（推荐）
- 安装依赖：

```bash
pip install -U ultralytics
```

如需 GPU（CUDA）请根据你的显卡/系统安装对应的 PyTorch。

## 2. 数据集

- **类别数**：2
- **类别名**：`Pedestrian`、`Vehicle`
- **标注格式**：YOLOv11
- **数据集配置**：`data.yaml`

`data.yaml` 默认指向仓库下的 `train/`、`valid/`、`test/` 目录（本仓库不上传数据集本体，你可以自行放置或替换路径）。

数据来源（Roboflow Universe）：`https://universe.roboflow.com/pedestrian-detection-5ttqq/pedestrian-vehicle-detection/dataset/7`

## 3. 训练 / 验证 / 测试 / 推理

核心脚本：`yolo11_pedveh_experiment.py`

### 3.1 训练（默认 50 epochs）

```bash
python yolo11_pedveh_experiment.py --data data.yaml --imgsz 640 --batch 4 --epochs 50 --device 0 --project runs --name pedveh_yolo11n_run1
```

### 3.2 断点续训

如果 `runs/detect/<name>/weights/last.pt` 存在，可加 `--resume`：

```bash
python yolo11_pedveh_experiment.py --resume --data data.yaml --device 0 --project runs --name pedveh_yolo11n_run1
```

脚本内置对 “已训练到目标 epoch 导致无法 resume” 的兼容处理：会自动改用新 run 名并继续补足剩余 epoch。

### 3.3 验证 / 测试（定量指标）

脚本会自动对 `split="test"` 与 `split="val"` 执行 `model.val(...)` 并打印 mAP 指标。

### 3.4 推理（保存可视化结果）

脚本会对 `test/images` 做预测并保存到：

- `runs/detect/<run_name>_test_pred/`

你也可以使用 Ultralytics 命令行独立推理：

```bash
yolo predict model=path/to/best.pt source=test/images imgsz=640 conf=0.25 device=0
```

## 4. 结果导出

脚本会在每次运行结束后写出汇总文件：

- `runs/detect/<run_name>/experiment_summary.json`

包含：使用的权重路径、val/test mAP、`results.csv` 最后一行等信息，便于你写实验报告或做对比实验。

## 5. 仓库结构建议

- `yolo11_pedveh_experiment.py`：训练/验证/推理一体脚本
- `data.yaml`：数据集路径与类别配置
- `README.dataset.txt`、`README.roboflow.txt`：Roboflow 导出说明
- `.gitignore`：忽略 `runs/`、数据集目录、权重与报告文件

## 6. License

本仓库代码部分建议按你的需求添加开源协议（如 MIT）。数据集许可信息请以 Roboflow 页面为准（当前导出信息显示为 Public Domain）。

