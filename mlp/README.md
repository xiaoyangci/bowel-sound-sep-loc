# MLP 声学代理模型

本模块预测从候选肠鸣音声源点到 9 个体表传感器的复频域响应。
sep-loc 数据集构建器使用该代理模型。

## 最终配置

```text
architecture: source_sensor_coord_decoder
feature group: source_raw
run name: coord_decoder9_source_raw_no_cavity_lr3e4_e150
```

模型输入声源坐标、传感器坐标及频率相关特征，输出 9 个目标传感器的
实部与虚部声压。

## 主要命令

训练：

```bash
python -u train_multi_sensor.py \
  --data-root data \
  --sensor-set 9sensors \
  --output-dir runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150 \
  --architecture source_sensor_coord_decoder \
  --multi-feature-group source_raw \
  --lr 3e-4 \
  --epochs 150
```

评估：

```bash
python -u evaluate_multi_sensor.py \
  --checkpoint runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/best.pt \
  --split test \
  --output-json runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/test_metrics.json
```

预测单个源点的传递响应：

```bash
python -u predict.py \
  --checkpoint runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/best.pt \
  --input-csv data/9sensors/9sensors_1.csv \
  --output-csv runs/pred_9sensors_1.csv
```

## 文件

- `train_multi_sensor.py`：训练 9 传感器声学代理模型。
- `evaluate_multi_sensor.py`：在保留测试集上计算复数/幅度/相位指标。
- `predict.py`：根据 CSV 模板预测目标 9 传感器传递响应。
- `data/9sensors/9sensors_1.csv`：一个代表性的 COMSOL 导出样例文件。
- `mlp_acoustics/`：最终多传感器模型、数据加载及损失代码。

完整的 COMSOL 导出训练数据和训练权重有意不包含在此 GitHub 版本中。

## 说明

- 最终的 sep-loc 数据集构建器使用 `train_multi_sensor.py` 训练得到的
  9 传感器多输出代理模型。
- `mlp_acoustics/model.py` 仅包含最终多输出代理模型使用的共享 MLP 构建模块。
- `mlp_acoustics/data.py` 包含 CSV 加载和按源点划分 train/val/test 的工具函数，
  服务于最终的多传感器训练路线。
- `allsensors` 样例文件仅作为更密集声场数据的格式示例提供。发布的最终配置使用
  `9sensors`。
