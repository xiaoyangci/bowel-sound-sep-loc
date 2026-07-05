# 多源肠鸣音分离与三维定位

这是一个面向多源肠鸣音复原与空间定位的深度学习项目。项目输入为 9 个体表传感器采集到的长时混合信号，输出为多个肠鸣音声源的分离波形和对应三维坐标。

核心目标是解决两个问题：

- **分离**：从多通道混合采集信号中恢复每个真实声源的 dry-source 波形。
- **定位**：同时预测每个声源在三维空间中的位置。

当前最优模型在三声源长时测试集上实现：

| 指标 | 结果 |
|---|---:|
| 平均定位误差 | **7.52 mm** |
| 中位定位误差 | **5.88 mm** |
| P90 定位误差 | **14.31 mm** |
| SI-SDR | **14.75 dB** |
| Dry-source SI-SDR | **15.68 dB** |

## 方法概览

项目由三个核心计算模块和一个可视化展示模块组成：

```text
肠鸣音声源生成
      ↓
MLP 声学代理模型预测 9 通道传播响应
      ↓
Conv-TasNet + DPRNN 分离定位模型
```

### 1. 肠鸣音声源构建

根据肠鸣音生成机理构造 dry-source 波形库，并从三维声源位置库中采样真实声源点。每个声源包含：

- 三维坐标
- dry-source 波形
- 发声延迟
- 幅值增益

### 2. MLP 声学代理模型

为了避免对大量空间点重复进行高成本声学仿真，项目训练了一个 MLP 声学代理模型，用于预测任意声源位置到 9 个体表传感器的复频域传递响应。

代理模型测试结果：

| 指标 | 数值 |
|---|---:|
| Complex relative error | 2.01% |
| Abs relative error | 1.52% |
| Log-amplitude RMSE | 0.0385 |
| Phase MAE | 0.0150 rad |

### 3. 端到端分离定位模型

最终模型采用 **Conv-TasNet + DPRNN** 时域结构：

- Conv-TasNet encoder/decoder 学习时域声学表示。
- DPRNN separator 建模长时间序列中的局部与全局依赖。
- dry-source 分支输出每个声源的分离波形。
- source-conditioned localization head 根据分离后的源特征预测三维坐标。
- PIT 匹配解决多声源输出顺序不确定问题。

该结构同时优化分离损失、dry-source 损失和坐标回归损失，使波形复原与空间定位在同一模型中联合完成。

## 可视化结果

下面是一条定位效果较好的测试样本完整展示：

![pipeline overview](pipeline_visual_demo/visual_results/long_pipeline_sample2/07_pipeline_overview.png)

完整可视化样例见：

- `pipeline_visual_demo/visual_results/long_pipeline_sample0`
- `pipeline_visual_demo/visual_results/long_pipeline_sample1`
- `pipeline_visual_demo/visual_results/long_pipeline_sample2`

每个样例展示：

- 选中的 3 个声源位置、波形、增益和延迟
- 每个声源传播到 9 个传感器后的贡献
- 最终 9 通道混合采集信号
- 模型预测的分离波形与真实波形对比
- 真实声源位置与预测位置的三维对比
- 每个声源的定位误差和分离指标

详细读图说明见 `pipeline_visual_demo/README.md`。

## 项目结构

项目按功能拆分为四个子模块，数据流为：

```text
mlp（声学代理模型训练）
    │ 输出：MLP checkpoint，可预测任意源点的 9 通道传递响应
    ▼
sep_loc_dataset_builder（数据集构建）
    │ 调用 MLP checkpoint → 生成混合信号 + ground truth → .npz 数据集
    ▼
sep_loc（分离定位模型训练与评估）
    │ 消费 .npz 数据集 → 训练 Conv-TasNet + DPRNN → 输出分离定位结果
    ▼
pipeline_visual_demo（端到端可视化展示）
    串联以上三步，对单个样本展示声源选择 → MLP 传播 → 模型预测的完整流程
```

### sep_loc/ — 分离定位模型

消费 `sep_loc_dataset_builder` 生成的 `.npz` 数据集，训练一个 Conv-TasNet + DPRNN
时域模型，从 9 通道混合信号中同时完成多声源波形分离和三维坐标回归。

```text
sep_loc/
  README.md
  train_sep_loc.py                  # 训练入口
  evaluate_sep_loc.py               # 评估入口
  separation_localization/
    model.py                        # Conv-TasNet + DPRNN 主模型
    losses.py                       # PIT 与多任务损失
    data.py                         # PyTorch Dataset 加载器
    simulation.py                   # 信号传播工具（与 builder 共享）
  scripts/
    analyze_sep_loc_errors.py       # 误差后分析
    visualize_sep_loc_sample.py     # 单样本可视化
  examples/
    tiny_short_dataset/             # 极小样例数据，仅用于查看格式
  results/
    long_mixed_n3_direct_metrics.json   # 测试集详细指标
    long_mixed_n3_summary.md            # 结果摘要
```

### sep_loc_dataset_builder/ — 数据集构建

合成肠鸣音干声源波形，调用训练好的 **MLP 声学代理模型**预测 9 通道传递函数，
经频域传播后叠加为多源 9 传感器混合信号，产出带 ground truth 的 `.npz` 训练数据。
被 `sep_loc/` 消费。

```text
sep_loc_dataset_builder/
  README.md
  build_sep_loc_dataset.py          # 数据集构建主流程
  mlp_transfer.py                   # MLP 传递函数预测接口（封装 mlp checkpoint）
  scripts/
    generate_literature_mixed_bowel_sources.py  # 声源波形生成
    demo_build_one_sample.py                    # 单样本构建 + 可视化
    check_bowel_signal_band.py                  # 频段验证
  config/
    README.md
    source_library_base254_support_10k.csv      # 10k 声源点位置库
    source_signal_example_long_8s/              # 长时波形样例
```

### mlp/ — MLP 声学代理模型

基于 COMSOL 仿真数据训练的 MLP 替代模型。输入三维声源坐标和频率，输出该位置
到 9 个体表传感器的复数传递响应 `H(f)`。替代高成本的 FEM/BEM 全波仿真，
使得 10k 点位库的传递函数可以实时预测。被 `sep_loc_dataset_builder` 调用。

```text
mlp/
  README.md
  train_multi_sensor.py             # 训练入口
  evaluate_multi_sensor.py          # 评估入口
  predict.py                        # 9 通道传递响应预测
  mlp_acoustics/                    # 模型架构、数据加载与损失
  data/
    9sensors/                       # 9 传感器 COMSOL 样例
    allsensors/                     # 全传感器 COMSOL 样例（格式参考）
  results/
    mlp_coord_decoder9_test_metrics.json   # 代理模型测试指标
```

### pipeline_visual_demo/ — 端到端可视化

加载已构建的数据集和训练好的 sep-loc checkpoint，对单个样本生成从声源选择
到 MLP 传播再到模型预测的完整可视化图表。用于直观展示整个 pipeline 的工作流程，
不参与训练或数据构建。

```text
pipeline_visual_demo/
  README.md
  visualize_full_pipeline.py        # 生成可视化
  visual_results/                   # 三个预渲染样例
```
## 运行示例

训练分离定位模型：

```bash
cd sep_loc

python -u train_sep_loc.py \
  --dataset-dir ../sep_loc_dataset_builder/runs/sep_loc_dataset_long_mixed_n3 \
  --output-dir runs/sep_loc_tasnet_dprnn_long_mixed_n3_direct_bs2_w2 \
  --model-type tasnet \
  --tasnet-separator dprnn \
  --tasnet-mask-nonlinear sigmoid \
  --source-conditioned-loc \
  --detach-loc-backbone \
  --epochs 300 \
  --batch-size 2 \
  --num-workers 2 \
  --hidden 128 \
  --depth 8 \
  --lr 1.5e-4 \
  --separation-weight 1 \
  --dry-weight 1 \
  --coord-weight 0.4 \
  --patience 30 \
  --min-delta 1e-5 \
  --no-progress
```

测试模型：

```bash
python -u evaluate_sep_loc.py \
  --checkpoint runs/sep_loc_tasnet_dprnn_long_mixed_n3_direct_bs2_w2/best.pt \
  --dataset-dir ../sep_loc_dataset_builder/runs/sep_loc_dataset_long_mixed_n3 \
  --split test \
  --batch-size 1 \
  --output-json runs/sep_loc_tasnet_dprnn_long_mixed_n3_direct_bs2_w2/test_metrics.json \
  --output-csv runs/sep_loc_tasnet_dprnn_long_mixed_n3_direct_bs2_w2/test_predictions.csv \
  --no-progress
```

生成展示图：

```bash
cd pipeline_visual_demo

python -u visualize_full_pipeline.py \
  --dataset-dir ../sep_loc_dataset_builder/runs/sep_loc_dataset_long_mixed_n3 \
  --checkpoint ../sep_loc/runs/sep_loc_tasnet_dprnn_long_mixed_n3_direct_bs2_w2/best.pt \
  --split test \
  --sample-index 2 \
  --output-dir visual_results/long_pipeline_sample2 \
  --device cuda
```

## 说明

- 仓库不包含完整训练数据和模型权重，避免文件体积过大。
- `sep_loc/examples/tiny_short_dataset` 仅用于查看数据格式。
- `pipeline_visual_demo/visual_results` 中保留了可直接查看的样例图片和结果表格。
