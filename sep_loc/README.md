# Sep-Loc: 分离与定位

面向 9 传感器腹部混合信号的时域多源肠鸣音分离与三维定位。模型输入为
9 通道混合信号，联合预测每个声源的分离波形（dry 干源 + 9 传感器贡献分量）
及其三维坐标。

## 目录总览

```
sep_loc/
├── README.md
├── train_sep_loc.py                     # 训练入口
├── evaluate_sep_loc.py                  # 评估入口
├── separation_localization/             # 核心库
│   ├── __init__.py
│   ├── model.py                         # Conv-TasNet + DPRNN 架构
│   ├── losses.py                        # PIT 损失函数与评估指标
│   ├── data.py                          # PyTorch Dataset 加载器
│   └── simulation.py                    # 信号传播工具
├── scripts/
│   ├── analyze_sep_loc_errors.py        # 误差后分析
│   └── visualize_sep_loc_sample.py      # 单样本可视化
└── examples/
    └── tiny_short_dataset/              # 3 样本格式演示（train/val/test）
```

## 模型架构

`ConvTasNetDPRNNSepLoc` — 时域多任务模型，包含三个输出头：

```text
mixture [B, 9, T]
     │
     ▼
Encoder (Conv1d: 9 → encoder_dim, stride S)
     │
     ▼
Bottleneck (GroupNorm + Conv1d 1×1)
     │
     ▼
DPRNN Separator (DualPathRNNBlocks × depth 堆叠)
     │
     ├──────────────────────────────────────────┐
     ▼                                           │
Mask Head (Conv1d 1×1)                          │
     │  masks × encoded                          │
     ▼                                           │
Source Latents [B, N, encoder_dim, T']          │
     │                                           │
     ├──────────────┬──────────────┐             │
     ▼              ▼              ▼             │
Sensor Decoder  Dry Decoder   Loc Features + Stats
(ConvTranspose) (ConvTranspose)    │
     │              │              ▼
     ▼              ▼         Loc Head (MLP)
sources [N,9,T]  dry [N,T]        │
                                  ▼
                          coords_norm [N, 3]
```

**组件说明：**

| 组件 | 说明 |
|---|---|
| `DualPathRNNBlock` | 片内（局部）+ 片间（全局）双向 GRU，含残差连接和 LayerNorm |
| `DPRNNSeparator` | N 个 DualPathRNNBlock 的堆叠 |
| `ConvTasNetDPRNNSepLoc` | 完整端到端模型：编码器 + 分离器 + 3 个输出头 |

**关键设计决策：** `detach_loc_backbone=True` 阻止坐标损失梯度回传至分离主干，
将两个任务解耦。

## 损失函数：排列不变训练（PIT）

多声源输出没有固有顺序。PIT 通过枚举全部 `n_sources!` 种排列并选取联合
损失最小的那一种来解决该问题：

```
loss = sep_weight × MSE(sources) + dry_weight × MSE(dry) + coord_weight × MSE(coords)
```

默认权重：`sep=1.0, dry=1.0, coord=0.4`。

**评估指标（仅评估时计算）：**
- **SI-SDR (dB)**：尺度不变信干比，衡量分离质量
- **Gaussian score**：`exp(-d²/(2σ²))`，坐标软精度评分
- **坐标误差 (mm)**：三维欧几里得距离

## 数据集格式

期望的 `.npz` 文件由 `sep_loc_dataset_builder` 生成：

```
dataset_dir/
├── train/    (sample_000000.npz …)
├── val/      (sample_100000.npz …)
├── test/     (sample_200000.npz …)
└── metadata.json
```

每个 `.npz` 包含：

| 键 | 形状 | 说明 |
|---|---|---|
| `mixture` | `[9, T]` | 模型输入 |
| `sources` | `[N, 9, T]` | 每个声源在各传感器的贡献分量 |
| `dry_sources` | `[N, T]` | 每个声源的干源波形 |
| `coords_mm` | `[N, 3]` | 声源三维坐标（毫米） |
| `delays` | `[N]` | 每个声源的采样点延迟 |
| `gains` | `[N]` | 每个声源的幅度增益 |
| `scale` | `[1]` | RMS 归一化因子 |

`examples/tiny_short_dataset/` 下提供了一个 3 样本格式演示，用于查看 `.npz`
结构，不可用于实际训练。

## 训练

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

**关键超参数：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--hidden` | 128 | DPRNN 隐层通道数 |
| `--depth` | 8 | DPRNN 块数量 |
| `--encoder-dim` | 128 | Conv-TasNet 编码器维度 |
| `--encoder-kernel` | 32 | 编/解码器卷积核大小 |
| `--encoder-stride` | 16 | 下采样因子 |
| `--dprnn-chunk-size` | 64 | 片内段长度 |
| `--dprnn-hop-size` | 32 | 片间重叠量 |
| `--batch-size` | 2 | 长时 8 s 训练批次大小 |
| `--lr` | 1.5e-4 | AdamW 学习率 |
| `--epochs` | 300 | 最大训练轮次 |
| `--patience` | 30 | 早停耐心值 |
| `--detach-loc-backbone` | True | 阻止坐标损失影响分离主干 |

输出：`best.pt`（模型权重）、`history.json`（每轮指标记录）。

## 评估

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

输出：
- `*_metrics.json`：汇总指标（均值/中位/P90 坐标误差、SI-SDR、Gaussian 评分）
- `*_predictions.csv`：逐源实例的预测结果（含真值坐标、预测坐标、SI-SDR）

## 分析脚本

- **`scripts/analyze_sep_loc_errors.py`**：读取评估 CSV，按坐标区间和源点位分组统计
  误差，计算坐标误差与干源 SI-SDR、坐标误差与源间距的相关性。输出最差/最优样本
  CSV、分区间汇总及汇总 JSON。
- **`scripts/visualize_sep_loc_sample.py`**：加载模型权重和单个 `.npz` 样本，生成
  逐源干源波形对比图和 9 传感器混合信号总览，并标注 SI-SDR 和坐标误差。

## 结果

三声源长时测试集（600 样本）：

| 指标 | 结果 |
|---|---:|
| 平均定位误差 | **7.52 mm** |
| 中位定位误差 | **5.88 mm** |
| P90 定位误差 | **14.31 mm** |
| SI-SDR | **14.75 dB** |
| Dry-source SI-SDR | **15.68 dB** |
