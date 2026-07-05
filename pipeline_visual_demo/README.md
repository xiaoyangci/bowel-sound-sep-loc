# 长时 Pipeline 可视化 Demo

这个文件夹用于展示一条 8 s 长时多源肠鸣音样本从“数据构建”到“模型分离定位”的完整过程。当前包含 3 个测试样本：

| 样本 | 平均定位误差 | 平均 Dry SI-SDR | 总览图 |
|---|---:|---:|---|
| sample0 | 11.51 mm | 16.18 dB | [07_pipeline_overview.png](visual_results/long_pipeline_sample0/07_pipeline_overview.png) |
| sample1 | 16.29 mm | 10.90 dB | [07_pipeline_overview.png](visual_results/long_pipeline_sample1/07_pipeline_overview.png) |
| sample2 | 2.84 mm | 16.52 dB | [07_pipeline_overview.png](visual_results/long_pipeline_sample2/07_pipeline_overview.png) |

## 展示顺序

### 00 声源选择信息

文件：

- `00_sample_info.csv`
- `00_sample_info.png`

这一部分说明当前样本选中了哪 3 个声源。表格中的字段含义：

| 字段 | 含义 |
|---|---|
| `slot` | 当前样本中的声源编号，通常为 0/1/2 |
| `point_id` | 声源位置库中的点编号 |
| `signal_idx` | dry-source 波形库中的信号编号 |
| `x_mm, y_mm, z_mm` | 声源三维坐标，单位 mm |
| `delay_ms` | 该声源整体发声延迟 |
| `gain` | 该声源整体幅值增益 |

### 01 真实 dry-source 波形

文件：

- `01_dry_sources_separate_global_norm.png`

这一图展示 3 个真实声源在传播到传感器之前的 dry-source 波形。所有子图使用同一个归一化比例尺，纵轴固定在约 `[-1, 1]`，因此可以直接比较不同声源之间的相对幅值大小。

### 02 单个声源到 9 个传感器的传播贡献

文件：

- `02_source_00_contribution_9sensors_global_norm.png`
- `02_source_01_contribution_9sensors_global_norm.png`
- `02_source_02_contribution_9sensors_global_norm.png`

这一部分展示 MLP 声学代理模型预测的传递响应产生的传播效果。每张图只看一个真实声源，分别画出它在 9 个传感器上的贡献。

所有通道使用同一比例尺，保留 9 通道之间的相对幅值差异，便于观察同一个声源传播到不同采集点后的幅值变化和时间结构变化。

### 03 最终 9 通道混合采集信号

文件：

- `03_mixture_9sensors_global_norm.png`

这一图是 3 个声源传播贡献叠加后，模型真正看到的输入信号。它对应真实采集场景中的 9 个体表传感器信号。

### 04 分离波形对比

文件：

- `04_dry_source_true_vs_pred.png`

这一图比较模型预测出来的 dry-source 分离波形和真实 dry-source。由于网络输出通道没有固定语义顺序，因此展示前会使用 PIT 匹配，把预测声源与真实声源按最优排列对应起来。

### 05 三维定位结果

文件：

- `05_position_3d_scatter.png`
- `05_position_comparison.csv`

这一部分展示 3 个真实声源点和模型预测位置之间的空间关系。CSV 中可以看到每个声源的真实坐标、预测坐标和定位误差。

### 06 单样本指标

文件：

- `06_sample_metrics.csv`
- `06_sample_metrics.png`

这一部分汇总每个声源的分离与定位指标，包括：

| 字段 | 含义 |
|---|---|
| `coord_error_mm` | 当前声源的三维定位误差 |
| `dry_mse` | dry-source 波形均方误差 |
| `dry_si_sdr_db` | dry-source 分离质量，越高越好 |
| `matched_pred_slot` | PIT 后匹配到的预测输出通道 |

### 07 总览图

文件：

- `07_pipeline_overview.png`

总览图。它把声源信息、真实 dry-source、9 通道输入、预测分离结果和定位结果放在同一张图里，方便快速说明整个 pipeline。

## 重新生成 Demo

在完整长时数据集和训练好的 checkpoint 已存在时，可以运行：

```bash
cd pipeline_visual_demo

python -u visualize_full_pipeline.py \
  --dataset-dir ../sep_loc_dataset_builder/runs/sep_loc_dataset_long_mixed_n3 \
  --checkpoint ../sep_loc/runs/sep_loc_tasnet_dprnn_long_mixed_n3_direct_bs2_w2/best.pt \
  --split test \
  --sample-index 0 \
  --output-dir visual_results/long_pipeline_sample0 \
  --device cuda
```

如果只在 CPU 环境查看流程，可以把 `--device cuda` 改成 `--device cpu`。

## 读图注意

- `global_norm` 表示同一张图内使用统一比例尺，便于比较不同声源或不同传感器之间的相对幅值。
