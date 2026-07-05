# Sep-Loc 数据集构建器

本文件夹包含肠鸣音分离-定位项目选定的数据集构建流程。同一管线既可
构建小规模冒烟测试数据，也可构建用于最终 sep-loc 模型的长时 8 s
混合信号。

## 目录总览

```
sep_loc_dataset_builder/
├── build_sep_loc_dataset.py                          # 主数据集构建器
├── mlp_transfer.py                                   # MLP 代理模型接口
├── README.md
├── scripts/
│   ├── generate_literature_mixed_bowel_sources.py    # 声源波形生成器
│   ├── demo_build_one_sample.py                      # 单样本构建 + 可视化
│   └── check_bowel_signal_band.py                    # 频段验证工具
└── config/
    ├── README.md                                     # 配置文件说明
    ├── source_library_base254_support_10k.csv        # 10k 声源点位置库
    └── source_signal_example_long_8s/                # 一个长时（8.1 s）波形样例
```

## 选定构建路线

1. 基于 Du 等人的 IWC 模型生成混合时间线的肠鸣音声源波形。
2. 从 10k 位置库中随机选择 N 个声源波形和 N 个声源点。
3. 使用训练好的 MLP 声学代理模型预测每个选定声源点的 9 传感器传递函数。
4. 在放置前规划每个声源的采集窗口延迟和增益。
5. 将每个干声源通过其传递函数进行传播，并叠加所有 9 个传感器的贡献分量。

## 活动文件

- `build_sep_loc_dataset.py`：选定的多声源混合数据集构建器。支持固定声源
  （手动模式）和 `--randomize-each-sample`（推荐模式）两种运行方式。
- `mlp_transfer.py`：`MlpTransferPredictor` 类 — 加载训练好的 MLP 权重，
  对任意三维声源坐标预测复数传递函数 `H(f)`。被主构建器和 demo 脚本共用。
- `scripts/generate_literature_mixed_bowel_sources.py`：基于 Du 等人 IWC 模型
  生成文献约束的混合时间线声源波形库。
- `scripts/demo_build_one_sample.py`：完整运行一次构建流程，保存代表性的中间
  结果图和 `.npz` 数组用于验证。
- `scripts/check_bowel_signal_band.py`：检查生成的声源是否集中在目标频段内
 （默认 50–1200 Hz）。
- `config/source_library_base254_support_10k.csv`：10 000 个候选三维声源点
  （列：`xs_mm, ys_mm, zs_mm`，无表头）。
- `config/source_signal_example_long_8s/`：一个代表性的 8.1 s 干声源波形，
  附带 metadata、episodes 和 IWC 分量表，供格式检查使用。
- `config/README.md`：声源点位置库和波形样例文件的说明。

独立于数据集构建器的 MLP 传递函数预测由 `../mlp/predict.py` 处理。
在构建器内部，`mlp_transfer.py` 是 `build_sep_loc_dataset.py` 和
`scripts/demo_build_one_sample.py` 共享的 Python 接口。

## 声源信号原理

基础肠鸣音分量由 Du 等人的 IWC 模型生成：

```text
肠鸣音 = 各 IWC 分量之和 + N(t)
IWC = 包络调制正弦壁振动
```

一个完整的声源波形不强制为单一的 SB/MB/CRS/HS 分类。相反，每个波形
是由若干 IWC 约束事件构成的混合时间线，例如 `SB+MB+CRS`。多样性来自
生理参数，包括 `CQ`、`CIT`、`PI/pm` 和 `f_iwc`。

生成的混合信号默认经 FFT 带通滤波至 `50–1200 Hz`。

## 生成声源库

预览 / 冒烟测试库：

```bash
python -u scripts/generate_literature_mixed_bowel_sources.py \
  --output-dir data/source_signals_literature_mixed_8s_preview \
  --num-signals 500 \
  --duration-s 8.1 \
  --min-episodes 1 \
  --max-episodes 5 \
  --seed 2026 \
  --save-preview-plots \
  --preview-count 24
```

用于最终 8 s 任务的长时声源库：

```bash
python -u scripts/generate_literature_mixed_bowel_sources.py \
  --output-dir data/source_signals_literature_mixed_8s_2000 \
  --num-signals 2000 \
  --duration-s 8.1 \
  --min-episodes 1 \
  --max-episodes 5 \
  --seed 2027 \
  --save-preview-plots \
  --preview-count 24
```

`config/source_signal_example_long_8s/` 下提供了一个长时波形样例，
无需重新生成完整库即可查看格式。

## 完整构建流程演示

单样本构建 demo（默认使用长时 8 s 信号）：

```bash
python -u scripts/demo_build_one_sample.py \
  --output-dir ../sep_loc/runs/dataset_build_demo_long_mixed_n3 \
  --signal-dir data/source_signals_literature_mixed_8s_2000 \
  --n-sources 3 \
  --seed 2026 \
  --max-delay-ms 100
```

每次 demo 输出：

- `00_selected_sources.csv`：选定的声源点、声源文件、延迟、增益。
- `01_original_waveforms.png`：经延迟规划后的干声源波形。
- `02_selected_positions.png`：N 个选定声源点和 9 个固定传感器位置图。
- `03_predicted_transfer_functions.png`：MLP 预测的传递函数图。
- `04_9sensor_mixture.png`：最终的 9 传感器观测混合信号图。
- `05_demo_sample.npz`：所构建样本的数组数据。
- `metadata.json`：构建参数记录。

## 构建训练数据集

最终的长时混合数据集：

```bash
python -u build_sep_loc_dataset.py \
  --output-dir runs/sep_loc_dataset_long_mixed_n3 \
  --randomize-each-sample \
  --sources-per-sample 3 \
  --signal-dir data/source_signals_literature_mixed_8s_2000 \
  --source-points config/source_library_base254_support_10k.csv \
  --transfer-source mlp \
  --mlp-checkpoint ../mlp/runs/coord_decoder9_source_raw_no_cavity_lr3e4_e150/best.pt \
  --mlp-template-csv ../mlp/data/9sensors/9sensors_1.csv \
  --n-train 5000 \
  --n-val 600 \
  --n-test 600 \
  --window-duration-ms 8100 \
  --max-delay-ms 100 \
  --seed 2027
```

`--window-duration-ms` 应至少为声源时长加上 `--max-delay-ms`，
否则延迟后的尾部将被截断。

## 输出格式

每个 `.npz` 样本包含：

| 字段 | 形状 | 说明 |
|---|---|---|
| `mixture` | `[9, T]` | 模型输入：9 传感器混合信号 |
| `sources` | `[N, 9, T]` | 每个声源在各传感器经传播后的贡献分量 |
| `dry_sources` | `[N, T]` | 经延迟和增益处理后的干声源波形 |
| `coords_mm` | `[N, 3]` | 声源三维坐标（定位标签） |
| `delays` | `[N]` | 每个声源的延迟（采样点数） |
| `gains` | `[N]` | 每个声源的幅度增益 |
| `scale` | `[1]` | RMS 归一化因子 |
| `source_ids` | `[N]` | 位置库中的声源点 ID（从 1 开始） |
| `signal_indices` | `[N]` | 声源库中的信号索引 |

## 延迟策略

延迟在样本构建时（声源放置之前）确定。同一延迟用于：

- 干声源可视化、
- `dry_sources` 目标、
- 传播后的 9 传感器声源贡献分量。

传递函数本身仍对从声源点到传感器的声学传播过程进行建模。
规划的延迟则对该声源在采集窗口内何时开始发声的时刻进行建模。
