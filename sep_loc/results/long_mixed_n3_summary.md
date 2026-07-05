# 三声源长时分离定位结果

当前最优模型采用 8 s 级三声源混合数据进行训练与测试。模型输入为 9 通道体表传感器信号，输出为 3 个 dry-source 分离波形和对应三维坐标。

## 最优模型

```text
Conv-TasNet + DPRNN
```

关键设置：

```text
model_type: tasnet
tasnet_separator: dprnn
tasnet_mask_nonlinear: sigmoid
source_conditioned_loc: true
detach_loc_backbone: true
coord_weight: 0.4
batch_size: 2
```

## 测试集指标

| 指标 | 数值 |
|---|---:|
| 平均定位误差 | 7.524 mm |
| 中位定位误差 | 5.875 mm |
| P90 定位误差 | 14.310 mm |
| SI-SDR | 14.748 dB |
| Dry-source SI-SDR | 15.677 dB |
| Separation MSE | 0.000824 |
| Dry-source MSE | 0.000190 |
| Gaussian score mean | 0.911 |

完整 JSON 指标见 `long_mixed_n3_direct_metrics.json`。

## 结果解读

该结果说明模型能够在长时多源混合采集信号中同时完成波形级分离和毫米级三维定位。Dry-source SI-SDR 达到 15.677 dB，说明预测波形与真实声源在时域结构上保持较高一致性；P90 定位误差为 14.310 mm，说明绝大多数声源位置预测误差控制在较小范围内。
