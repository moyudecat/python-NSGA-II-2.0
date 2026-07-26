# 第五章实验结果一致性核查报告

核查对象：`第三四五章主体内容合并版.docx`

核查范围：第五章 `表5-1` 至 `表5-8`、`图5-1` 至 `图5-13`，并与 `outputs/tables`、`outputs/figures` 中当前最新实验输出进行对照。

说明：本报告只做一致性检查，未修改 DOCX 正文、表格、图片或实验数据。

## 一、总体结论

当前第五章存在“旧论文版实验输出”和“后续最新实验输出”混用风险。

已基本一致的部分：
- `5.2 代理模型全局预测精度验证`：表5-1与 `outputs/tables/exp1_surrogate_metrics.csv` 基本一致；图5-1、图5-2与当前 Exp-1 图片完全匹配。
- `5.5 确定性优化反证与事后 QoS 违约率分析`：表5-5与 `outputs/tables/table_exp7_det_vs_sablea_tradeoff.csv` 数值一致。
- `5.6 区间边界搜索精度与在线效率分析`：表5-6与 `outputs/tables/table_exp10_boundary_multiseed.csv` 数值一致。
- `5.7 代表性非支配解与工程折中方案分析`：表5-7与 `outputs/tables/table_exp11_representative_solutions.csv` 四舍五入后一致。

需要重点处理的部分：
- `5.3 多算法 HV/IGD 收敛性对比` 当前采用的是 `Exp-5` 论文表/图，而不是 `Exp-12.3` 最新 10-run 稳定性结果。
- `5.4 消融实验与在线时间开销分析` 当前采用的是 `Exp-6` 消融表/图，而不是 `Exp-13` 最新增强版消融结果。
- `5.8 边缘资源缩放与工程解释性分析` 当前采用的是旧 `Exp-8 edge_resource_scale=0.4~1.2` 结果，而不是 `Exp-14 server_num=2~6` 最新资源缩放结果。

## 二、表格一致性核查

| 位置 | 当前正文数据 | 最新实验数据 | 是否一致 | 建议处理方式 |
|---|---|---|---|---|
| 表5-1 代理模型全局预测精度 | total_delay: MAE=1.8870, RMSE=2.3094, R²=0.9399, WMAPE=0.0513；total_energy: MAE=0.6942, RMSE=0.8680, R²=0.9634, WMAPE=0.0204 | `outputs/tables/exp1_surrogate_metrics.csv`: total_delay R2=0.9399295614, WMAPE=0.0512761786；total_energy R2=0.9634111674, WMAPE=0.0204049455 | 一致 | 保留。仅需确认正文使用 R² 而 CSV 字段为 R2，属于排版命名差异。 |
| 表5-2 代理模型绝对误差分位数统计 | total_delay: P50=1.6784, P75=2.7730, P90=3.7495, P95=4.3894, max=7.1852；total_energy: P50=0.5718, P75=1.0035, P90=1.3647, P95=1.7094, max=2.8100 | `outputs/tables/exp1_error_percentiles.csv`: total_delay 基本一致；total_energy max=2.8169631701，四舍五入应为 2.8170 | 部分一致 | 建议将表5-2中 total_energy 最大值从 2.8100 更新为 2.8170，或确认是否曾使用旧版 percentile 文件。 |
| 表5-3 多算法最终 HV/IGD 对比 | SA-BLEA: HV=0.9031 ± 0.0009, IGD=0.0018 ± 0.0011；NSGA-II: HV=0.9001 ± 0.0039, IGD=0.0126 ± 0.0066 | `outputs/tables/exp12_stability_final_comparison.csv`: Proposed-SA-BLEA-Lite: HV=0.9145, IGD=0.000967；NSGA-II: HV=0.914075, IGD=0.001249 | 不一致 | 若第五章 5.3 目标是采用 Exp-12.3 最新 10-run 稳定性结果，应替换表5-3及相关正文。当前表5-3实际对应 `outputs/tables/table_exp5_final_hv_igd_summary.csv`。 |
| 表5-4 SA-BLEA 消融实验结果 | SA-BLEA: HV=0.7395 ± 0.0000, IGD=0.0288 ± 0.0013, CVR=0.7749 ± 0.0093；包含 w/o Surrogate、w/o Adaptive Gin、w/o Robust QoS、w/o BELHS | `outputs/tables/exp13_ablation_final_comparison.csv`: Full-Proposed: HV=0.801875, IGD=0.002722；消融版本为 w/o Proxy-Prescreen、w/o Robust-Archive、w/o Diversity-Recovery、w/o Boundary-Risk、w/o Representative-Init | 不一致 | 若第五章 5.4 应采用 Exp-13 最新消融实验，则需重写表5-4、图5-5/图5-6和正文分析。当前内容实际对应旧 `Exp-6` 论文消融输出。 |
| 表5-5 确定性优化与鲁棒优化的风险—性能权衡对比 | Det-NSGA-II: local=0.00, edge=1.00, cloud=0.00, nominal_delay=10.5280, random_CVR=0.9600, boundary_CVR=0.9733；SA-BLEA: local=1.00, edge=0.00, cloud=0.00, nominal_delay=10.6333, random_CVR=0.4067, boundary_CVR=0.4500 | `outputs/tables/table_exp7_det_vs_sablea_tradeoff.csv` 四舍五入后一致 | 一致 | 保留。 |
| 表5-6 区间边界搜索方法多随机种子对比结果 | Dense-MC: error=0.0000 ± 0.0000, online=0.3478 ± 0.0764；LHS-Boundary: 0.0453 ± 0.0101, 0.0812 ± 0.0109；Inner-GA-Physical: 0.2321 ± 0.0094, 0.9091 ± 0.1412；Inner-GA-DNN: 0.1709 ± 0.0121, 0.1808 ± 0.0282 | `outputs/tables/table_exp10_boundary_multiseed.csv` 数值一致，CSV 中使用 `+/-`，正文表使用 `±` | 一致 | 保留。 |
| 表5-7 代表性非支配解结果对比 | best-delay: delay=14.4123, energy=27.4085；best-energy: delay=17.2656, energy=20.1549；balanced: delay=15.6339, energy=22.1428 | `outputs/tables/table_exp11_representative_solutions.csv` 四舍五入后一致 | 一致 | 保留。 |
| 表5-8 边缘资源缩放实验统计结果 | 使用边缘资源系数 0.4, 0.6, 0.8, 1.0, 1.2；delay 从 33.5400 下降至 28.6759；energy 从 52.2851 下降至 43.9864 | `outputs/tables/exp14_resource_scaling_final.csv` 最新资源缩放为 server_num=2,3,4,5,6；delay 从 31.0675 下降至 25.5894；energy 从 47.4443 下降至 40.4535；另有 HV/IGD、boundary_CVR、resource_level 等字段 | 不一致 | 若 5.8 按最新要求应采用 Exp-14，则当前表5-8和正文属于旧 Exp-8 resource_factor 版本，应替换为 server_num=2~6 口径。 |

## 三、图像一致性核查

本次通过 DOCX 内嵌图片哈希与 `outputs/figures` 中 PNG 文件进行匹配。结果如下。

| 位置 | 当前嵌入图匹配结果 | 对应最新实验图 | 是否一致 | 建议处理方式 |
|---|---|---|---|---|
| 图5-1 系统总时延绝对误差 CDF 曲线 | 精确匹配 `outputs/figures/exp1_delay_error_cdf.png` | Exp-1 当前图 | 一致 | 保留。 |
| 图5-2 系统总能耗绝对误差 CDF 曲线 | 精确匹配 `outputs/figures/exp1_energy_error_cdf.png` | Exp-1 当前图 | 一致 | 保留。 |
| 图5-3 多算法 HV 收敛曲线 | 精确匹配 `outputs/figures/exp5_hv_curve.png` | 若采用 Exp-12.3，应对应 `outputs/figures/exp12_hv_convergence.png` | 不一致 | 5.3 若切换到 Exp-12.3，应替换为 Exp-12 图。 |
| 图5-4 多算法 IGD 收敛曲线 | 精确匹配 `outputs/figures/exp5_igd_curve.png` | 若采用 Exp-12.3，应对应 `outputs/figures/exp12_igd_convergence.png` | 不一致 | 5.3 若切换到 Exp-12.3，应替换为 Exp-12 图。 |
| 图5-5 消融实验 HV 与 IGD 对比 | 精确匹配 `outputs/figures/exp6_ablation_hv_igd.png` | 若采用 Exp-13，应对应 `outputs/figures/exp13_ablation_hv_igd_bar.png` | 不一致 | 5.4 若切换到 Exp-13，应替换图5-5并更新正文。 |
| 图5-6 消融实验在线运行时间与模型调用次数对比 | 精确匹配 `outputs/figures/exp6_runtime_comparison.png` | 若采用 Exp-13，应对应 `outputs/figures/exp13_ablation_runtime_bar.png`，必要时补充 CVR 图 `exp13_ablation_cvr_bar.png` | 不一致 | 5.4 若切换到 Exp-13，应替换图5-6并更新正文。 |
| 图5-7 Det-NSGA-II 与 SA-BLEA 的事后 CVR 对比 | 未与当前 `outputs/figures` 精确哈希匹配；尺寸为 1260×810 | 当前相关图为 `exp7_det_vs_sablea_cvr.png`，尺寸为 1170×756；也存在 `exp7_cvr_random.png`、`exp7_cvr_boundary.png` | 部分一致/需确认 | 建议打开图像人工确认，或直接替换为当前 `exp7_det_vs_sablea_cvr.png`，以避免旧图混入。 |
| 图5-8 区间边界误差对比 | 未与当前 `outputs/figures` 精确哈希匹配；尺寸为 1260×810 | 当前论文用图应为 `outputs/figures/exp10_boundary_error_bar.png` | 部分一致/需确认 | 建议替换为当前 `exp10_boundary_error_bar.png`，确保包含 mean±std、柱顶数值标签和 Dense-MC reference 标题。 |
| 图5-9 在线搜索时间对比 | 未与当前 `outputs/figures` 精确哈希匹配；尺寸为 1260×810 | 当前论文用图应为 `outputs/figures/exp10_online_time_bar.png` | 部分一致/需确认 | 建议替换为当前 `exp10_online_time_bar.png`。 |
| 图5-10 代表性方案时延-能耗分布 | 未与当前 `outputs/figures` 精确哈希匹配；尺寸为 1170×810 | 当前相关图为 `outputs/figures/exp11_pareto_representative_solutions.png`，尺寸为 1152×792 | 部分一致/需确认 | 建议替换为当前 Exp-11 图，或人工确认当前嵌入图是否为早期版本。 |
| 图5-11 边缘资源缩放下系统总时延与总能耗变化趋势 | 精确匹配 `outputs/figures/exp8_delay_energy_scaling.png` | 若采用 Exp-14，应对应 `outputs/figures/exp14_resource_delay_energy.png` | 不一致 | 5.8 若切换到 Exp-14，应替换图5-11。 |
| 图5-12 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势 | 精确匹配 `outputs/figures/exp8_offloading_ratio_scaling.png` | 若采用 Exp-14，应对应 `outputs/figures/exp14_resource_offloading_ratio.png` | 不一致 | 5.8 若切换到 Exp-14，应替换图5-12。 |
| 图5-13 边缘资源缩放下 QoS 满足率变化趋势 | 精确匹配 `outputs/figures/exp8_qos_scaling.png` | 若采用 Exp-14，应对应 `outputs/figures/exp14_resource_qos_cvr.png`，或按论文需要拆分 QoS/CVR 图 | 不一致 | 5.8 若切换到 Exp-14，应替换图5-13并调整正文分析口径。 |

## 四、旧版本与新版本混用判断

| 小节 | 当前正文实验口径 | outputs 中最新口径 | 是否混用 | 说明 |
|---|---|---|---|---|
| 5.2 代理模型全局预测精度验证 | Exp-1 当前训练型代理模型结果 | `exp1_surrogate_metrics.csv`、`exp1_error_percentiles.csv` | 否 | 表5-2 energy max 有轻微数值差异。 |
| 5.3 多算法 HV/IGD 收敛性对比 | Exp-5 多算法 HV/IGD 论文表与曲线 | Exp-12.3 10-run 稳定性验证结果 | 是 | 用户特别要求检查 Exp-12.3；当前 5.3 未使用 Exp-12.3。 |
| 5.4 消融实验与在线时间开销分析 | Exp-6 旧消融表与图 | Exp-13 最新消融实验 | 是 | 当前 5.4 未使用 Exp-13，且消融版本名称和指标字段均不一致。 |
| 5.5 确定性优化反证与事后 QoS 违约率分析 | Exp-7 counterexample scenario | 当前 Exp-7 论文表 | 否 | 表一致；图5-7建议用最新 PNG 重新嵌入以消除哈希不一致。 |
| 5.6 区间边界搜索精度与在线效率分析 | Exp-10 多随机种子表 | 当前 Exp-10 论文表 | 基本否 | 表一致；图5-8/5-9未精确匹配当前 PNG，建议重嵌。 |
| 5.7 代表性非支配解与工程折中方案分析 | Exp-11 代表性解 | 当前 Exp-11 论文表 | 基本否 | 表一致；图5-10未精确匹配当前 PNG，建议重嵌。 |
| 5.8 边缘资源缩放与工程解释性分析 | Exp-8 旧 resource_factor=0.4~1.2 | Exp-14 最新 server_num=2~6 | 是 | 用户特别要求检查 Exp-14；当前 5.8 明确是旧 Exp-8。 |

## 五、特别检查结论

### 1. 5.3 多算法 HV/IGD 是否采用 Exp-12.3 最新结果

否。

当前正文采用的是：
- `outputs/tables/table_exp5_final_hv_igd_summary.csv`
- `outputs/figures/exp5_hv_curve.png`
- `outputs/figures/exp5_igd_curve.png`

最新 Exp-12.3 文件为：
- `outputs/tables/exp12_stability_final_comparison.csv`
- `outputs/tables/exp12_stability_summary.csv`
- `outputs/figures/exp12_hv_convergence.png`
- `outputs/figures/exp12_igd_convergence.png`
- `outputs/figures/exp12_final_hv_igd_bar.png`

建议：若论文主线已决定采用 Exp-12.3，则重做 5.3 的表5-3、图5-3、图5-4和相关分析文字。

### 2. 5.4 消融实验是否采用 Exp-13 最新版本

否。

当前正文采用的是：
- `outputs/tables/table_exp6_ablation_summary.csv`
- `outputs/figures/exp6_ablation_hv_igd.png`
- `outputs/figures/exp6_runtime_comparison.png`

最新 Exp-13 文件为：
- `outputs/tables/exp13_ablation_final_comparison.csv`
- `outputs/tables/exp13_ablation_summary.csv`
- `outputs/figures/exp13_ablation_hv_igd_bar.png`
- `outputs/figures/exp13_ablation_cvr_bar.png`
- `outputs/figures/exp13_ablation_runtime_bar.png`

建议：若论文主线已决定采用 Exp-13，则需要整体替换 5.4，而不是只替换表格，因为消融版本名称、评价指标和结论都发生了变化。

### 3. 5.8 资源缩放实验是否采用 Exp-14 最新 server_num=2~6 结果

否。

当前正文采用的是旧版：
- `outputs/tables/table_exp8_resource_scaling_summary.csv`
- `outputs/figures/exp8_delay_energy_scaling.png`
- `outputs/figures/exp8_offloading_ratio_scaling.png`
- `outputs/figures/exp8_qos_scaling.png`
- 资源横轴为 `edge_resource_scale=0.4,0.6,0.8,1.0,1.2`

最新 Exp-14 文件为：
- `outputs/tables/exp14_resource_scaling_final.csv`
- `outputs/tables/exp14_resource_scaling_summary.csv`
- `outputs/figures/exp14_resource_delay_energy.png`
- `outputs/figures/exp14_resource_qos_cvr.png`
- `outputs/figures/exp14_resource_offloading_ratio.png`
- `outputs/figures/exp14_resource_runtime.png`
- 资源横轴为 `server_num=2,3,4,5,6`

建议：若第五章最终要体现 Exp-14，则应将 5.8 从“边缘资源系数缩放”改为“边缘服务器数量缩放”，并重写表5-8、图5-11至图5-13及对应分析。

## 六、建议处理方式

建议不要直接在当前 DOCX 上局部替换单个数值，而是先确定第五章最终采用哪一条实验主线：

1. 如果坚持使用当前“论文轻量版主线”：保留 Exp-5、Exp-6、Exp-8，则需要在报告或正文中说明这些是论文版精简实验，避免与 Exp-12/13/14 混淆。
2. 如果采用“当前最新实验主线”：建议更新：
   - 5.3：替换为 Exp-12.3；
   - 5.4：替换为 Exp-13；
   - 5.8：替换为 Exp-14；
   - 同步替换图5-3至图5-6、图5-11至图5-13；
   - 顺手检查图5-7至图5-10是否需要重嵌当前最新 PNG。

优先级建议：
- 高：5.3、5.4、5.8 版本口径统一。
- 中：图5-7、图5-8、图5-9、图5-10重新嵌入当前 outputs 中对应图片。
- 低：表5-2 total_energy 最大值从 2.8100 调整为 2.8170。

## 七、是否建议继续修改正文

建议继续修改正文，但不要盲目全量替换。最稳妥的下一步是先由作者确认第五章最终采用：

- 方案 A：保留当前 Exp-5/Exp-6/Exp-8 论文版结果；
- 方案 B：升级到 Exp-12.3/Exp-13/Exp-14 最新结果。

如果选择方案 B，则需要同步改表、改图、改正文分析，否则会出现表图数据与文字结论不一致的问题。
