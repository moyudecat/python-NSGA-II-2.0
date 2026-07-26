# outputs_final 说明

## 本目录用途
本目录用于归档当前论文最终提交候选版第五章已经实际使用的结果文件，便于结果复现、论文图表核查和提交材料整理。

## 文件来源说明
归档依据为《三四五修订版_最终提交候选版.docx》。图片与最终 Word 内部嵌入图片逐一核对，优先复制哈希一致的 outputs 原始最终 PNG；表格从最终 Word 表格 XML 提取为 UTF-8 with BOM CSV，保证与论文最终版一致。本目录不包含 .docx 或 .wps 论文正文文件。

## 图5-1至图5-13清单
- 图5-1：代理模型系统总时延绝对误差 CDF 曲线，来源 Exp-1 / 代理模型精度实验，文件 `figures/fig5_1_delay_error_cdf.png`。
- 图5-2：代理模型系统总能耗绝对误差 CDF 曲线，来源 Exp-1 / 代理模型精度实验，文件 `figures/fig5_2_energy_error_cdf.png`。
- 图5-3：多算法 HV 收敛曲线，来源 Exp-5，文件 `figures/fig5_3_hv_convergence.png`。
- 图5-4：多算法 IGD 收敛曲线，来源 Exp-5，文件 `figures/fig5_4_igd_convergence.png`。
- 图5-5：消融实验 HV 与 IGD 对比，来源 Exp-6，文件 `figures/fig5_5_ablation_hv_igd.png`。
- 图5-6：消融实验在线运行时间与模型调用次数对比，来源 Exp-6，文件 `figures/fig5_6_ablation_runtime_eval_count.png`。
- 图5-7：Det-NSGA-II 与 SA-BLEA 事后 CVR 对比，来源 Exp-7，文件 `figures/fig5_7_det_vs_sablea_cvr.png`。
- 图5-8：区间边界误差对比，来源 Exp-10，文件 `figures/fig5_8_boundary_error.png`。
- 图5-9：在线搜索时间对比，来源 Exp-10，文件 `figures/fig5_9_online_time.png`。
- 图5-10：代表性方案时延-能耗分布，来源 Exp-11，文件 `figures/fig5_10_representative_solutions.png`。
- 图5-11：边缘资源缩放下系统总时延与总能耗变化趋势，来源 Exp-8 resource_factor，文件 `figures/fig5_11_resource_delay_energy.png`。
- 图5-12：边缘资源缩放下本地执行比例与边缘卸载比例变化趋势，来源 Exp-8 resource_factor，文件 `figures/fig5_12_resource_offloading_ratio.png`。
- 图5-13：边缘资源缩放下 QoS 满足率变化趋势，来源 Exp-8 resource_factor，文件 `figures/fig5_13_resource_qos_rate.png`。

## 表5-1至表5-8清单
- 表5-1：代理模型全局预测精度，来源 Exp-1，文件 `tables/table5_1_surrogate_global_accuracy.csv`。
- 表5-2：代理模型绝对误差分位数统计，来源 Exp-1，文件 `tables/table5_2_surrogate_error_percentiles.csv`。
- 表5-3：多算法最终 HV/IGD 对比，来源 Exp-5，文件 `tables/table5_3_algorithm_hv_igd_summary.csv`。
- 表5-4：SA-BLEA 消融实验结果，来源 Exp-6，文件 `tables/table5_4_ablation_summary.csv`。
- 表5-5：确定性优化与鲁棒优化风险—性能权衡对比，来源 Exp-7，文件 `tables/table5_5_det_vs_sablea_cvr.csv`。
- 表5-6：区间边界搜索方法多随机种子对比结果，来源 Exp-10，文件 `tables/table5_6_boundary_search_summary.csv`。
- 表5-7：代表性非支配解结果对比，来源 Exp-11，文件 `tables/table5_7_representative_solutions.csv`。
- 表5-8：边缘资源缩放实验统计结果，来源 Exp-8 resource_factor，文件 `tables/table5_8_resource_scaling_summary.csv`。

## 当前论文最终采用的轻量主线
- 5.3 使用 Exp-5。
- 5.4 使用 Exp-6。
- 5.5 使用 Exp-7。
- 5.6 使用 Exp-10。
- 5.7 使用 Exp-11。
- 5.8 使用 Exp-8 resource_factor。
- 不采用 Exp-12/Exp-13/Exp-14 作为当前最终论文主线。

## 归档边界
本目录不包含 Word 论文正文，仅用于结果复现和图表归档；不包含虚拟环境、缓存、日志、大模型权重、临时中间文件或 preview/audit/backup/old 等临时结果。
