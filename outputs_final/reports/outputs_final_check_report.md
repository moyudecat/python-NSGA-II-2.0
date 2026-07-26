# outputs_final 检查报告

- 检查依据：`三四五修订版_最终提交候选版.docx`
- 操作原则：未重新运行任何实验；未修改源码、实验数据、Word 文件、图片文件和既有 outputs 目录；未复制 .docx/.wps 到 outputs_final。

## 检查项
- 通过：outputs_final/figures 下是否正好 13 张 PNG。实际 13 张
- 通过：outputs_final/tables 下是否正好 8 个 CSV。实际 8 个
- 通过：所有图片是否非空白。空白图片：无
- 通过：图5-6是否为最终 v5 版本。目标/Word/v5 哈希一致：True
- 通过：表5-2 total_energy 最大值是否为 2.8170。实际 2.8170
- 通过：是否无 w/o Adaptive Gin。
- 通过：是否无 SA-BLEA-Lite。
- 通过：是否无 .docx、.wps 文件。命中：无
- 通过：是否无 preview、audit、backup、old 临时结果。命中：无
- 通过：是否无空文件。空文件：无
- 通过：是否生成 figure_mapping.md、table_mapping.md 和 README.md。
- 通过：表5-3列名是否为“IGD相对NSGA-II改善率”。方法, HV, IGD, HV排名, IGD排名, HV相对NSGA-II变化, IGD相对NSGA-II改善率
- 通过：表5-4消融标签是否为 w/o Adaptive Inner-GA。

## 图片非空白检查明细
- fig5_10_representative_solutions.png: 3483x2457, stddev_max=30.6260, 非空白=True
- fig5_11_resource_delay_energy.png: 3482x3238, stddev_max=34.1778, 非空白=True
- fig5_12_resource_offloading_ratio.png: 3483x2276, stddev_max=34.2590, 非空白=True
- fig5_13_resource_qos_rate.png: 3484x2276, stddev_max=35.5592, 非空白=True
- fig5_1_delay_error_cdf.png: 3303x2218, stddev_max=32.6101, 非空白=True
- fig5_2_energy_error_cdf.png: 3303x2218, stddev_max=33.0691, 非空白=True
- fig5_3_hv_convergence.png: 3663x2338, stddev_max=42.5542, 非空白=True
- fig5_4_igd_convergence.png: 3663x2338, stddev_max=42.3157, 非空白=True
- fig5_5_ablation_hv_igd.png: 4378x3654, stddev_max=92.6678, 非空白=True
- fig5_6_ablation_runtime_eval_count.png: 4339x3932, stddev_max=79.9962, 非空白=True
- fig5_7_det_vs_sablea_cvr.png: 3423x2275, stddev_max=87.3472, 非空白=True
- fig5_8_boundary_error.png: 3663x2327, stddev_max=77.4981, 非空白=True
- fig5_9_online_time.png: 3663x2329, stddev_max=73.3050, 非空白=True

## 图5-6哈希核对
- outputs_final: e06556add97e99740559004c5f635b8ea4e6e7a80b9c070ae10b6301b01d902a
- final Word image58: e06556add97e99740559004c5f635b8ea4e6e7a80b9c070ae10b6301b01d902a
- figures_beautified_v5: e06556add97e99740559004c5f635b8ea4e6e7a80b9c070ae10b6301b01d902a

## 文件数量
- PNG：13
- CSV：8
- 总文件数：24
