# 第五章轻量主线小修说明

- 输出文件：`第三四五章主体内容合并版_轻量主线小修版.docx`
- 是否生成：是

## 已完成修改
- 文本替换：本文将该模块统一称为自适应内层搜索机制。为保持实验表格与实现标签的一致性，消融实验中使用 w/o Adaptive Gin 作为该模块的版本标签，其含义为去除自适应内层搜索中的动态调整与边界候选恢复机制。 -> 本文将该模块统一称为自适应内层搜索机制。为保持实验表格与实现标签的一致性，消融实验中使用 w/o Adaptive Inner-GA 作为该模块的版本标签，其含义为去除自适应内层搜索中的动态调整与边界候选恢复机制。
- 文本替换：为分析 SA-BLEA 中关键模块的作用，本文设计了消融实验，对完整 SA-BLEA 与去除不同模块后的版本进行比较。消融版本包括 w/o Surrogate、w/o Adaptive Gin、w/o Robust QoS 和 w/o BELHS。其中，w/o Surrogate 用于验证代理模型的贡献，w/o Adaptive Gin 用于验证自适应内层搜索机制的作用，w/o Robust QoS 用于分析鲁棒 QoS 约束的影响，w/o BELHS 用于验证边界增强采样机制对搜索质量和效率的贡献。每个版本运行 5 个随机种子，并统计 HV、IGD、CVR、在线运行时间以及物理模型和代理模型调用次数。 -> 为分析 SA-BLEA 中关键模块的作用，本文设计了消融实验，对完整 SA-BLEA 与去除不同模块后的版本进行比较。消融版本包括 w/o Surrogate、w/o Adaptive Inner-GA、w/o Robust QoS 和 w/o BELHS。其中，w/o Surrogate 用于验证代理模型的贡献，w/o Adaptive Inner-GA 用于验证自适应内层搜索机制的作用，w/o Robust QoS 用于分析鲁棒 QoS 约束的影响，w/o BELHS 用于验证边界增强采样机制对搜索质量和效率的贡献。每个版本运行 5 个随机种子，并统计 HV、IGD、CVR、在线运行时间以及物理模型和代理模型调用次数。
- 文本替换：w/o Adaptive Gin -> w/o Adaptive Inner-GA
- 文本替换：图5-5展示了不同消融版本的 HV 和 IGD 对比。由于 HV 越高越好、IGD 越低越好，本文将二者分别绘制为两个子图，以避免评价方向不同造成误读。从图中可以看出，完整 SA-BLEA 在 IGD 指标上表现最好；w/o Adaptive Gin 的 HV 和 IGD 均明显变差，说明自适应内层搜索机制对保持解集质量具有重要作用；w/o BELHS 的 HV 虽然较高，但 IGD 明显劣于完整 SA-BLEA，说明其覆盖范围可能有所扩大，但与参考前沿的接近程度下降。 -> 图5-5展示了不同消融版本的 HV 和 IGD 对比。由于 HV 越高越好、IGD 越低越好，本文将二者分别绘制为两个子图，以避免评价方向不同造成误读。从图中可以看出，完整 SA-BLEA 在 IGD 指标上表现最好；w/o Adaptive Inner-GA 的 HV 和 IGD 均明显变差，说明自适应内层搜索机制对保持解集质量具有重要作用；w/o BELHS 的 HV 虽然较高，但 IGD 明显劣于完整 SA-BLEA，说明其覆盖范围可能有所扩大，但与参考前沿的接近程度下降。
- 文本替换：实验结果表明，训练型代理模型能够较好地拟合 MEC 物理评价结果，为在线评估和边界搜索提供有效近似；在 HV 和 IGD 等指标上，SA-BLEA 获得了较好的前沿逼近表现，说明其在当前问题设置下具有较好的多目标搜索能力。消融实验进一步表明，代理预筛选、自适应内层搜索、鲁棒 QoS 约束和 BELHS 等机制对解集质量、搜索效率和约束处理均具有不同程度的贡献。 -> 实验结果表明，训练型代理模型能够较好地拟合 MEC 物理评价结果，为在线评估和边界搜索提供有效近似；在 HV 和 IGD 等指标上，SA-BLEA 获得了较好的前沿逼近表现，说明其在当前问题设置下具有较好的多目标搜索能力。消融实验进一步表明，代理辅助评价机制、自适应内层搜索、鲁棒 QoS 约束和 BELHS 等机制对解集质量、搜索效率和约束处理均具有不同程度的贡献。
- 表5-2：total_energy 最大值 2.8100 -> 2.8170
- 表5-3：IGD列名改为 IGD相对NSGA-II改善率
- 表5-3后新增 IGD 改善率说明
- 5.4末尾新增 CVR 判据说明
- 5.7新增边缘卸载比例解释句
- 5.8开头新增边缘资源缩放系数说明
- 图5-7重新嵌入：outputs\figures\exp7_det_vs_sablea_cvr.png
- 图5-8重新嵌入：outputs\figures\exp10_boundary_error_bar.png
- 图5-9重新嵌入：outputs\figures\exp10_online_time_bar.png
- 图5-10重新嵌入：outputs\figures\exp11_pareto_representative_solutions.png

## 图片重嵌状态
- 图5-7: word/media/m2_image7.png <- outputs\figures\exp7_det_vs_sablea_cvr.png
- 图5-8: word/media/m2_image8.png <- outputs\figures\exp10_boundary_error_bar.png
- 图5-9: word/media/m2_image9.png <- outputs\figures\exp10_online_time_bar.png
- 图5-10: word/media/m2_image10.png <- outputs\figures\exp11_pareto_representative_solutions.png

## 复核结果
- 第三章、第四章、第五章是否存在：是
- Heading1 标题结构是否保留：是
- 表5-1至表5-8编号完整：是
- 图5-1至图5-13编号完整：是
- 是否存在占位符 表X/图X/TODO/待补充：否
- 图片断链检查：无断链
- 图5-7至图5-10是否匹配当前 outputs 图片：{'图5-7': True, '图5-8': True, '图5-9': True, '图5-10': True}
- 表格竖线边框数量：0
- 三线表说明：本次未改动表格边框 OOXML，检测到含竖线边框表格数量为 0。

## 未执行项
- 未替换 5.3、5.4、5.8 实验主线；仍保留 Exp-5、Exp-6、旧 Exp-8 resource_factor=0.4~1.2。
- 当前环境缺少 DOCX 渲染依赖，未进行页面 PNG 视觉 QA；建议最终提交前用 Word 人工检查分页与图片位置。