# NSGA-II Bilevel Scheduling Experiment

这是一个最小但结构完整的双层优化实验框架，当前用于跑通：

```text
生成任务 -> 生成扰动 xi -> 生成调度方案 x
         -> 物理模型评估 -> 代理模型预测 -> 计算误差
```

外层 NSGA-II 搜索任务时长扰动 `xi`，同时最小化物理完工时间和最大化代理模型误差。内层遗传算法在给定扰动下搜索任务调度排列 `x`。

当前代理模型是轻量基线模型，故意简化任务切换时间。后续可以直接用真实机器学习模型替换 `BaselineSurrogate`。

## Project Structure

```text
main.py                    命令行入口
configs/default.json       默认实验参数
data/                      原始数据和处理后数据
src/__init__.py            Python 包入口
src/config.py              配置读取、覆盖和校验
src/problem.py             任务、扰动和物理模型
src/ga_inner.py            内层调度遗传算法
src/evaluator.py           代理预测和误差计算
src/evaluate.py            旧模块名的兼容入口
src/nsga2.py               外层 NSGA-II
src/metrics.py             误差与 Pareto 前沿摘要指标
src/experiment.py          实验组装、运行和报告
src/utils.py               随机种子和 JSON 保存
tests/                     单元测试和端到端测试
outputs/figures/           图表输出
outputs/tables/            JSON 和表格输出
outputs/checkpoints/       模型或算法检查点
outputs/logs/              日志输出
```

## Install

```powershell
python -m pip install -r requirements.txt
```

## Run

使用默认配置：

```powershell
python main.py
```

覆盖部分参数：

```powershell
python main.py --tasks 6 --population 8 --generations 3 --seed 42
```

指定配置和输出文件：

```powershell
python main.py --config configs/default.json --output outputs/tables/run_01.json
```

结果包含任务、扰动 `xi`、调度 `x`、物理指标、代理预测、误差、Pareto 前沿和实验配置。

## Test

```powershell
python -m unittest discover -s tests -v
```
