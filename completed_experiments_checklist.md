# Completed Experiments Checklist

Checked on 2026-07-03. Scope: Exp-1, Exp-5, Exp-6, Exp-7, Exp-10, Exp-11.

Test command used for this checklist:

```bash
python -m unittest tests.test_exp1_surrogate_accuracy tests.test_exp5_hv_igd_convergence tests.test_exp5_paper_outputs tests.test_exp6_ablation_study tests.test_exp6_paper_outputs tests.test_exp7_cvr_deterministic_counterexample tests.test_exp7_det_vs_sablea_paper_outputs tests.test_exp10_interval_boundary_search tests.test_exp10_multiseed_paper_outputs tests.test_exp11_representative_solutions
```

Result: passed, `Ran 12 tests ... OK`.

## Exp-1

- Experiment name: Trained surrogate global prediction accuracy validation
- Run command:

```bash
python -m experiments.exp1_surrogate_accuracy
```

- Run scripts:
  - `experiments/exp1_surrogate_accuracy.py`
- Test files:
  - `tests/test_exp1_surrogate_accuracy.py`
- Output tables:
  - `outputs/tables/exp1_surrogate_metrics.csv`
  - `outputs/tables/exp1_prediction_errors.csv`
  - `outputs/tables/exp1_error_percentiles.csv`
- Output figures:
  - `outputs/figures/exp1_delay_error_cdf.png`
  - `outputs/figures/exp1_energy_error_cdf.png`
- Test passed: yes
- Paper-ready: yes
- Still needed: optional sample-size sensitivity analysis. Current metrics, error details, percentiles, and CDF figures are enough for the main paper experiment.

## Exp-5

- Experiment name: Multi-algorithm HV/IGD convergence comparison
- Run command:

```bash
python -m experiments.exp5_hv_igd_convergence
python -m experiments.exp5_paper_outputs
```

- Run scripts:
  - `experiments/exp5_hv_igd_convergence.py`
  - `experiments/exp5_paper_outputs.py`
- Test files:
  - `tests/test_exp5_hv_igd_convergence.py`
  - `tests/test_exp5_paper_outputs.py`
- Output tables:
  - `outputs/tables/exp5_hv_igd_raw.csv`
  - `outputs/tables/exp5_hv_igd_summary.csv`
  - `outputs/tables/table_exp5_final_hv_igd_summary.csv`
- Output figures:
  - `outputs/figures/exp5_hv_curve.png`
  - `outputs/figures/exp5_igd_curve.png`
- Test passed: yes
- Paper-ready: yes
- Still needed: optional extension to 30 seeds. The current 5-seed version is ready for a paper draft or group-meeting version.

## Exp-6

- Experiment name: Ablation study and online runtime overhead analysis
- Run command:

```bash
python -m experiments.exp6_ablation_study
python -m experiments.exp6_paper_outputs
```

- Run scripts:
  - `experiments/exp6_ablation_study.py`
  - `experiments/exp6_paper_outputs.py`
- Test files:
  - `tests/test_exp6_ablation_study.py`
  - `tests/test_exp6_paper_outputs.py`
- Output tables:
  - `outputs/tables/exp6_ablation_raw.csv`
  - `outputs/tables/exp6_ablation_summary.csv`
  - `outputs/tables/table_exp6_ablation_summary.csv`
- Output figures:
  - `outputs/figures/exp6_ablation_hv_igd.png`
  - `outputs/figures/exp6_runtime_comparison.png`
- Test passed: yes
- Paper-ready: yes
- Still needed: explain that the ablation is based on the current Lite implementation. For `w/o BELHS`, HV is high while IGD and runtime are worse, so the paper should not interpret HV alone.

## Exp-7

- Experiment name: Deterministic optimization counterexample and post-hoc QoS violation rate test
- Run command:

```bash
python -m experiments.exp7_cvr_deterministic_counterexample
python -m experiments.exp7_det_vs_sablea_paper_outputs
```

- Run scripts:
  - `experiments/exp7_cvr_deterministic_counterexample.py`
  - `experiments/exp7_det_vs_sablea_paper_outputs.py`
- Test files:
  - `tests/test_exp7_cvr_deterministic_counterexample.py`
  - `tests/test_exp7_det_vs_sablea_paper_outputs.py`
- Output tables:
  - `outputs/tables/exp7_cvr_summary.csv`
  - `outputs/tables/exp7_solution_diagnostics.csv`
  - `outputs/tables/table_exp7_det_vs_sablea_tradeoff.csv`
- Output figures:
  - `outputs/figures/exp7_cvr_random.png`
  - `outputs/figures/exp7_cvr_boundary.png`
  - `outputs/figures/exp7_det_vs_sablea_cvr.png`
- Test passed: yes
- Paper-ready: yes
- Still needed: optional additional counterexample scenarios. The current counterexample scenario already supports the deterministic-baseline risk argument.

## Exp-10

- Experiment name: Interval boundary search accuracy validation
- Run command:

```bash
python -m experiments.exp10_interval_boundary_search
python -m experiments.exp10_multiseed_paper_outputs
```

- Run scripts:
  - `experiments/exp10_interval_boundary_search.py`
  - `experiments/exp10_multiseed_paper_outputs.py`
- Test files:
  - `tests/test_exp10_interval_boundary_search.py`
  - `tests/test_exp10_multiseed_paper_outputs.py`
- Output tables:
  - `outputs/tables/exp10_interval_boundary_results.csv`
  - `outputs/tables/exp10_interval_boundary_errors.csv`
  - `outputs/tables/exp10_interval_boundary_summary.csv`
  - `outputs/tables/exp10_interval_boundary_multiseed_summary.csv`
  - `outputs/tables/table_exp10_boundary_multiseed.csv`
- Output figures:
  - `outputs/figures/exp10_boundary_error_comparison.png`
  - `outputs/figures/exp10_runtime_comparison.png`
  - `outputs/figures/exp10_boundary_error_bar.png`
  - `outputs/figures/exp10_online_time_bar.png`
- Test passed: yes
- Paper-ready: yes
- Still needed: optional more seeds for stronger statistical evidence. Current single-run, multi-seed summary, and paper figures are complete.

## Exp-11

- Experiment name: Representative non-dominated solutions and engineering tradeoff presentation
- Run command:

```bash
python -m experiments.exp11_representative_solutions
```

- Run scripts:
  - `experiments/exp11_representative_solutions.py`
- Test files:
  - `tests/test_exp11_representative_solutions.py`
- Output tables:
  - `outputs/tables/exp11_representative_solutions.csv`
  - `outputs/tables/exp11_solution_task_detail.csv`
  - `outputs/tables/exp11_solution_summary.csv`
  - `outputs/tables/table_exp11_representative_solutions.csv`
- Output figures:
  - `outputs/figures/exp11_pareto_representative_solutions.png`
  - `outputs/figures/exp11_assignment_heatmap.png`
  - `outputs/figures/exp11_representative_metrics_bar.png`
- Test passed: yes
- Paper-ready: yes
- Still needed: none. Representative-solution selection logic has been checked, and the paper-ready table has been generated.

