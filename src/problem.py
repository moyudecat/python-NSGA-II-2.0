"""Task generation and the deterministic physical scheduling model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Task:
    task_id: int
    duration: float
    power: float
    due_date: float
    input_mb: float
    output_mb: float
    cpu_cycles_g: float
    service_size_mb: float
    qos_deadline_s: float
    local_cpu_ghz: float


class SchedulingProblem:
    """A small single-machine scheduling problem with uncertain durations."""

    EDGE_UPLINK_MBPS = 50.0
    EDGE_DOWNLINK_MBPS = 100.0
    EDGE_CPU_GHZ = 10.0
    CLOUD_UPLINK_MBPS = 30.0
    CLOUD_DOWNLINK_MBPS = 80.0
    BACKHAUL_MBPS = 200.0
    CLOUD_CPU_GHZ = 30.0
    TX_POWER_W = 1.5
    RX_POWER_W = 0.8
    LOCAL_ENERGY_COEFFICIENT = 0.35

    def __init__(self, tasks: list[Task], perturbation_bound: float = 0.2):
        self.tasks = tasks
        self.perturbation_bound = perturbation_bound

    @classmethod
    def random(
        cls,
        task_count: int,
        rng: np.random.Generator,
        perturbation_bound: float = 0.2,
    ) -> "SchedulingProblem":
        input_sizes = rng.uniform(1.0, 20.0, task_count)
        output_sizes = rng.uniform(0.1, 5.0, task_count)
        cpu_cycles = rng.uniform(0.5, 5.0, task_count)
        service_sizes = rng.uniform(10.0, 200.0, task_count)
        local_cpu = rng.uniform(0.8, 3.2, task_count)

        # Compatibility fields keep the current scheduling models operational.
        durations = cpu_cycles / local_cpu
        powers = rng.uniform(1.0, 5.0, task_count)
        qos_deadlines = durations * rng.uniform(1.2, 3.0, task_count)
        tasks = [
            Task(
                task_id=i,
                duration=float(durations[i]),
                power=float(powers[i]),
                due_date=float(qos_deadlines[i]),
                input_mb=float(input_sizes[i]),
                output_mb=float(output_sizes[i]),
                cpu_cycles_g=float(cpu_cycles[i]),
                service_size_mb=float(service_sizes[i]),
                qos_deadline_s=float(qos_deadlines[i]),
                local_cpu_ghz=float(local_cpu[i]),
            )
            for i in range(task_count)
        ]
        return cls(tasks, perturbation_bound)

    @property
    def dimension(self) -> int:
        return len(self.tasks)

    def sample_perturbation(self, rng: np.random.Generator) -> np.ndarray:
        bound = self.perturbation_bound
        return rng.uniform(-bound, bound, self.dimension)

    def clip_perturbation(self, xi: np.ndarray) -> np.ndarray:
        return np.clip(xi, -self.perturbation_bound, self.perturbation_bound)

    def physical_evaluate(self, schedule: list[int], xi: np.ndarray) -> dict[str, float]:
        """Evaluate a schedule, including sequence-dependent setup time."""
        elapsed = 0.0
        energy = 0.0
        tardiness = 0.0
        previous: int | None = None
        for task_id in schedule:
            task = self.tasks[task_id]
            duration = task.duration * (1.0 + float(xi[task_id]))
            setup = 0.0 if previous is None else 0.15 * abs(task_id - previous)
            elapsed += setup + duration
            energy += duration * task.power + 0.2 * setup
            tardiness += max(0.0, elapsed - task.due_date)
            previous = task_id
        mec_metrics = self.mec_physical_evaluate([0] * self.dimension, xi)
        return {
            "makespan": elapsed,
            "energy": energy,
            "tardiness": tardiness,
            **mec_metrics,
        }

    def mec_physical_evaluate(
        self,
        offloading: list[int],
        xi: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Evaluate per-task local, edge, or cloud execution decisions.

        Decision values are 0 for local, 1 for edge, and 2 for cloud.
        Communication rates use Mbps, data sizes use MB, and CPU demand uses
        billion cycles so that Gcycles / GHz gives seconds.
        """
        if len(offloading) != self.dimension:
            raise ValueError("offloading must contain one decision per task")
        if any(decision not in (0, 1, 2) for decision in offloading):
            raise ValueError("offloading decisions must be 0, 1, or 2")

        perturbation = np.zeros(self.dimension) if xi is None else self.clip_perturbation(xi)
        if len(perturbation) != self.dimension:
            raise ValueError("xi must contain one value per task")

        total_delay = 0.0
        total_energy = 0.0
        qos_violation = 0.0
        for task, decision in zip(self.tasks, offloading):
            metrics = self.evaluate_mec_task(
                task.task_id,
                decision,
                float(perturbation[task.task_id]),
            )
            total_delay += metrics["total_delay_s"]
            total_energy += metrics["energy_j"]
            qos_violation += max(0.0, metrics["total_delay_s"] - task.qos_deadline_s)

        return {
            "total_delay": total_delay,
            "total_energy": total_energy,
            "qos_violation": qos_violation,
        }

    def evaluate_mec_task(
        self,
        task_id: int,
        decision: int,
        xi_value: float = 0.0,
    ) -> dict[str, float | bool | str]:
        """Evaluate one MEC task under a local, edge, or cloud decision."""
        if decision not in (0, 1, 2):
            raise ValueError("decision must be 0, 1, or 2")
        task = self.tasks[task_id]
        xi_value = float(np.clip(xi_value, -self.perturbation_bound, self.perturbation_bound))
        cycles = task.cpu_cycles_g * (1.0 + xi_value)

        upload_time_s = 0.0
        edge_compute_time_s = 0.0
        local_compute_time_s = 0.0
        download_time_s = 0.0
        backhaul_time_s = 0.0
        cloud_compute_time_s = 0.0

        if decision == 0:
            location = "local"
            local_compute_time_s = cycles / task.local_cpu_ghz
            energy_j = (
                self.LOCAL_ENERGY_COEFFICIENT
                * cycles
                * task.local_cpu_ghz**2
            )
        elif decision == 1:
            location = "edge"
            upload_time_s = task.input_mb * 8.0 / self.EDGE_UPLINK_MBPS
            edge_compute_time_s = cycles / self.EDGE_CPU_GHZ
            download_time_s = task.output_mb * 8.0 / self.EDGE_DOWNLINK_MBPS
            energy_j = upload_time_s * self.TX_POWER_W + download_time_s * self.RX_POWER_W
        else:
            location = "cloud"
            upload_time_s = task.input_mb * 8.0 / self.CLOUD_UPLINK_MBPS
            backhaul_time_s = (task.input_mb + task.service_size_mb) * 8.0 / self.BACKHAUL_MBPS
            cloud_compute_time_s = cycles / self.CLOUD_CPU_GHZ
            download_time_s = task.output_mb * 8.0 / self.CLOUD_DOWNLINK_MBPS
            return_time_s = task.output_mb * 8.0 / self.BACKHAUL_MBPS
            backhaul_time_s += return_time_s
            energy_j = upload_time_s * self.TX_POWER_W + download_time_s * self.RX_POWER_W

        total_delay_s = (
            upload_time_s
            + edge_compute_time_s
            + local_compute_time_s
            + download_time_s
            + backhaul_time_s
            + cloud_compute_time_s
        )
        return {
            "execution_location": location,
            "upload_time_s": upload_time_s,
            "edge_compute_time_s": edge_compute_time_s,
            "local_compute_time_s": local_compute_time_s,
            "total_delay_s": total_delay_s,
            "energy_j": energy_j,
            "qos_satisfied": total_delay_s <= task.qos_deadline_s,
        }

    def evaluate_mec_solution(
        self,
        assignment: list[int],
        xi: np.ndarray | None = None,
    ) -> tuple[list[dict], dict[str, float | int]]:
        """Evaluate a binary local/edge assignment for all MEC tasks."""
        if len(assignment) != self.dimension:
            raise ValueError("assignment must contain one decision per task")
        if any(decision not in (0, 1) for decision in assignment):
            raise ValueError("assignment decisions must be 0 or 1")

        perturbation = np.zeros(self.dimension) if xi is None else self.clip_perturbation(xi)
        if len(perturbation) != self.dimension:
            raise ValueError("xi must contain one value per task")

        rows = []
        for task, decision in zip(self.tasks, assignment):
            metrics = self.evaluate_mec_task(
                task.task_id,
                decision,
                float(perturbation[task.task_id]),
            )
            violation_s = max(0.0, metrics["total_delay_s"] - task.qos_deadline_s)
            rows.append(
                {
                    "task_id": task.task_id,
                    "assignment": decision,
                    "input_mb": task.input_mb,
                    "output_mb": task.output_mb,
                    "cpu_cycles_g": task.cpu_cycles_g,
                    "qos_deadline_s": task.qos_deadline_s,
                    "total_delay_s": metrics["total_delay_s"],
                    "energy_j": metrics["energy_j"],
                    "qos_satisfied": metrics["qos_satisfied"],
                    "qos_violation_s": violation_s,
                }
            )

        total_tasks = len(rows)
        total_delay_s = sum(row["total_delay_s"] for row in rows)
        total_energy_j = sum(row["energy_j"] for row in rows)
        qos_satisfied_count = sum(1 for row in rows if row["qos_satisfied"])
        qos_violation_count = total_tasks - qos_satisfied_count
        total_qos_violation_s = sum(row["qos_violation_s"] for row in rows)
        max_qos_violation_s = max(row["qos_violation_s"] for row in rows)
        summary = {
            "total_tasks": total_tasks,
            "total_delay_s": total_delay_s,
            "avg_delay_s": total_delay_s / total_tasks,
            "total_energy_j": total_energy_j,
            "avg_energy_j": total_energy_j / total_tasks,
            "qos_satisfied_count": qos_satisfied_count,
            "qos_violation_count": qos_violation_count,
            "qos_satisfaction_rate": qos_satisfied_count / total_tasks,
            "total_qos_violation_s": total_qos_violation_s,
            "max_qos_violation_s": max_qos_violation_s,
            "objective_delay": total_delay_s,
            "objective_energy": total_energy_j,
            "objective_penalty": total_qos_violation_s,
        }
        return rows, summary

    def as_dict(self) -> list[dict[str, float | int]]:
        return [asdict(task) for task in self.tasks]
