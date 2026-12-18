"""
Example 13 - DetPy 3.0 feature showcase: jSO on the Rastrigin function (D = 10).

Demonstrates the features introduced in DetPy 3.0:
  * a newly added algorithm (jSO),
  * process-based parallel fitness evaluation (parallel_processing=['process', N]),
  * live monitoring with TensorBoard (TensorBoardMonitor) and CSV (CSVMonitor),
  * storing intermediate results in SQLite with a user-defined writing interval,
  * exporting results to CSV (save_metrics_to_csv / save_final_result_to_csv),
  * exporting the TensorBoard metrics as one multi-panel vector figure (PDF).

Requirements:
    pip install "detpy[tensorboard]"

Run:
    python example_13.py

Then start TensorBoard:
    tensorboard --logdir=runs

Note: on Windows (and macOS) process-based parallelism uses the "spawn" start method,
so the fitness function must be defined at module level and the optimization code
must be placed under `if __name__ == "__main__":`.
"""

import time
from pathlib import Path

import numpy as np

from detpy.DETAlgs.data.alg_data import JSOData
from detpy.DETAlgs.jso import JSO
from detpy.models.enums.boundary_constrain import BoundaryFixing
from detpy.models.enums.optimization import OptimizationType
from detpy.models.fitness_function import FitnessFunctionBase
from detpy.monitoring import CSVMonitor, TensorBoardMonitor


class Rastrigin(FitnessFunctionBase):
    """Rastrigin function, global minimum f(0, ..., 0) = 0."""

    def __init__(self):
        super().__init__()
        self.name = "rastrigin"

    def eval(self, params):
        x = np.asarray(params, dtype=float)
        return float(10.0 * x.size + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))


# Panels of the summary figure: (TensorBoard tags, title, log scale)
FIGURE_PANELS = [
    (["fitness/best"], "Best fitness", True),
    (["fitness/mean"], "Mean fitness", True),
    (["population/diversity"], "Population diversity", False),
    (["algorithm_metrics/population_size"], "Population size", False),
    (["algorithm_metrics/memory_f_mean", "algorithm_metrics/memory_cr_mean"], "Memory means of F and CR", False),
    (["algorithm_metrics/p_value"], "p (current-to-pbest)", False),
]


def export_tensorboard_figure(log_dir, output_file):
    """Read the TensorBoard event file of a run and save the metrics as one vector figure."""
    # Imported here so that worker processes (spawn) do not load plotting/TensorBoard modules.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    event_file = max(Path(log_dir).glob("events.out.tfevents.*"), key=lambda f: f.stat().st_mtime)
    acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    acc.Reload()
    available = set(acc.Tags()["scalars"])

    # Common NFE range for all panels (fitness curves end earlier once they reach 0 on a log scale).
    max_step = max(e.step for tag in available for e in acc.Scalars(tag))

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4))
    for ax, (tags, title, log_scale) in zip(axes.flat, FIGURE_PANELS):
        for tag in tags:
            if tag not in available:
                continue
            points = [(e.step, e.value) for e in acc.Scalars(tag)]
            if log_scale:
                points = [(s, v) for s, v in points if v > 0]  # log scale needs positive values
                ax.set_yscale("log")
            ax.plot(*zip(*points), linewidth=1.2, label=tag.split("/")[-1])
        if len(tags) > 1:
            ax.legend(fontsize=7)
        ax.set_title(title)
        ax.set_xlim(0, max_step)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
        ax.set_xlabel("NFE")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file)
    plt.close(fig)
    return output_file


if __name__ == "__main__":
    dimension = 10
    max_nfe = 10_000 * dimension  # CEC-style budget: 10 000 x D
    n_workers = 4                 # number of worker processes

    # Process-based evaluation pays off for computationally expensive objective
    # functions; for a cheap function such as Rastrigin it mainly illustrates the API.

    params = JSOData(
        max_nfe=max_nfe,
        population_size=100,
        dimension=dimension,
        lb=[-5.12] * dimension,
        ub=[5.12] * dimension,
        optimization_type=OptimizationType.MINIMIZATION,
        boundary_constraints_fun=BoundaryFixing.RANDOM,
        function=Rastrigin(),
        parallel_processing=["process", n_workers],
        show_plots=False,
    )

    # Live monitoring: TensorBoard event files + per-epoch CSV logs.
    # A timestamp in the experiment name keeps repeated runs separate in TensorBoard.
    experiment_name = f"jso_rastrigin_10d_{time.strftime('%Y%m%d_%H%M%S')}"
    tb_monitor = TensorBoardMonitor(
        log_dir="runs",
        experiment_name=experiment_name,
        every_nfe=1_000,
        flush_every=5,
    )
    csv_monitor = CSVMonitor(
        log_dir="runs_csv",
        experiment_name=experiment_name,
        every_nfe=1_000,
    )

    start = time.time()

    # Run 1: TensorBoard monitor + SQLite storage every 10 000 NFE.
    jso = JSO(
        params,
        db_conn="jso_rastrigin.db",
        db_auto_write=True,
        db_writing_interval=10_000,
        monitor=tb_monitor,
    )
    results = jso.run()
    print(f"jSO run time: {time.time() - start:.1f} s")

    # Export results to CSV: full per-epoch history and the final result only.
    metrics_csv = results.save_metrics_to_csv(output_dir="results", filename="jso_rastrigin_metrics.csv")
    final_csv = results.save_final_result_to_csv(output_dir="results", filename="jso_rastrigin_final.csv")
    print(f"Metrics saved to: {metrics_csv}")
    print(f"Final result saved to: {final_csv}")

    # Summary figure (vector PDF) built from the TensorBoard logs of run 1.
    figure = export_tensorboard_figure(tb_monitor.log_dir, "results/jso_rastrigin_tensorboard.pdf")
    print(f"Figure saved to: {figure}")

    # Run 2: the same configuration monitored with CSVMonitor
    # (general_metrics.csv and specific_metrics.csv in runs_csv/<experiment_name>).
    JSO(params, monitor=csv_monitor).run()

    print("To inspect the run, start: tensorboard --logdir=runs")
