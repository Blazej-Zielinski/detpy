"""
Example 10 — Monitoring with TensorBoard and CSV.

Demonstrates how to use TensorBoardMonitor and CSVMonitor
to track algorithm progress during optimization.

Run TensorBoard afterwards:
    tensorboard --logdir=runs
"""

import time

from opfunu.cec_based import F12014

from detpy.DETAlgs.lshadersp import LSHADERSP
from detpy.DETAlgs.data.alg_data import LSHADERSPData
from detpy.models.fitness_function import FitnessFunctionOpfunu
from detpy.models.enums import optimization, boundary_constrain
from detpy.monitoring import TensorBoardMonitor
from detpy.monitoring.csv_monitor import CSVMonitor

fitness_fun_opf = FitnessFunctionOpfunu(
    func_type=F12014,
    ndim=10
)

if __name__ == "__main__":
    num_of_nfe = 100_000
    population_size = 100
    dimension = 10

    params = LSHADERSPData(
        max_nfe=num_of_nfe,
        population_size=population_size,
        dimension=dimension,
        lb=[-100] * dimension,
        ub=[100] * dimension,
        show_plots=False,
        optimization_type=optimization.OptimizationType.MINIMIZATION,
        boundary_constraints_fun=boundary_constrain.BoundaryFixing.RANDOM,
        function=fitness_fun_opf,
        log_population=True,
        parallel_processing=['thread', 1]
    )

    # --- CSV Monitor ---
    print("=== Run with CSVMonitor ===")
    csv_monitor = CSVMonitor(
        log_dir="lshade_results_csv",
        experiment_name="run_csv",
        every_nfe=100,
        flush_every=1
    )

    start_time = time.time()
    lshadersp_csv = LSHADERSP(params, db_conn=None, db_auto_write=False, monitor=csv_monitor)
    results_csv = lshadersp_csv.run()
    elapsed_csv = time.time() - start_time

    best_fitness_csv = min(epoch.best_individual.fitness_value for epoch in results_csv.epoch_metrics)
    print(f"Best Fitness (CSV):    {best_fitness_csv}")
    print(f"Elapsed Time:          {elapsed_csv:.2f} seconds")

    # --- TensorBoard Monitor ---
    print("\n=== Run with TensorBoardMonitor ===")
    tb_monitor = TensorBoardMonitor(
        log_dir="runs",
        experiment_name="run_tb",
        flush_every=10,
        every_nfe=1000
    )

    start_time = time.time()
    lshadersp_tb = LSHADERSP(params, db_conn=None, db_auto_write=False, monitor=tb_monitor)
    results_tb = lshadersp_tb.run()
    elapsed_tb = time.time() - start_time

    best_fitness_tb = min(epoch.best_individual.fitness_value for epoch in results_tb.epoch_metrics)
    print(f"Best Fitness (TB):     {best_fitness_tb}")
    print(f"Elapsed Time:          {elapsed_tb:.2f} seconds")

    print("\nTo view TensorBoard results run:")
    print("  tensorboard --logdir=runs")
