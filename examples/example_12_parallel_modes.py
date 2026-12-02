"""
Example: compare sequential / thread / process / batch fitness evaluation.

Runs L-SHADE on CEC2017 F1 and prints wall time for each mode.
Requires: pip install opfunu

    set PYTHONPATH=.
    py examples/example_12_parallel_modes.py
"""
from __future__ import annotations

import time

import numpy as np
from opfunu.cec_based import F12017

from detpy.DETAlgs.data.alg_data import LShadeData
from detpy.DETAlgs.lshade import LSHADE
from detpy.models.enums.boundary_constrain import BoundaryFixing
from detpy.models.enums.optimization import OptimizationType
from detpy.models.fitness_function import FitnessFunctionOpfunu


NDIM = 10
MAX_NFE = 5000
POP_SIZE = 50
WORKERS = 4
SEED = 7


def run_mode(label: str, parallel_processing):
    np.random.seed(SEED)
    fitness = FitnessFunctionOpfunu(func_type=F12017, ndim=NDIM)
    params = LShadeData(
        max_nfe=MAX_NFE,
        population_size=POP_SIZE,
        dimension=NDIM,
        lb=[-100.0] * NDIM,
        ub=[100.0] * NDIM,
        optimization_type=OptimizationType.MINIMIZATION,
        boundary_constraints_fun=BoundaryFixing.RANDOM,
        function=fitness,
        show_plots=False,
        log_population=False,
        parallel_processing=parallel_processing,
        minimum_population_size=4,
        memory_size=5,
        best_member_percentage=0.1,
    )
    alg = LSHADE(params, verbose=False)
    t0 = time.perf_counter()
    alg.run()
    elapsed = time.perf_counter() - t0
    best = alg._pop.get_best_members(1)[0].fitness_value
    print(f"{label:12}  best={best:12.6g}  time={elapsed:7.3f}s  cfg={parallel_processing}")
    return elapsed, best


def main():
    configs = [
        ("sequential", None),
        ("thread", ["thread", WORKERS]),
        ("process", ["process", WORKERS]),
        ("batch", ["batch"]),
    ]
    print(f"L-SHADE on CEC2017 F1 | D={NDIM} NFE={MAX_NFE} pop={POP_SIZE} workers={WORKERS}")
    print("-" * 72)
    times = {}
    for label, cfg in configs:
        elapsed, _ = run_mode(label, cfg)
        times[label] = elapsed
    print("-" * 72)
    base = times["sequential"]
    print("Relative to sequential:")
    for label, elapsed in times.items():
        ratio = elapsed / base if base > 0 else float("nan")
        print(f"  {label:12}  {elapsed:7.3f}s  ({ratio:5.2f}x)")


if __name__ == "__main__":
    main()
