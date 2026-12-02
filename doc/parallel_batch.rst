Parallel and Batch Fitness Evaluation
#####################################

DetPy can evaluate population fitness sequentially, with a thread/process pool, or in batch mode.
Set ``parallel_processing`` on any algorithm ``*Data`` object:

Modes
=====

.. list-table::
   :header-rows: 1
   :widths: 18 28 54

   * - Mode
     - Config
     - Behavior
   * - Sequential
     - ``None`` (default)
     - One individual at a time via ``eval()``
   * - Thread pool
     - ``['thread', N]``
     - ``N`` threads; each evaluates a slice of the population
   * - Process pool
     - ``['process', N]``
     - ``N`` processes (CPU-bound / GIL-heavy fitness)
   * - Batch
     - ``['batch']``
     - Whole population as one matrix via ``eval_batch`` (no workers)

Batch mode (``['batch']``)
==========================

Batch mode does **not** start threads or processes. DetPy builds a NumPy matrix of shape
``(population_size, dimension)`` from the current chromosomes and calls
``FitnessFunctionBase.eval_batch(X)`` once. Returned values are written back to members in order.

Use batch mode when:

* the objective is vectorized (NumPy, JAX, Torch, CUDA, …),
* the fitness API already accepts a 2-D array of candidates,
* you want lower Python call overhead than a per-member loop.

Requirements
------------

* Pass a DetPy fitness object: ``BenchmarkFitnessFunction``, ``FitnessFunction``,
  ``FitnessFunctionOpfunu``, or any subclass of ``FitnessFunctionBase``.
* A bare Python callable is **rejected** with ``TypeError`` in batch mode.
* The default ``eval_batch`` implementation loops row-by-row over ``eval()``. Override it for
  true vectorization. Without an override, batch mode is mainly an API entrypoint, not a speedup.

Example — vectorized custom fitness
-----------------------------------

.. code-block:: python

   import numpy as np
   from detpy.DETAlgs.data.alg_data import LShadeData
   from detpy.DETAlgs.lshade import LSHADE
   from detpy.models.enums.boundary_constrain import BoundaryFixing
   from detpy.models.enums.optimization import OptimizationType
   from detpy.models.fitness_function import FitnessFunctionBase


   class SphereBatch(FitnessFunctionBase):
       def eval(self, params):
           x = np.asarray(params, dtype=float)
           return float(np.sum(x * x))

       def eval_batch(self, X: np.ndarray) -> np.ndarray:
           # X: (n_individuals, n_dimensions) → length-n_individuals fitness vector
           X = np.asarray(X, dtype=float)
           return np.sum(X * X, axis=1)


   ndim = 10
   params = LShadeData(
       max_nfe=5000,
       population_size=50,
       dimension=ndim,
       lb=[-100.0] * ndim,
       ub=[100.0] * ndim,
       optimization_type=OptimizationType.MINIMIZATION,
       boundary_constraints_fun=BoundaryFixing.RANDOM,
       function=SphereBatch(),
       parallel_processing=['batch'],
   )
   results = LSHADE(params).run()

Built-in fitness classes
------------------------

``BenchmarkFitnessFunction``, ``FitnessFunction``, and ``FitnessFunctionOpfunu`` all inherit
``eval_batch``. Opfunu/CEC functions are evaluated row-by-row by default, but Population still
uses the batch entrypoint — so overriding ``eval_batch`` on a subclass is enough to vectorize
without changing the algorithm.

``FitnessFunctionWrapper`` (used internally for NFE counting) forwards ``eval_batch`` and
increments the evaluation counter by the number of rows.

Comparison example
==================

A ready-to-run comparison of sequential / thread / process / batch on CEC2017 F1 is in
``examples/example_12_parallel_modes.py``.
