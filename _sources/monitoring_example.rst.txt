Monitoring with TensorBoard and CSV
###################################

DetPy 3.0 can monitor optimization runs with ``CSVMonitor`` and ``TensorBoardMonitor``
(module ``detpy.monitoring``). Every algorithm reports standard metrics (best, mean and standard
deviation of the fitness, population diversity, epoch time, evaluations per second) and its own
algorithm-specific metrics returned by ``get_monitor_metrics()``.

TensorBoard support is optional:

.. code-block:: bash

   pip install "detpy[tensorboard]"

After a run, start the dashboard with:

.. code-block:: bash

   tensorboard --logdir=runs

Example - LSHADE-RSP with CSV and TensorBoard monitors
======================================================

.. literalinclude:: ../examples/example_10.py
   :language: python

Example - jSO with process-based evaluation, TensorBoard, SQLite and CSV export
===============================================================================

.. literalinclude:: ../examples/example_13.py
   :language: python
