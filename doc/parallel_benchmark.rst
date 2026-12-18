Parallel Evaluation Benchmark
#############################

Comparison of sequential, thread-based and process-based evaluation of the objective function
for L-SHADE on a CEC2014 function, for an increasing number of workers. Requires ``opfunu``
(``pip install "detpy[benchmark]"``).

Process-based evaluation pays off mainly for computationally expensive objective functions.

.. literalinclude:: ../examples/example_11.py
   :language: python

