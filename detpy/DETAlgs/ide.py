from detpy.DETAlgs.base import BaseAlg
from detpy.DETAlgs.data.alg_data import IDEData
from detpy.DETAlgs.methods.methods_de import selection, mutation
from detpy.DETAlgs.methods.methods_ide import ide_get_f, ide_get_cr, ide_binomial_crossing
from detpy.DETAlgs.validator.params_validator import ParameterValidator
from detpy.models.enums.boundary_constrain import fix_boundary_constraints
from detpy.models.enums.optimization import OptimizationType
import numpy as np


class IDE(BaseAlg):
    """
        IDE

        Links:
        https://www.scirp.org/journal/paperinformation?paperid=96749

        References:
        Ma, J. and Li, H. (2019) Research on Rosenbrock Function Optimization Problem Based on Improved Differential
        Evolution Algorithm.
        Journal of Computer and Communications, 7, 107-120. doi: 10.4236/jcc.2019.711008.
    """

    def __init__(self, params: IDEData, db_conn=None, db_auto_write=False, db_writing_interval=5000, verbose=False, monitor=None):
        super().__init__(IDE.__name__, params, db_conn, db_auto_write, db_writing_interval, verbose, monitor)

        ParameterValidator.int_min(
            params.y,
            1,
            "Y"
        )

        ParameterValidator.int_times_leq(
            params.y,
            2,
            params.population_size,
            "Y"
        )
        self.base_vector_schema = params.base_vector_schema
        self.y = params.y

        self._successful_mutations_last_epoch = 0
        self._current_f = None
        self._current_cr = []

    def get_monitor_metrics(self) -> dict:
        """Return IDE metrics that change during a run."""
        return {
            "successful_mutations": self._successful_mutations_last_epoch,
            "successful_mutations_rate": (
                self._successful_mutations_last_epoch / self.population_size
                if self.population_size > 0
                else 0.0
            ),
            "f_mean": 0.0 if self._current_f is None else float(self._current_f),
            "cr_mean": float(np.mean(self._current_cr)) if len(self._current_cr) else 0.0,
            "cr_std": float(np.std(self._current_cr)) if len(self._current_cr) else 0.0,
        }

    def _count_successes(self, new_population) -> int:
        count = 0
        minimize = self._pop.optimization == OptimizationType.MINIMIZATION
        for old_member, new_member in zip(self._pop.members, new_population.members):
            if (new_member < old_member) if minimize else (new_member > old_member):
                count += 1
        return count

    def next_epoch(self):
        # Calculate F and CR
        f = ide_get_f(self.nfe, self.nfe_max)
        cr_arr = ide_get_cr(self._pop)
        self._current_f = f
        self._current_cr = np.array(cr_arr, copy=True)

        # New population after mutation
        v_pop = mutation(self._pop, base_vector_schema=self.base_vector_schema,
                         optimization_type=self.optimization_type, y=self.y, f=f)

        # Apply boundary constrains on population in place
        fix_boundary_constraints(v_pop, self.boundary_constraints_fun)

        # New population after crossing
        u_pop = ide_binomial_crossing(self._pop, v_pop, cr_arr)

        # Update values before selection
        u_pop.update_fitness_values(self._function.eval, self.parallel_processing)

        # Select new population
        new_pop = selection(self._pop, u_pop)
        self._successful_mutations_last_epoch = self._count_successes(new_pop)

        # Override data
        self._pop = new_pop
