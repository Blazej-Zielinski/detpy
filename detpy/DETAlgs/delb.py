from detpy.DETAlgs.base import BaseAlg
from detpy.DETAlgs.data.alg_data import DELBData
from detpy.DETAlgs.methods.methods_delb import delb_mutation, delb_selection
from detpy.DETAlgs.methods.methods_de import crossing
from detpy.DETAlgs.validator.params_validator import ParameterValidator
from detpy.models.enums.boundary_constrain import fix_boundary_constraints
from detpy.models.enums.optimization import OptimizationType
import numpy as np


class DELB(BaseAlg):
    """
    DELB

    Links:
    https://www.sciencedirect.com/science/article/pii/S037722170500281X

    References:
    Kaelo, P. & Ali, Montaz. (2006). A numerical study of some modified differential evolution algorithms.
    European Journal of Operational Research. 169. 1176-1184. 10.1016/j.ejor.2004.08.047.
    """

    def __init__(self, params: DELBData, db_conn=None, db_auto_write=False, db_writing_interval=5000, verbose=False, monitor=None):
        super().__init__(DELB.__name__, params, db_conn, db_auto_write, db_writing_interval, verbose, monitor)

        ParameterValidator.float_between(
            params.crossover_rate,
            0.0,
            1.0,
            "Crossover rate"
        )

        ParameterValidator.float_between(
            params.w_factor,
            0.0,
            1.0,
            "W factor"
        )

        self.crossover_rate = params.crossover_rate  # Cr
        self.w_factor = params.w_factor  # w
        self.crossing_type = params.crossing_type

        self._successful_mutations_last_epoch = 0
        self._current_f = []

    def get_monitor_metrics(self) -> dict:
        """Return DELB metrics that change during a run."""
        return {
            "successful_mutations": self._successful_mutations_last_epoch,
            "successful_mutations_rate": (
                self._successful_mutations_last_epoch / self.population_size
                if self.population_size > 0
                else 0.0
            ),
            "f_mean": float(np.mean(self._current_f)) if len(self._current_f) else 0.0,
            "f_std": float(np.std(self._current_f)) if len(self._current_f) else 0.0,
        }

    def _count_successes(self, new_population) -> int:
        count = 0
        minimize = self._pop.optimization == OptimizationType.MINIMIZATION
        for old_member, new_member in zip(self._pop.members, new_population.members):
            if (new_member < old_member) if minimize else (new_member > old_member):
                count += 1
        return count

    def next_epoch(self):
        self._current_f = []
        # New population after mutation
        v_pop = delb_mutation(self._pop, self._current_f)

        # Apply boundary constrains on population in place
        fix_boundary_constraints(v_pop, self.boundary_constraints_fun)

        # New population after crossing
        u_pop = crossing(self._pop, v_pop, cr=self.crossover_rate, crossing_type=self.crossing_type)

        # Update values before selection
        u_pop.update_fitness_values(self._function.eval, self.parallel_processing)

        # Select new population
        new_pop = delb_selection(self._pop, u_pop, self.w_factor, self._function.eval)

        # Apply boundary constrains after DELB selection
        fix_boundary_constraints(new_pop, self.boundary_constraints_fun)
        new_pop.update_fitness_values(self._function.eval, self.parallel_processing)
        self._successful_mutations_last_epoch = self._count_successes(new_pop)

        # Override data
        self._pop = new_pop
