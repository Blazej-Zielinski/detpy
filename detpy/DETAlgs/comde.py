from detpy.DETAlgs.base import BaseAlg
from detpy.DETAlgs.data.alg_data import COMDEData
from detpy.DETAlgs.methods.methods_comde import calculate_cr, comde_mutation
from detpy.DETAlgs.methods.methods_de import selection, crossing
from detpy.DETAlgs.validator.params_validator import ParameterValidator
from detpy.models.enums.boundary_constrain import fix_boundary_constraints
from detpy.models.enums.optimization import OptimizationType
import numpy as np


class COMDE(BaseAlg):
    """
        COMDE

        Links:
        https://www.sciencedirect.com/science/article/pii/S0020025512000278

        References:
        Mohamed, A. W., & Sabry, H. Z. (2012). Constrained optimization based on modified differential evolution algorithm.
        In Information Sciences (Vol. 194, pp. 171–208). Elsevier BV. https://doi.org/10.1016/j.ins.2012.01.008

    """

    def __init__(self, params: COMDEData, db_conn=None, db_auto_write=False, db_writing_interval=5000, verbose=False, monitor=None):
        super().__init__(COMDE.__name__, params, db_conn, db_auto_write, db_writing_interval, verbose, monitor)

        ParameterValidator.float_between(
            params.crossover_rate,
            0.0,
            1.0,
            "Crossover rate"
        )

        self.crossover_rate = params.crossover_rate  # Cr
        self.crossing_type = params.crossing_type

        self._successful_mutations_last_epoch = 0
        self._current_f = []
        self._current_cr = None

    def get_monitor_metrics(self) -> dict:
        """Return COMDE metrics that change during a run."""
        return {
            "successful_mutations": self._successful_mutations_last_epoch,
            "successful_mutations_rate": (
                self._successful_mutations_last_epoch / self.population_size
                if self.population_size > 0
                else 0.0
            ),
            "f_mean": float(np.mean(self._current_f)) if len(self._current_f) else 0.0,
            "f_std": float(np.std(self._current_f)) if len(self._current_f) else 0.0,
            "cr_mean": 0.0 if self._current_cr is None else float(self._current_cr),
        }

    def _count_successes(self, new_population) -> int:
        count = 0
        minimize = self._pop.optimization == OptimizationType.MINIMIZATION
        for old_member, new_member in zip(self._pop.members, new_population.members):
            if (new_member < old_member) if minimize else (new_member > old_member):
                count += 1
        return count

    def next_epoch(self):
        # Calculate not constant cr depend on generation number
        cr = calculate_cr(self.nfe, self.nfe_max)
        self._current_cr = cr
        self._current_f = []

        # New population after mutation
        v_pop = comde_mutation(self._pop, self._current_f)

        # Apply boundary constrains on population in place
        fix_boundary_constraints(v_pop, self.boundary_constraints_fun)

        # New population after crossing
        u_pop = crossing(self._pop, v_pop, cr=cr, crossing_type=self.crossing_type)

        # Update values before selection
        u_pop.update_fitness_values(self._function.eval, self.parallel_processing)

        # Select new population
        new_pop = selection(self._pop, u_pop)
        self._successful_mutations_last_epoch = self._count_successes(new_pop)

        # Override data
        self._pop = new_pop
