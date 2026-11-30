from detpy.DETAlgs.base import BaseAlg
from detpy.DETAlgs.data.alg_data import MGDEData
from detpy.DETAlgs.methods.methods_de import selection, crossing
from detpy.DETAlgs.methods.methods_mgde import mgde_mutation, mgde_adapt_threshold
from detpy.DETAlgs.validator.params_validator import ParameterValidator
from detpy.models.enums.boundary_constrain import fix_boundary_constraints
from detpy.models.enums.optimization import OptimizationType


class MGDE(BaseAlg):
    """
        MGDE

        Links:
        https://link.springer.com/article/10.1007/s10479-022-04641-3

        References:
        Zouache, D., Ben Abdelaziz, F. MGDE: a many-objective guided differential evolution with strengthened dominance
        relation and bi-goal evolution. Ann Oper Res (2022). https://doi.org/10.1007/s10479-022-04641-3
    """

    def __init__(self, params: MGDEData, db_conn=None, db_auto_write=False, db_writing_interval=5000, verbose=False, monitor=None):
        super().__init__(MGDE.__name__, params, db_conn, db_auto_write, db_writing_interval, verbose, monitor)

        ParameterValidator.positive_float(
            params.mutation_factor_f,
            "Mutation factor F"
        )

        ParameterValidator.positive_float(
            params.mutation_factor_k,
            "Mutation factor K"
        )

        ParameterValidator.float_between(
            params.crossover_rate,
            0.0,
            1.0,
            "Crossover rate"
        )

        ParameterValidator.positive_float(
            params.threshold,
            "Threshold"
        )

        ParameterValidator.positive_float(
            params.mu,
            "Mu"
        )

        self.mutation_factor_f = params.mutation_factor_f
        self.mutation_factor_k = params.mutation_factor_k
        self.crossover_rate = params.crossover_rate
        self.crossing_type = params.crossing_type
        self.threshold = params.threshold
        self.mu = params.mu
        self.generation = 1

        self._successful_mutations_last_epoch = 0

    def get_monitor_metrics(self) -> dict:
        """Return MGDE metrics for monitoring."""
        # Probability of rand_1 vs curr_to_best_1: mirrors mgde_mutation logic
        # mgde_mutation receives (nfe, nfe_max) and does: random() > (nfe-1)/(nfe_max-1)
        rand1_prob = max(0.0, 1.0 - (self.nfe - 1) / max(1, self.nfe_max - 1))
        return {
            "rand1_mutation_probability": float(rand1_prob),
            "successful_mutations": self._successful_mutations_last_epoch,
            "successful_mutations_rate": (
                self._successful_mutations_last_epoch / self.population_size
                if self.population_size > 0
                else 0.0
            ),
        }

    def _count_successes(self, new_population) -> int:
        count = 0
        minimize = self._pop.optimization == OptimizationType.MINIMIZATION
        for old_member, new_member in zip(self._pop.members, new_population.members):
            if (new_member < old_member) if minimize else (new_member > old_member):
                count += 1
        return count

    def next_epoch(self):
        # New population after mutation
        v_pop = mgde_mutation(self._pop, self.nfe, self.nfe_max, self.mutation_factor_f,
                              self.mutation_factor_k)

        # Apply boundary constrains on population in place
        fix_boundary_constraints(v_pop, self.boundary_constraints_fun)

        # New population after crossing
        u_pop = crossing(self._pop, v_pop, cr=self.crossover_rate, crossing_type=self.crossing_type)

        # Update values before selection
        u_pop.update_fitness_values(self._function.eval, self.parallel_processing)

        # Select new population
        new_pop = selection(self._pop, u_pop)
        self._successful_mutations_last_epoch = self._count_successes(new_pop)

        mgde_adapt_threshold(new_pop, self.threshold, self.mu, self._function.eval)

        # Override data
        self._pop = new_pop
