
from detpy.DETAlgs.base import BaseAlg
from detpy.DETAlgs.data.alg_data import EPSRDEData
from detpy.DETAlgs.methods.methods_eps_de import selection, calculate_epsilon_constrained
from detpy.DETAlgs.methods.methods_eps_deag import calculate_epsilon_level
from detpy.DETAlgs.methods.methods_eps_deg import calculate_init_epsilon_level
from detpy.DETAlgs.methods.methods_eps_rde import mutation, crossing, create_ranks, calculate_mutation_factors, calculate_crossover_rates
from detpy.DETAlgs.random.index_generator import IndexGenerator
from detpy.DETAlgs.validator.params_validator import ParameterValidator
from detpy.models.enums.boundary_constrain import fix_boundary_constraints
from detpy.models.enums.optimization import OptimizationType
import numpy as np


class EPSRDE(BaseAlg):
    """
          EPSRDE -  Epsilon Constrained Rank-Based Differential Evolution

          Links:
          https://ieeexplore.ieee.org/document/6256111

          References:
          Tetsuyuki Takahama and Setsuko Sakai
          "Efficient Constrained Optimization by the ε Constrained Rank-Based Differential Evolution",
          2012 IEEE Congress on Evolutionary Computation,
          10-15 June 2012, Brisbane, QLD, Australia doi: 10.1109/CEC.2012.6256111.
    """

    def __init__(self, params: EPSRDEData, db_conn=None, db_auto_write=False, db_writing_interval=5000, verbose=False, monitor=None):
        super().__init__(EPSRDE.__name__, params, db_conn, db_auto_write, db_writing_interval, verbose, monitor)
        ParameterValidator.float_between(
            params.min_mutation_factor,
            0.0,
            1.0,
            "min_mutation_factor"
        )

        ParameterValidator.float_between(
            params.max_mutation_factor,
            0.0,
            1.0,
            "max_mutation_factor"
        )

        ParameterValidator.min_max(
            params.min_mutation_factor,
            params.max_mutation_factor,
            "mutation_factor"
        )

        ParameterValidator.float_between(
            params.min_crossover_rate,
            0.0,
            1.0,
            "min_crossover_rate"
        )

        ParameterValidator.float_between(
            params.max_crossover_rate,
            0.0,
            1.0,
            "max_crossover_rate"
        )

        ParameterValidator.min_max(
            params.min_crossover_rate,
            params.max_crossover_rate,
            "crossover_rate"
        )

        ParameterValidator.positive_int(
            params.penalty_power,
            "penalty_power"
        )

        ParameterValidator.positive_int(
            params.control_generations,
            "control_generations"
        )

        ParameterValidator.positive_int(
            params.epsilon_scaling_factor,
            "epsilon_scaling_factor"
        )

        if params.theta is not None:
            ParameterValidator.positive_int(
                params.theta,
                "theta"
            )

        ParameterValidator.non_negative(
            params.tolerance_h,
            "tolerance_h"
        )

        self.crossing_type = params.crossing_type
        self.min_mutation_factor = params.min_mutation_factor  # min F
        self.max_mutation_factor = params.max_mutation_factor  # max F
        self.min_crossover_rate = params.min_crossover_rate  # min Cr
        self.max_crossover_rate = params.max_crossover_rate  # max Cr
        self.g_funcs = params.g_funcs  # Inequality constraints functions
        self.h_funcs = params.h_funcs  # Equality constraints functions
        self.tolerance_h = params.tolerance_h
        self.control_generations = params.control_generations
        self.epsilon_scaling_factor = params.epsilon_scaling_factor
        self.penalty_power = params.penalty_power
        self.theta = params.theta if params.theta is not None else int(0.2 * self.population_size)
        self.epsilon_constrained = calculate_epsilon_constrained(self._pop, self.g_funcs, self.h_funcs,
                                                                 self.penalty_power, self.tolerance_h)
        self.init_epsilon_level = calculate_init_epsilon_level(self.epsilon_constrained, self.theta)
        self.epsilon_level = self.init_epsilon_level
        self.ranks = create_ranks(self.epsilon_constrained)
        self._index_gen = IndexGenerator()

        self._successful_mutations_last_epoch = 0
        self._current_f = []
        self._current_cr = []

    def get_monitor_metrics(self) -> dict:
        """Return EPSRDE metrics that change during a run."""
        return {
            "epsilon_level": float(self.epsilon_level),
            "successful_mutations": self._successful_mutations_last_epoch,
            "successful_mutations_rate": (
                self._successful_mutations_last_epoch / self.population_size
                if self.population_size > 0
                else 0.0
            ),
            "f_mean": float(np.mean(self._current_f)) if len(self._current_f) else 0.0,
            "f_std": float(np.std(self._current_f)) if len(self._current_f) else 0.0,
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
        ranks = []
        for i in range(self.population_size):
            r1 = self._index_gen.generate_unique(self.population_size, [i])
            r2 = self._index_gen.generate_unique(self.population_size, [i, r1])
            r3 = self._index_gen.generate_unique(self.population_size, [i, r1, r2])
            ranks.append([r1, r2, r3])
        mutation_factors = calculate_mutation_factors(self.population_size, self.ranks, ranks, self.min_mutation_factor, self.max_mutation_factor)
        crossover_rates = calculate_crossover_rates(self.population_size, self.ranks, ranks, self.min_crossover_rate, self.max_crossover_rate)
        self._current_f = list(mutation_factors)
        self._current_cr = list(crossover_rates)

        # New population after mutation
        v_pop = mutation(self._pop, f=mutation_factors, ranks=ranks)

        # Apply boundary constrains on population in place
        fix_boundary_constraints(v_pop, self.boundary_constraints_fun)

        # New population after crossing
        u_pop = crossing(self._pop, v_pop, cr=crossover_rates, crossing_type=self.crossing_type)

        # Update values before selection
        u_pop.update_fitness_values(self._function.eval, self.parallel_processing)

        u_pop_epsilon_constrained = calculate_epsilon_constrained(u_pop, self.g_funcs, self.h_funcs, self.penalty_power,
                                                                  self.tolerance_h)

        # Select new population
        new_pop = selection(self._pop, u_pop, self.epsilon_constrained, u_pop_epsilon_constrained, self.epsilon_level)
        self._successful_mutations_last_epoch = self._count_successes(new_pop)

        self.epsilon_level = calculate_epsilon_level(self.init_epsilon_level, self._epoch_number,
                                                     self.control_generations, self.epsilon_scaling_factor)
        self.epsilon_constrained = calculate_epsilon_constrained(new_pop, self.g_funcs, self.h_funcs,
                                                                 self.penalty_power, self.tolerance_h)

        self.ranks = create_ranks(self.epsilon_constrained)
        # Override data
        self._pop = new_pop
