import random
import unittest
from fractions import Fraction as F

from treealloc.core import (
    all_compositions, branch_variances, census_mean_variance, coefficients,
    continuous_optimum, continuous_power, continuous_uniform,
    correlated_variance, dp_alloc, greedy_alloc, internal_count,
    leaf_variance, misspecified_variance, payoffs_additive, payoffs_count,
    payoffs_leaf_pair, payoffs_parity, payoffs_root_decisive,
    payoffs_subtree, power_alloc, proportional_alloc, reach_probs,
    total_variance_decomposition, two_stage_expected, uniform_alloc,
    uniform_depth_alloc, variance,
)
from treealloc.core import _min_alloc

QS3 = [F(1, 2)] * 7


class TestTree(unittest.TestCase):
    def test_variance_decomposition_identity(self):
        rng = random.Random(3)
        for depth in (1, 2, 3, 4):
            for _ in range(20):
                pay = [F(rng.randint(0, 5)) for _ in range(2 ** depth)]
                qs = [F(rng.choice([1, 2, 3]), 4)
                      for _ in range(internal_count(depth))]
                self.assertEqual(
                    leaf_variance(depth, pay, qs),
                    total_variance_decomposition(depth, pay, qs))

    def test_reach_sums_per_depth(self):
        qs = [F(1, 4), F(3, 4), F(1, 3), F(1, 2), F(1, 5), F(2, 5), F(1, 7)]
        reach = reach_probs(3, qs)
        self.assertEqual(reach[0], 1)
        self.assertEqual(reach[1] + reach[2], 1)
        self.assertEqual(sum(reach[3:]), 1)

    def test_root_decisive_only_root_matters(self):
        c = coefficients(3, payoffs_root_decisive(3), QS3)
        self.assertEqual(c, [F(1, 4)] + [F(0)] * 6)

    def test_parity_only_deepest_matter(self):
        c = coefficients(3, payoffs_parity(3), QS3)
        self.assertEqual(c[:3], [F(0)] * 3)
        self.assertTrue(all(x == F(1, 64) for x in c[3:]))

    def test_additive_growing_weights_equal_local_coefficients(self):
        # weights doubling per depth exactly cancel reach**2 decay
        c = coefficients(3, payoffs_additive(3, [1, 2, 4]), QS3, "local")
        self.assertEqual(c, [F(1)] * 7)
        ct = coefficients(3, payoffs_additive(3, [1, 2, 4]), QS3,
                          "trajectory")
        self.assertEqual(ct, [F(1), F(2), F(2), F(4), F(4), F(4), F(4)])

    def test_accounting_ratio_is_reach(self):
        pay = payoffs_additive(3, [4, 2, 1])
        cl = coefficients(3, pay, QS3, "local")
        ct = coefficients(3, pay, QS3, "trajectory")
        reach = reach_probs(3, QS3)
        for i in range(7):
            self.assertEqual(cl[i], reach[i] * ct[i])


class TestAllocation(unittest.TestCase):
    def setUp(self):
        self.c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)

    def test_greedy_equals_dp_equal_cost(self):
        rng = random.Random(11)
        for _ in range(60):
            k = rng.randint(1, 7)
            c = [F(rng.randint(0, 16), rng.choice([1, 2, 4, 16]))
                 for _ in range(k)]
            alpha = rng.choice([F(0), F(1, 4), F(1), F(2)])
            budget = rng.randint(0, 30)
            minimum = sum(_min_alloc(c, alpha))
            if budget < minimum:
                continue
            self.assertEqual(variance(c, greedy_alloc(c, budget, alpha), alpha),
                             variance(c, dp_alloc(c, budget, alpha), alpha))

    def test_dp_matches_census_minimum(self):
        c = self.c
        budget = 12
        best = min(variance(c, n)
                   for n in all_compositions(len(c), budget,
                                             _min_alloc(c, F(0))))
        self.assertEqual(variance(c, dp_alloc(c, budget)), best)

    def test_compositions_count_and_sum(self):
        comps = list(all_compositions(7, 14, [1] * 7))
        self.assertEqual(len(comps), 1716)  # C(13, 6)
        self.assertTrue(all(sum(n) == 14 and min(n) >= 1 for n in comps))

    def test_budget_at_minimum_all_policies_equal(self):
        c = self.c
        vals = {variance(c, uniform_alloc(c, 7)),
                variance(c, dp_alloc(c, 7)),
                variance(c, greedy_alloc(c, 7)),
                variance(c, proportional_alloc(c, 7,
                                               minimum=_min_alloc(c, F(0))))}
        self.assertEqual(len(vals), 1)

    def test_proportional_to_c_equals_uniform_continuous(self):
        # n_i ~ c_i gives sum c_i/n_i = K_pos * sum(c) / B; uniform
        # gives K * sum(c) / B.  Equal iff every coefficient is > 0;
        # with zero coefficients proportional wins exactly by K/K_pos.
        for pay in (payoffs_additive(3, [4, 2, 1]), payoffs_count(3)):
            c = coefficients(3, pay, QS3)
            self.assertTrue(all(x > 0 for x in c))
            self.assertAlmostEqual(continuous_power(c, 28, 1.0),
                                   continuous_uniform(c, 28), places=12)
        c = coefficients(3, payoffs_leaf_pair(3), QS3)
        k_pos = sum(1 for x in c if x > 0)
        self.assertAlmostEqual(
            continuous_uniform(c, 28) / continuous_power(c, 28, 1.0),
            len(c) / k_pos, places=12)

    def test_sqrt_power_is_continuous_optimum(self):
        c = self.c
        self.assertAlmostEqual(continuous_power(c, 28, 0.5),
                               continuous_optimum(c, 28), places=12)
        for p in (0.0, 0.25, 1 / 3, 0.75, 1.0, 1.5):
            self.assertGreaterEqual(continuous_power(c, 28, p),
                                    continuous_optimum(c, 28) - 1e-12)

    def test_uniform_optimal_iff_equal_coefficients(self):
        c = [F(2)] * 5
        self.assertEqual(variance(c, uniform_alloc(c, 20)),
                         variance(c, dp_alloc(c, 20)))
        c2 = coefficients(3, payoffs_additive(3, [1, 2, 4]), QS3)
        self.assertEqual(variance(c2, uniform_alloc(c2, 28)),
                         variance(c2, dp_alloc(c2, 28)))

    def test_zero_coefficient_nodes_get_no_samples(self):
        c = coefficients(3, payoffs_root_decisive(3), QS3)
        n = dp_alloc(c, 28)
        self.assertEqual(n, [28] + [0] * 6)
        self.assertEqual(variance(c, uniform_alloc(c, 28))
                         / variance(c, n), 7)

    def test_alpha_allows_zero_allocation_and_small_budget(self):
        c = self.c
        n = dp_alloc(c, 3, F(1))
        self.assertEqual(sum(n), 3)
        self.assertIsNotNone(variance(c, n, F(1)))
        with self.assertRaises(ValueError):
            dp_alloc(c, 3, F(0))

    def test_uniform_depth_can_beat_and_lose_to_uniform_node(self):
        eq = coefficients(3, payoffs_additive(3, [1, 1, 1]), QS3)
        self.assertLess(variance(eq, uniform_depth_alloc(3, eq, 42)),
                        variance(eq, uniform_alloc(eq, 42)))
        grow = coefficients(3, payoffs_additive(3, [1, 2, 4]), QS3)
        self.assertGreater(variance(grow, uniform_depth_alloc(3, grow, 42)),
                           variance(grow, uniform_alloc(grow, 42)))

    def test_greedy_per_cost_can_fail(self):
        c = [F(14), F(3), F(1, 2), F(2), F(5, 2)]
        costs = [5, 1, 5, 3, 6]
        g = variance(c, greedy_alloc(c, 25, costs=costs))
        d = variance(c, dp_alloc(c, 25, costs=costs))
        self.assertGreater(g, d)
        self.assertAlmostEqual(float(g / d), 1.2667, places=3)

    def test_census_mean_above_uniform_above_optimum(self):
        mean, count = census_mean_variance(self.c, 14)
        self.assertEqual(count, 1716)
        self.assertGreater(mean, variance(self.c, uniform_alloc(self.c, 14)))
        self.assertGreater(variance(self.c, uniform_alloc(self.c, 14)),
                           variance(self.c, dp_alloc(self.c, 14)))


class TestUnknownAndCorrelation(unittest.TestCase):
    def setUp(self):
        self.c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)

    def test_two_stage_perfect_signal_recovers_oracle_at_pilot_one(self):
        # pilot 1/node + exact signal: greedy continuation = oracle here
        self.assertEqual(two_stage_expected(self.c, 28, 1, F(0)),
                         variance(self.c, dp_alloc(self.c, 28)))

    def test_two_stage_worse_with_more_pilot_and_noise(self):
        base = two_stage_expected(self.c, 28, 1, F(0))
        self.assertGreater(two_stage_expected(self.c, 28, 2, F(0)), base)
        self.assertGreater(two_stage_expected(self.c, 28, 1, F(1, 2)), base)
        self.assertLess(two_stage_expected(self.c, 28, 1, F(1)),
                        variance(self.c, uniform_alloc(self.c, 28)))

    def test_misspecified_zero_estimate_starves_node(self):
        c_hat = [self.c[0]] + [F(0)] * 6
        value, n = misspecified_variance(self.c, c_hat, 28)
        self.assertIsNone(value)  # infinite variance at alpha = 0
        self.assertEqual(n[0], 28)

    def test_misspecified_reversed_is_catastrophic(self):
        value, _ = misspecified_variance(self.c, list(reversed(self.c)), 28)
        self.assertGreater(value,
                           3 * variance(self.c, uniform_alloc(self.c, 28)))

    def test_correlation_shifts_best_power_toward_one_third(self):
        def best_power(rho):
            return min((correlated_variance(self.c,
                                            power_alloc(self.c, 56, p / 20),
                                            rho), p / 20)
                       for p in range(0, 31))[1]
        self.assertGreaterEqual(best_power(0.0), 0.5)
        self.assertLessEqual(best_power(1.0), 0.4)
        self.assertLess(
            correlated_variance(self.c, power_alloc(self.c, 56, 1 / 3), 1.0),
            correlated_variance(self.c, power_alloc(self.c, 56, 0.5), 1.0))

    def test_subtree_family(self):
        c = coefficients(3, payoffs_subtree(3), QS3)
        self.assertEqual(c, [F(1, 16), F(1, 16)] + [F(0)] * 5)


if __name__ == "__main__":
    unittest.main()
