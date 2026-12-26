"""Benchmark tables for treealloc-lab (exact Fraction unless labelled)."""

import random
from fractions import Fraction as F

from treealloc.core import (
    census_mean_variance, coefficients, continuous_optimum,
    continuous_power, continuous_uniform, correlated_variance, dp_alloc,
    greedy_alloc, internal_count, misspecified_variance, payoffs_additive,
    payoffs_count, payoffs_leaf_pair, payoffs_parity, payoffs_root_decisive,
    payoffs_subtree, power_alloc, proportional_alloc, two_stage_expected,
    uniform_alloc, uniform_depth_alloc, variance,
)
from treealloc.core import _min_alloc

QS3 = [F(1, 2)] * 7
FAMILIES3 = [
    ("root-decisive", payoffs_root_decisive(3)),
    ("leaf-pair", payoffs_leaf_pair(3)),
    ("additive-eq", payoffs_additive(3, [1, 1, 1])),
    ("additive-decay", payoffs_additive(3, [4, 2, 1])),
    ("additive-grow", payoffs_additive(3, [1, 2, 4])),
    ("parity", payoffs_parity(3)),
    ("count", payoffs_count(3)),
    ("subtree", payoffs_subtree(3)),
]


def ratio(a, b):
    return float(a / b)


def table1_families():
    print("== 1. Payoff families, depth 3, B=28, local accounting ==")
    print(f"{'family':16} {'uni':>9} {'prop-c':>9} {'sqrt':>9} {'DP':>9} "
          f"{'uni/DP':>8} {'prop/DP':>8}")
    for name, pay in FAMILIES3:
        c = coefficients(3, pay, QS3)
        u = variance(c, uniform_alloc(c, 28))
        p = variance(c, proportional_alloc(c, 28,
                                           minimum=_min_alloc(c, F(0))))
        s = variance(c, power_alloc(c, 28, 0.5))
        d = variance(c, dp_alloc(c, 28))
        print(f"{name:16} {float(u):9.4f} {float(p):9.4f} {float(s):9.4f} "
              f"{float(d):9.4f} {ratio(u, d):8.4f} {ratio(p, d):8.4f}")


def table2_accounting():
    print("\n== 2. Budget accounting flips the coefficients (B=28) ==")
    print(f"{'family':16} {'uni/DP local':>13} {'uni/DP traj':>12} "
          f"{'DP alloc local':>24} {'DP alloc traj':>24}")
    for name, pay in FAMILIES3:
        cl = coefficients(3, pay, QS3, "local")
        ct = coefficients(3, pay, QS3, "trajectory")
        rl = ratio(variance(cl, uniform_alloc(cl, 28)),
                   variance(cl, dp_alloc(cl, 28)))
        rt = ratio(variance(ct, uniform_alloc(ct, 28)),
                   variance(ct, dp_alloc(ct, 28)))
        print(f"{name:16} {rl:13.4f} {rt:12.4f} "
              f"{str(dp_alloc(cl, 28)):>24} {str(dp_alloc(ct, 28)):>24}")


def table3_power():
    print("\n== 3. Continuous power allocations n ~ c^p (float) ==")
    print("additive-decay c = [16,1,1,1/16 x4], B=28; uniform = "
          f"{continuous_uniform(coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3), 28):.4f}")
    c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)
    for p in (0.0, 0.25, 1 / 3, 0.5, 0.75, 1.0, 1.5, 2.0):
        print(f"  p={p:6.3f}  var={continuous_power(c, 28, p):12.4f}")
    print(f"  continuous optimum (p=1/2): {continuous_optimum(c, 28):.4f}")


def table4_budget_depth():
    print("\n== 4. Uniform/DP ratio by depth (B = 4K) and by budget ==")
    for depth in range(1, 7):
        qs = [F(1, 2)] * internal_count(depth)
        cells = []
        for name, pay in [
                ("root", payoffs_root_decisive(depth)),
                ("eq", payoffs_additive(depth, [1] * depth)),
                ("decay", payoffs_additive(
                    depth, [2 ** (depth - 1 - d) for d in range(depth)])),
                ("parity", payoffs_parity(depth)),
                ("leafpair", payoffs_leaf_pair(depth))]:
            c = coefficients(depth, pay, qs)
            budget = 4 * len(c)
            # greedy = DP optimum for equal costs (tested); DP at depth 6
            # with B=252 is slow, so use greedy there.
            opt = variance(c, greedy_alloc(c, budget))
            cells.append(f"{name}={ratio(variance(c, uniform_alloc(c, budget)), opt):.3f}")
        print(f"  D={depth} K={internal_count(depth):3d}  " + "  ".join(cells))
    c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)
    for budget in (7, 8, 10, 14, 21, 28, 56, 112):
        u = variance(c, uniform_alloc(c, budget))
        d = variance(c, dp_alloc(c, budget))
        p = variance(c, proportional_alloc(c, budget,
                                           minimum=_min_alloc(c, F(0))))
        print(f"  decay B={budget:4d} uni/DP={ratio(u, d):.4f} "
              f"prop/DP={ratio(p, d):.4f} DP alloc={dp_alloc(c, budget)}")


def table5_alpha():
    print("\n== 5. Pseudo-count prior alpha (additive-decay) ==")
    c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)
    for alpha in (F(0), F(1, 4), F(1, 2), F(1), F(2), F(4), F(16)):
        cells = []
        for budget in (3, 7, 14, 28):
            if budget < sum(_min_alloc(c, alpha)):
                cells.append(f"B={budget}: infeasible")
                continue
            u = variance(c, uniform_alloc(c, budget), alpha)
            d = variance(c, dp_alloc(c, budget, alpha), alpha)
            cells.append(f"B={budget}: uni/DP={ratio(u, d):.3f} "
                         f"alloc={dp_alloc(c, budget, alpha)}")
        print(f"  alpha={str(alpha):>5}  " + " | ".join(cells))


def table6_uniform_variants():
    print("\n== 6. Uniform-per-node vs uniform-per-depth (B=42) ==")
    for name, pay in FAMILIES3:
        c = coefficients(3, pay, QS3)
        u = variance(c, uniform_alloc(c, 42))
        ud = variance(c, uniform_depth_alloc(3, c, 42))
        d = variance(c, dp_alloc(c, 42))
        print(f"  {name:16} node={float(u):9.4f} depth={float(ud):9.4f} "
              f"DP={float(d):9.4f} depth/node={ratio(ud, u):.4f}")


def table7_costs():
    print("\n== 7. Heterogeneous sample costs (additive-decay, cost budget 60) ==")
    c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)
    for label, costs in [("depth+1", [1, 2, 2, 3, 3, 3, 3]),
                         ("2^depth", [1, 2, 2, 4, 4, 4, 4]),
                         ("reverse", [4, 2, 2, 1, 1, 1, 1]),
                         ("deep x8", [1, 1, 1, 8, 8, 8, 8])]:
        g = variance(c, greedy_alloc(c, 60, costs=costs))
        d = variance(c, dp_alloc(c, 60, costs=costs))
        print(f"  {label:9} greedy={float(g):.4f} DP={float(d):.4f} "
              f"ratio={ratio(g, d):.4f} DP alloc={dp_alloc(c, 60, costs=costs)}")
    # worst greedy-per-cost failure found by seeded search (exact)
    c2 = [F(14), F(3), F(1, 2), F(2), F(5, 2)]
    costs2 = [5, 1, 5, 3, 6]
    g = variance(c2, greedy_alloc(c2, 25, costs=costs2))
    d = variance(c2, dp_alloc(c2, 25, costs=costs2))
    print(f"  counterexample c={[str(x) for x in c2]} costs={costs2} B=25: "
          f"greedy {greedy_alloc(c2, 25, costs=costs2)} var={float(g):.4f} vs "
          f"DP {dp_alloc(c2, 25, costs=costs2)} var={float(d):.4f} "
          f"ratio={ratio(g, d):.4f}")


def table8_correlation():
    print("\n== 8. Correlated node errors shift the best power (float, B=56) ==")
    c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)
    for rho in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        scored = [(correlated_variance(c, power_alloc(c, 56, p / 20), rho),
                   p / 20) for p in range(0, 31)]
        best_var, best_p = min(scored)
        print(f"  rho={rho:4.2f} best p={best_p:.2f} var={best_var:.4f} "
              f"p=1/2:{correlated_variance(c, power_alloc(c, 56, 0.5), rho):.4f} "
              f"p=1/3:{correlated_variance(c, power_alloc(c, 56, 1 / 3), rho):.4f} "
              f"uniform:{correlated_variance(c, uniform_alloc(c, 56), rho):.4f}")


def table9_unknown():
    print("\n== 9. Unknown coefficients: pilot + plug-in, misspecification ==")
    c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)
    print(f"  oracle DP={float(variance(c, dp_alloc(c, 28))):.4f} "
          f"uniform={float(variance(c, uniform_alloc(c, 28))):.4f} (B=28)")
    for pilot in (1, 2, 3):
        cells = []
        for flip in (F(0), F(1, 4), F(1, 2), F(1)):
            cells.append(f"flip={flip}: "
                         f"{float(two_stage_expected(c, 28, pilot, flip)):.4f}")
        print(f"  pilot={pilot}/node  " + "  ".join(cells))
    ct = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3, "trajectory")
    for label, c_hat in [("trajectory-accounting estimate", ct),
                         ("reversed coefficients", list(reversed(c))),
                         ("all-equal estimate (=uniform)", [F(1)] * 7),
                         ("root-only estimate", [c[0]] + [F(0)] * 6)]:
        value, n = misspecified_variance(c, c_hat, 28)
        shown = "inf (starved node)" if value is None else f"{float(value):.4f}"
        print(f"  misspec {label:34} alloc={n} true var={shown}")


def table10_census_random():
    print("\n== 10. Census over all allocations + random-tree census ==")
    c = coefficients(3, payoffs_additive(3, [4, 2, 1]), QS3)
    for budget in (10, 14, 21):
        mean, count = census_mean_variance(c, budget)
        print(f"  decay B={budget}: {count} allocations, mean var="
              f"{float(mean):.4f}, uniform="
              f"{float(variance(c, uniform_alloc(c, budget))):.4f}, DP="
              f"{float(variance(c, dp_alloc(c, budget))):.4f}")
    rng = random.Random(7)
    for depth in (3, 4):
        ratios, props = [], []
        for _ in range(200):
            pay = [F(rng.randint(0, 4)) for _ in range(2 ** depth)]
            qs = [F(rng.choice([1, 2, 3]), 4)
                  for _ in range(internal_count(depth))]
            cc = coefficients(depth, pay, qs)
            budget = 4 * len(cc)
            if sum(cc) == 0:
                continue
            d = variance(cc, greedy_alloc(cc, budget))  # = DP, equal costs
            ratios.append(ratio(variance(cc, uniform_alloc(cc, budget)), d))
            props.append(ratio(
                variance(cc, proportional_alloc(
                    cc, budget, minimum=_min_alloc(cc, F(0)))), d))
        ratios.sort()
        props.sort()
        n = len(ratios)
        print(f"  random trees D={depth} n={n} B=4K: uni/DP mean="
              f"{sum(ratios) / n:.4f} median={ratios[n // 2]:.4f} "
              f"p90={ratios[int(0.9 * n)]:.4f} max={ratios[-1]:.4f}; "
              f"prop/DP mean={sum(props) / n:.4f} max={props[-1]:.4f}")


def main():
    table1_families()
    table2_accounting()
    table3_power()
    table4_budget_depth()
    table5_alpha()
    table6_uniform_variants()
    table7_costs()
    table8_correlation()
    table9_unknown()
    table10_census_random()


if __name__ == "__main__":
    main()
