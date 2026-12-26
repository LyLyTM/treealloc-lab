"""Exact census of sampling-budget allocation over a decision tree.

Model (lab's own formalisation, inspired by the abstract of
arXiv:2612.40763; only the abstract was read):

A binary decision tree of depth ``D`` has ``K = 2**D - 1`` internal
nodes (heap indexing) and ``2**D`` leaves with rational payoffs.
Each internal node ``i`` branches left with probability ``q_i``.
Write ``reach_i`` for the probability of reaching node ``i`` and
``mu_L, mu_R`` for the mean leaf payoff of its two subtrees.  The
local branch variance is ``b_i = q_i (1-q_i) (mu_L - mu_R)**2``.

Estimating the root value from independent per-node samples leaves an
error term per node with variance ``c_i / (n_i + alpha)`` where
``n_i`` is the number of samples allocated to node ``i`` and
``alpha >= 0`` is a pseudo-count prior (``alpha = 0`` forces
``n_i >= 1`` wherever ``c_i > 0``).  Two budget accountings:

- ``local``: samples are rollouts started at the node itself, so the
  root error is scaled by ``reach_i`` and ``c_i = reach_i**2 * b_i``.
- ``trajectory``: samples are root trajectories, only a ``reach_i``
  fraction of which visit node ``i``, so ``c_i = reach_i * b_i``
  (this is also the trajectory-level variance decomposition weight).

All allocation policies, the DP optimum and the census over all
compositions are exact ``Fraction`` arithmetic.  Continuous optima
involving square roots are floats and labelled as such.
"""

from fractions import Fraction
from itertools import product
import math

F = Fraction


# ---------------------------------------------------------------- tree

def internal_count(depth):
    return 2 ** depth - 1


def node_depth(i):
    return (i + 1).bit_length() - 1


def subtree_means(depth, payoffs, qs):
    """Mean leaf payoff of every node's subtree (heap indexing)."""
    total = 2 ** (depth + 1) - 1
    mu = [F(0)] * total
    for leaf in range(2 ** depth):
        mu[2 ** depth - 1 + leaf] = F(payoffs[leaf])
    for i in range(internal_count(depth) - 1, -1, -1):
        q = F(qs[i])
        mu[i] = q * mu[2 * i + 1] + (1 - q) * mu[2 * i + 2]
    return mu


def reach_probs(depth, qs):
    reach = [F(0)] * internal_count(depth)
    reach[0] = F(1)
    for i in range(internal_count(depth)):
        q = F(qs[i])
        for child, p in ((2 * i + 1, q), (2 * i + 2, 1 - q)):
            if child < len(reach):
                reach[child] = reach[i] * p
    return reach


def branch_variances(depth, payoffs, qs):
    mu = subtree_means(depth, payoffs, qs)
    out = []
    for i in range(internal_count(depth)):
        q = F(qs[i])
        delta = mu[2 * i + 1] - mu[2 * i + 2]
        out.append(q * (1 - q) * delta * delta)
    return out


def coefficients(depth, payoffs, qs, accounting="local"):
    """Per-node error coefficients c_i under the chosen accounting."""
    reach = reach_probs(depth, qs)
    b = branch_variances(depth, payoffs, qs)
    if accounting == "local":
        return [reach[i] ** 2 * b[i] for i in range(len(b))]
    if accounting == "trajectory":
        return [reach[i] * b[i] for i in range(len(b))]
    raise ValueError(accounting)


def total_variance_decomposition(depth, payoffs, qs):
    """Var(leaf payoff) via sum_i reach_i * b_i (exact identity)."""
    reach = reach_probs(depth, qs)
    b = branch_variances(depth, payoffs, qs)
    return sum(reach[i] * b[i] for i in range(len(b)))


def leaf_variance(depth, payoffs, qs):
    mu = subtree_means(depth, payoffs, qs)
    reach = reach_probs(depth, qs)
    # leaf reach: extend one level
    leaf_reach = []
    for leaf in range(2 ** depth):
        p = F(1)
        node = 0
        for d in range(depth):
            bit = (leaf >> (depth - 1 - d)) & 1
            q = F(qs[node])
            p *= (1 - q) if bit else q
            node = 2 * node + 1 + bit
        leaf_reach.append(p)
    mean = mu[0]
    return sum(leaf_reach[j] * (F(payoffs[j]) - mean) ** 2
               for j in range(2 ** depth))


# ------------------------------------------------------- payoff families

def payoffs_root_decisive(depth):
    """Payoff decided entirely by the first branch."""
    return [F(1) if leaf < 2 ** (depth - 1) else F(0)
            for leaf in range(2 ** depth)]


def payoffs_leaf_pair(depth):
    """Only the two leftmost leaves differ: uncertainty is deep/local."""
    out = [F(0)] * 2 ** depth
    out[0] = F(1)
    return out


def payoffs_additive(depth, weights):
    """Leaf payoff = sum over depths of weights[d] * (+1 left / -1 right)."""
    out = []
    for leaf in range(2 ** depth):
        s = F(0)
        for d in range(depth):
            bit = (leaf >> (depth - 1 - d)) & 1
            s += F(weights[d]) * (-1 if bit else 1)
        out.append(s)
    return out


def payoffs_parity(depth):
    return [F(bin(leaf).count("1") % 2) for leaf in range(2 ** depth)]


def payoffs_count(depth):
    return [F(depth - bin(leaf).count("1")) for leaf in range(2 ** depth)]


def payoffs_subtree(depth):
    """Payoff 1 exactly on the left-left quarter of leaves."""
    return [F(1) if leaf < 2 ** (depth - 2) else F(0)
            for leaf in range(2 ** depth)]


# ------------------------------------------------------------- allocation

def variance(c, n, alpha=F(0)):
    """sum_i c_i / (n_i + alpha); infinite (None) if some c_i>0, n_i=alpha=0."""
    alpha = F(alpha)
    total = F(0)
    for ci, ni in zip(c, n):
        if ci == 0:
            continue
        if ni + alpha == 0:
            return None
        total += ci / (ni + alpha)
    return total


def _min_alloc(c, alpha):
    return [1 if (ci > 0 and F(alpha) == 0) else 0 for ci in c]


def uniform_alloc(c, budget, alpha=F(0)):
    """As equal as possible; remainder to the largest coefficients."""
    k = len(c)
    base, rem = divmod(budget, k)
    n = [base] * k
    order = sorted(range(k), key=lambda i: (-c[i], i))
    for i in order[:rem]:
        n[i] += 1
    return n


def uniform_depth_alloc(depth, c, budget, alpha=F(0)):
    """Equal total budget per depth level, uniform within a level."""
    levels = {}
    for i in range(len(c)):
        levels.setdefault(node_depth(i), []).append(i)
    per, rem = divmod(budget, depth)
    n = [0] * len(c)
    for d in range(depth):
        share = per + (1 if d < rem else 0)
        nodes = levels[d]
        base, r = divmod(share, len(nodes))
        for j, i in enumerate(nodes):
            n[i] = base + (1 if j < r else 0)
    return n


def proportional_alloc(weights, budget, minimum=None):
    """Largest-remainder rounding of budget * w_i / sum(w)."""
    k = len(weights)
    n = list(minimum) if minimum else [0] * k
    rest = budget - sum(n)
    if rest < 0:
        raise ValueError("budget below minimum allocation")
    total = sum(weights)
    if total == 0:
        # spread evenly
        base, rem = divmod(rest, k)
        return [n[i] + base + (1 if i < rem else 0) for i in range(k)]
    raw = [F(rest) * F(w) / F(total) for w in weights]
    floors = [r.numerator // r.denominator for r in raw]
    leftover = rest - sum(floors)
    order = sorted(range(k), key=lambda i: (-(raw[i] - floors[i]), i))
    for i in order[:leftover]:
        floors[i] += 1
    return [n[i] + floors[i] for i in range(k)]


def power_alloc(c, budget, power, alpha=F(0)):
    """n_i proportional to c_i**power (float weights, exact rounding)."""
    weights = [float(ci) ** power if ci > 0 else 0.0 for ci in c]
    minimum = _min_alloc(c, alpha)
    # largest remainder with float weights
    rest = budget - sum(minimum)
    if rest < 0:
        raise ValueError("budget below minimum allocation")
    total = sum(weights)
    if total == 0:
        return uniform_alloc(c, budget, alpha)
    raw = [rest * w / total for w in weights]
    floors = [math.floor(r) for r in raw]
    leftover = rest - sum(floors)
    order = sorted(range(len(c)), key=lambda i: (-(raw[i] - floors[i]), i))
    for i in order[:leftover]:
        floors[i] += 1
    return [minimum[i] + floors[i] for i in range(len(c))]


def greedy_alloc(c, budget, alpha=F(0), costs=None):
    """Add one sample at a time where marginal variance drop is largest.

    With ``costs`` the score is drop per unit cost and the budget is a
    cost budget; a sample that does not fit is skipped.
    """
    alpha = F(alpha)
    n = _min_alloc(c, alpha)
    spent = sum(n[i] * (costs[i] if costs else 1) for i in range(len(c)))
    if spent > budget:
        raise ValueError("budget below minimum allocation")
    while True:
        best, best_score = None, None
        for i in range(len(c)):
            cost = costs[i] if costs else 1
            if spent + cost > budget or c[i] == 0:
                continue
            drop = c[i] / (n[i] + alpha) - c[i] / (n[i] + 1 + alpha) \
                if n[i] + alpha > 0 else None
            if drop is None:
                score = None  # infinite drop: always take first
                if best_score is not None:
                    continue
                best, best_score = i, score
                break
            score = drop / cost
            if best_score is None or score > best_score:
                best, best_score = i, score
        if best is None:
            # No positive-coefficient node fits: spend any leftover on
            # the cheapest nodes (allocator believes they do not matter,
            # but the budget should not silently vanish).
            affordable = [i for i in range(len(c))
                          if spent + (costs[i] if costs else 1) <= budget]
            if not affordable:
                break
            best = min(affordable,
                       key=lambda i: ((costs[i] if costs else 1), n[i], i))
        n[best] += 1
        spent += costs[best] if costs else 1
    return n


def dp_alloc(c, budget, alpha=F(0), costs=None):
    """Exact optimum by DP over nodes (separable convex resource alloc)."""
    alpha = F(alpha)
    minimum = _min_alloc(c, alpha)
    costs = costs or [1] * len(c)
    min_cost = sum(minimum[i] * costs[i] for i in range(len(c)))
    if min_cost > budget:
        raise ValueError("budget below minimum allocation")
    # dp[i][b] = (variance, alloc tuple) using first i nodes, cost <= b
    dp = [(F(0), ())] + [None] * budget
    for i in range(len(c)):
        ndp = [None] * (budget + 1)
        for b in range(budget + 1):
            if dp[b] is None:
                continue
            ni = minimum[i]
            while b + ni * costs[i] <= budget:
                term = c[i] / (ni + alpha) if c[i] > 0 else F(0)
                nb = b + ni * costs[i]
                cand = (dp[b][0] + term, dp[b][1] + (ni,))
                if ndp[nb] is None or cand[0] < ndp[nb][0]:
                    ndp[nb] = cand
                ni += 1
        dp = ndp
    best = min((x for x in dp if x is not None), key=lambda x: x[0])
    return list(best[1])


def all_compositions(k, budget, minimum=None):
    minimum = minimum or [0] * k
    rest = budget - sum(minimum)
    if rest < 0:
        return

    def rec(idx, left):
        if idx == k - 1:
            yield [minimum[idx] + left]
            return
        for first in range(left + 1):
            for tail in rec(idx + 1, left - first):
                yield [minimum[idx] + first] + tail

    yield from rec(0, rest)


def census_mean_variance(c, budget, alpha=F(0)):
    """Mean variance over ALL feasible allocations (exact)."""
    minimum = _min_alloc(c, alpha)
    vals = [variance(c, n, alpha)
            for n in all_compositions(len(c), budget, minimum)]
    return sum(vals) / len(vals), len(vals)


def continuous_optimum(c, budget):
    """Float: min sum c_i/n_i s.t. sum n_i = budget, n_i > 0 (alpha=0).

    Value (sum sqrt(c_i))**2 / budget, attained at n_i ~ sqrt(c_i).
    """
    return sum(math.sqrt(float(ci)) for ci in c) ** 2 / budget


def continuous_uniform(c, budget):
    """Float: variance of the exactly-uniform continuous allocation."""
    return len(c) * float(sum(c)) / budget


def continuous_power(c, budget, power):
    """Float: variance of n_i proportional to c_i**power (continuous)."""
    w = [float(ci) ** power if ci > 0 else 0.0 for ci in c]
    total_w = sum(w)
    if total_w == 0:
        return float("nan")
    return sum(float(ci) / (budget * wi / total_w)
               for ci, wi in zip(c, w) if ci > 0)


# ------------------------------------------------- correlation / unknowns

def correlated_variance(c, n, rho):
    """Float variance when node errors have common correlation rho.

    Var = sum c_i/n_i + 2 rho sum_{i<j} sqrt(c_i c_j / (n_i n_j)).
    """
    terms = [math.sqrt(float(ci) / ni) for ci, ni in zip(c, n) if ci > 0]
    diag = sum(t * t for t in terms)
    cross = (sum(terms) ** 2 - diag) / 2
    return diag + 2 * rho * cross


def two_stage_expected(c, budget, pilot_per_node, flip_prob):
    """Exact expected variance of pilot-then-plug-in allocation.

    True coefficients are ``c``.  A pilot of ``pilot_per_node`` samples
    per node produces an estimate ``c_hat_i = c_i * s_i`` where the
    scale ``s_i`` is 1/4 or 4 with equal probability, then flipped
    (1/4 <-> 4) with probability ``flip_prob``... in fact the pilot
    signal is modelled directly: with probability ``1-flip_prob`` the
    estimate equals ``c_i`` exactly, otherwise it is off by a factor
    4 up or down (equal chance).  The remaining budget is allocated
    greedily against ``c_hat`` on top of the pilot samples.
    Census over all estimate patterns; exact Fraction expectation.
    """
    k = len(c)
    pilot_total = pilot_per_node * k
    if pilot_total > budget:
        raise ValueError("pilot exceeds budget")
    flip_prob = F(flip_prob)
    options = [(F(1), 1 - flip_prob), (F(4), flip_prob / 2),
               (F(1, 4), flip_prob / 2)]
    total = F(0)
    for pattern in product(options, repeat=k):
        prob = F(1)
        c_hat = []
        for i, (scale, p) in enumerate(pattern):
            prob *= p
            c_hat.append(c[i] * scale)
        # greedy on c_hat starting from pilot counts
        n = [pilot_per_node] * k
        rest = budget - pilot_total
        for _ in range(rest):
            best = max(range(k),
                       key=lambda i: c_hat[i] / n[i] - c_hat[i] / (n[i] + 1))
            n[best] += 1
        total += prob * variance(c, n)
    return total


def misspecified_variance(c, c_hat, budget, alpha=F(0)):
    """True variance when allocating greedily against wrong coefficients."""
    n = greedy_alloc(c_hat, budget, alpha)
    return variance(c, n, alpha), n
