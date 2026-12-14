"""Layered strategies of the section "Reduction to literal sure absorption or no
absorption", tested on random games with two live states, three players and two
actions per player and state, whose wet rows absorb only with some probability
(mixed absorption kernels).

In each random game we fix, for each layer k = 1..N, a stationary product
profile (not necessarily an equilibrium) and compute by value iteration
(to a tolerance of 1e-14):
  V^k      honest payoff of the auxiliary game G_k (wet rows absorb surely and
           pay g + P V^{k-1}),
  eta_k    the largest unilateral regret in G_k,
  D(N,u)   the best unilateral deviation payoff in the original game against
           the layered profile, where the continuation after the N-th surviving
           wet occurrence is valued at the largest prize R (Rbar_0 in the text; worst case),
and check
  (i)  the honest stopped layered payoff equals V^N,
  (ii) D(N,u) - V^N(u) <= sum_k (1-e_min)^(N-k) eta_k + R (1-e_min)^N,
which is the recursion err_k <= eta + (1 - e_min) err_{k-1} of that section
together with the tail term Rbar_0 (1 - e_min)^N.  Here e_min (called kappa below)
is the smallest positive absorption probability of a row.
Fixed seed; 40 random games.
"""
import itertools
import numpy as np

rng = np.random.default_rng(20261213)
T = list(itertools.product((0, 1), repeat=3))


def rand_game():
    e = np.zeros((2, 8)); r = np.zeros((2, 8, 3)); P = np.zeros((2, 8, 2))
    for u in range(2):
        for j in range(8):
            if rng.random() < 0.4:
                e[u, j] = 0.0
            else:
                e[u, j] = rng.choice([1.0, rng.uniform(0.05, 0.95)])
            r[u, j] = rng.uniform(0.01, 1.0, 3)
            c = rng.uniform(0, 1)
            P[u, j] = (1 - e[u, j]) * np.array([1 - c, c]) if u == 0 else (1 - e[u, j]) * np.array([c, 1 - c])
        if np.all(e[u] == 0):
            e[u, 7] = 0.5; P[u, 7] *= 0.5 / P[u, 7].sum()
    return e, r, P


def prob(x, a, skip=None):
    p = 1.0
    for i in range(3):
        if i != skip:
            p *= x[i] if a[i] else 1 - x[i]
    return p


def solve_layer(e, r, P, xs, Vprev, i=None, iters=20000):
    """Value of auxiliary game; if i is given, player i best-responds."""
    W = np.zeros((2, 3))
    for _ in range(iters):
        Wn = np.zeros((2, 3))
        for u in range(2):
            x = xs[u]
            if i is None:
                for j, a in enumerate(T):
                    w = prob(x, a)
                    if e[u, j] > 0:
                        Wn[u] += w * (e[u, j] * r[u, j] + P[u, j] @ Vprev)
                    else:
                        Wn[u] += w * (P[u, j] @ W)
            else:
                best = -1
                for ai in (0, 1):
                    s = 0.0
                    for j, a in enumerate(T):
                        if a[i] != ai:
                            continue
                        w = prob(x, a, skip=i)
                        if e[u, j] > 0:
                            s += w * (e[u, j] * r[u, j, i] + P[u, j] @ Vprev[:, i])
                        else:
                            s += w * (P[u, j] @ W[:, i])
                    best = max(best, s)
                Wn[u, i] = best
        if np.max(np.abs(Wn - W)) < 1e-14:
            W = Wn
            break
        W = Wn
    return W


def layered_dev(e, r, P, layers, i, R, N, iters=20000):
    """Deviator i's best payoff in the original game vs layered profile."""
    D = {0: np.full(2, R)}
    for k in range(1, N + 1):
        xs = layers[k]
        W = np.zeros(2)
        for _ in range(iters):
            Wn = np.zeros(2)
            for u in range(2):
                best = -1
                for ai in (0, 1):
                    s = 0.0
                    for j, a in enumerate(T):
                        if a[i] != ai:
                            continue
                        w = prob(xs[u], a, skip=i)
                        if e[u, j] > 0:
                            s += w * (e[u, j] * r[u, j, i] + P[u, j] @ D[k - 1])
                        else:
                            s += w * (P[u, j] @ W)
                    best = max(best, s)
                Wn[u] = best
            if np.max(np.abs(Wn - W)) < 1e-14:
                W = Wn
                break
            W = Wn
        D[k] = W
    return D[N]


def layered_honest(e, r, P, layers, N):
    H = np.zeros((2, 3))
    for k in range(1, N + 1):
        H = solve_layer(e, r, P, layers[k], H)
    return H


worst = 0.0
for trial in range(40):
    e, r, P = rand_game()
    kappa = e[e > 0].min()
    R = r.max()
    N = int(rng.integers(1, 6))
    layers = {k: [rng.uniform(0.05, 0.95, 3) for _ in range(2)] for k in range(1, N + 1)}
    V = {0: np.zeros((2, 3))}
    eta = {}
    for k in range(1, N + 1):
        V[k] = solve_layer(e, r, P, layers[k], V[k - 1])
        br = np.zeros((2, 3))
        for i in range(3):
            br[:, i] = solve_layer(e, r, P, layers[k], V[k - 1], i=i)[:, i]
        eta[k] = max(0.0, (br - V[k]).max())
    H = layered_honest(e, r, P, layers, N)
    assert np.allclose(H, V[N], atol=1e-10), (H, V[N])
    bound = sum((1 - kappa) ** (N - k) * eta[k] for k in range(1, N + 1)) + R * (1 - kappa) ** N
    for i in range(3):
        Dn = layered_dev(e, r, P, layers, i, R, N)
        reg = (Dn - V[N][:, i]).max()
        assert reg <= bound + 1e-9, (trial, i, reg, bound)
        worst = max(worst, reg / bound if bound > 0 else 0)
print("Layer reduction: 40 random games passed (i) and (ii); largest ratio regret/bound = %.4f" % worst)
