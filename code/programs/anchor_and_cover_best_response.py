"""Numerical tests of Lemma ax:anchor (anchor) and Lemma ax:cover (receiver cover) on explicit games.

Games: normalized, two live states s = 0, t = 1, three players, two actions.  A row is either
('dry', p_stay), with p_stay the probability of staying (1 - p_stay crosses), or ('term', vector).
Each deviator's best payoff against the profile of the lemma is computed by value iteration in floating
point (positive model: start at 0 and iterate; this converges to the optimal total reward).  After an
observable unsupported label the deviator receives a punishment value m_j(w) at the realized live state
w; m_j is approximated by a discounted minmax (discount 0.9995) over a grid of the two punishers'
mixed actions (grid 41 x 41, or 21 x 21 in the random-game screening), so it is an approximation of the
native, not the native itself.  The cover profile uses no punishments.
Instances: (i) one fixed game (players A, B, K = 0, 1, 2) with an anchor whose hypotheses hold (B issues),
an offer whose hypothesis (A1) fails (A issues; a positive gain is expected), and a cover (K relays,
(1,1,1) is played at t); (ii) random games in which s is an (HC) edge (h = 000 holds, c = 001 crosses with
probability kappa) and t is a mobile vertex (000 crosses surely); random games are drawn until 6 cover
instances have been found, and the first 20 drawn games that pass a screening of the anchor hypotheses are
used as anchor instances.  Output: honest payoffs, largest gains, and the numbers p*Pbar and pi*Pbar with
Pbar = 1 (every mark of the random games is at most 1; in the fixed game marks go up to 3, so there the
bounds p Pbar and pi Pbar of the lemmas are 3p and 3 pi).  Fixed seed.
Not modelled: cutoffs; natives are approximated as described.
"""
import itertools, random
import numpy as np

TUP = list(itertools.product((0, 1), repeat=3))


def minmax(game, j, beta=0.9995, grid=41, iters=4000):
    """discounted minmax of player j with independent punishers (grid over the two punishers)."""
    others = [i for i in range(3) if i != j]
    xs = np.linspace(0, 1, grid)
    X, Yg = np.meshgrid(xs, xs, indexing='ij')
    # value of literal aj at state u = C[u,aj] + Su[u,aj]*m[u] + Sv[u,aj]*m[1-u]  (arrays over the grid)
    C = np.zeros((2, 2, grid, grid)); Su = np.zeros_like(C); Sv = np.zeros_like(C)
    for u in range(2):
        for aj in (0, 1):
            for ao, po in (((0, 0), (1-X)*(1-Yg)), ((0, 1), (1-X)*Yg), ((1, 0), X*(1-Yg)), ((1, 1), X*Yg)):
                t = [0, 0, 0]; t[j] = aj; t[others[0]] = ao[0]; t[others[1]] = ao[1]
                row = game[u][tuple(t)]
                if row[0] == 'term': C[u, aj] += po*row[1][j]
                else: Su[u, aj] += po*beta*row[1]; Sv[u, aj] += po*beta*(1-row[1])
    m = np.zeros(2)
    for _ in range(iters):
        new = np.array([np.min(np.max(C[u]+Su[u]*m[u]+Sv[u]*m[1-u], axis=0)) for u in range(2)])
        if np.max(np.abs(new-m)) < 1e-11: m = new; break
        m = new
    return m


def best_dev(game, honest, j, punish, iters=200000):
    """honest[u] = list of 3 prob-of-label-1; j deviates arbitrarily; if j plays a label outside the
    support of honest[u][j], the row is executed and j then gets punish[w] at a live successor w."""
    W = np.zeros(2)
    for _ in range(iters):
        new = np.zeros(2)
        for u in range(2):
            vals = []
            for aj in (0, 1):
                pj = honest[u][j]
                unsupported = (aj == 1 and pj == 0) or (aj == 0 and pj == 1)
                tot = 0.0
                for t in TUP:
                    if t[j] != aj: continue
                    pr = 1.0
                    for i in range(3):
                        if i == j: continue
                        pr *= honest[u][i] if t[i] == 1 else 1-honest[u][i]
                    if pr == 0: continue
                    row = game[u][t]
                    if row[0] == 'term': tot += pr*row[1][j]
                    else:
                        cont = (lambda w: punish[w]) if unsupported else (lambda w: W[w])
                        tot += pr*(row[1]*cont(u)+(1-row[1])*cont(1-u))
                vals.append(tot)
            new[u] = max(vals)
        if np.max(np.abs(new-W)) < 1e-13: W = new; break
        W = new
    return W


def honest_payoff(game, honest, iters=200000):
    W = np.zeros((2, 3))
    for _ in range(iters):
        new = np.zeros((2, 3))
        for u in range(2):
            for t in TUP:
                pr = 1.0
                for i in range(3): pr *= honest[u][i] if t[i] == 1 else 1-honest[u][i]
                if pr == 0: continue
                row = game[u][t]
                if row[0] == 'term': new[u] += pr*np.array(row[1])
                else: new[u] += pr*(row[1]*W[u]+(1-row[1])*W[1-u])
        if np.max(np.abs(new-W)) < 1e-13: W = new; break
        W = new
    return W


def example_game():
    s, t = {}, {}
    for tu in TUP:
        A, B, K = tu
        if B == 1: s[tu] = ('term', (1, .1, 1))
        elif A == 1: s[tu] = ('term', (1, .01, 3))
        else: s[tu] = ('dry', 1.0) if K == 0 else ('dry', 0.0)
        if tu == (1, 1, 1): t[tu] = ('term', (3, 1, 1))
        elif tu == (0, 0, 0): t[tu] = ('dry', 0.0)
        else: t[tu] = ('term', (.5, .5, .5))
    return [s, t]


def random_game(rng, kappa):
    """s: H/C edge h=000 (sure hold), c=001 (cross kappa); t: mobile vertex 000 (cross 1)."""
    s, t = {}, {}
    for tu in TUP:
        if tu == (0, 0, 0): s[tu] = ('dry', 1.0); t[tu] = ('dry', 0.0)
        elif tu == (0, 0, 1): s[tu] = ('dry', 1-kappa); t[tu] = ('term', tuple(rng.uniform(.05, 1) for _ in range(3)))
        else:
            s[tu] = ('term', tuple(rng.uniform(.05, 1) for _ in range(3)))
            t[tu] = ('term', tuple(rng.uniform(.05, 1) for _ in range(3)))
    return [s, t]


def test_anchor(game, issuer, p, name):
    """anchor at s: h = 000, issuer plays 1 w.p. p, others at h labels.  Checks the lemma's
    hypotheses and reports max deviation gain."""
    honest = [[0, 0, 0], [0, 0, 0]]
    honest[0][issuer] = p
    m = [minmax(game, j) for j in range(3)]
    Xrow = [0, 0, 0]; Xrow[issuer] = 1; X = game[0][tuple(Xrow)][1]
    hyp = True
    for j in range(3):
        if j == issuer: continue
        r = [0, 0, 0]; r[j] = 1; row = game[0][tuple(r)]
        need = row[1][j] if row[0] == 'term' else max(m[j])
        hyp &= X[j] >= need
    H = honest_payoff(game, honest)[0]
    gains = []
    for j in range(3):
        W = best_dev(game, honest, j, m[j])
        gains.append(W[0]-H[j])
    print(f"{name}: hypotheses {'hold' if hyp else 'fail'}; honest {np.round(H,4)}; largest gains {np.round(gains,5)}; bound p*Pbar (Pbar=1)={p*1.0}")
    return hyp, max(gains)


def test_cover(game, xt, pi, name):
    honest = [[0, 0, pi], list(xt)]
    H = honest_payoff(game, honest)
    gains = []
    for j in range(3):
        W = best_dev(game, honest, j, [0.0, 0.0])  # no punishment used by the cover profile
        gains.append(max(W[0]-H[0][j], W[1]-H[1][j]))
    print(f"{name}: honest from s {np.round(H[0],4)}, from t {np.round(H[1],4)}; largest gains {np.round(gains,5)}; bound pi*Pbar (Pbar=1)={pi}")
    return max(gains)


NA_MAX = 20

if __name__ == "__main__":
    g = example_game()
    test_anchor(g, 1, 1e-3, "fixed game, anchor Y (B issues)")
    test_anchor(g, 0, 1e-3, "fixed game, offer X (A issues; hypothesis (A1) fails, a gain is expected)")
    test_cover(g, (1, 1, 1), 1e-3, "fixed game, cover (K relays, 111 at t)")
    rng = np.random.default_rng(7)
    na = nc = 0; worst_a = worst_c = -1
    viol = 0
    for trial in range(400):
        kappa = rng.uniform(.2, 1)
        g = random_game(rng, kappa)
        for issuer in (0, 1):
            if na >= NA_MAX: break   # at most NA_MAX anchor instances (run time)
            m = None
            X = g[0][(1, 0, 0) if issuer == 0 else (0, 1, 0)][1]
            other = 1-issuer
            Y = g[0][(1, 0, 0) if other == 0 else (0, 1, 0)][1]
            if X[other] < Y[other]: continue
            mK = minmax(g, 2, grid=21, iters=1500)
            if X[2] < max(mK)+0.02: continue
            hyp, gain = test_anchor(g, issuer, 1e-3, f"random anchor trial {trial} issuer {issuer}")
            na += 1; worst_a = max(worst_a, gain)
            if hyp and gain > 1e-3+1e-6: viol += 1
            if na >= 6: break
        # cover: t plays 111 if it is a strict-enough terminal profile and covers s floors
        D = g[1][(1, 1, 1)][1]
        ok = all(g[1][tuple(1-x if i == j else 1 for i, x in enumerate((1, 1, 1)))][1][j] <= D[j] for j in range(3))
        ok &= D[0] >= g[0][(1, 0, 0)][1][0] and D[1] >= g[0][(0, 1, 0)][1][1]
        if ok and nc < 6:
            nc += 1
            worst_c = max(worst_c, test_cover(g, (1, 1, 1), 1e-3, f"random cover trial {trial}"))
        if na >= 6 and nc >= 6: break
    print("anchor tests", na, "largest gain", worst_a, "instances with hypotheses holding and gain above the bound", viol,
          "; cover tests", nc, "largest gain", worst_c)
