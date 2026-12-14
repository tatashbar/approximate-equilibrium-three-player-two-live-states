"""Best-response test of the programs of the appendix paragraph "Leaf PARTIAL" on four explicit instances:
the segment (P.5) with two material monos, the weak interval 2(a) (one material mono, a window of A
followed by a relay), the weak interval 2(b) (g0 = 0, a cycle of K-, B- and A-windows), and the centered
combination of item 3.

Game: the source u is an (HC) edge with carrier K and outsiders A, B; h stays surely, c crosses with
probability kappa = 1/2.  The receiver v is a vertex (all three players are outsiders) whose dry row
crosses surely; the receiver product has only K mixing (nonquiet with probability 1/2, terminal mark D),
so alpha = 1/2.  Player order (A, K, B).  Every row at u other than h and c is terminal; the rows
with K's cross label and an outsider's nonquiet label, and the rows with two nonquiet outsiders, pay
Pbar = 3 to everyone (worst case for a deviator).  At v, K's mono pays D; a row in which A (or B) is
the only nonquiet outsider pays that player exactly its coordinate of T (a tie) and Pbar to the others;
rows with A and B both nonquiet pay Pbar to everyone.  After K's unsupported cross label (the only dry
fault) K receives an upper bound for its native: G_K at u and T_K at v.
The deviator's optimal value is computed by value iteration from 0 (least fixed point: Never pays 0)
in floating point; the honest values by a linear solve.
Output: the honest payoff from v (it must equal T), and for each player the gain at the root and the
largest gain over all program states.  Two meshes (coarse and fine; varpi, called h in the code, is the
mass of a centered period): the gains should shrink with the mesh and with varpi.  Not modelled: the receiver is a vertex; natives are replaced by upper bounds; cutoffs, caps and
the naming rule are not modelled.
"""
import numpy as np
import sys

PB = 3.0

class Prog:
    def __init__(self):
        self.u = []  # dicts: active, pulse, nxt, ret
    def add(self, active, pulse, nxt=None, ret=None):
        self.u.append(dict(active=active, pulse=pulse, nxt=nxt, ret=ret)); return len(self.u)-1

def build_window(prog, active, total, n, then_idx_fn, ret=None, kappa=1.0):
    """n-date window with total hit chance 'total' (actual TRUE for A/B, actual cross for K)."""
    per = 1-(1-total)**(1.0/n)
    pulse = per/(kappa if active == 'K' else 1.0)
    assert pulse <= 1
    idx = [prog.add(active, pulse, None, ret) for _ in range(n)]
    for k in range(n-1):
        prog.u[idx[k]]['nxt'] = idx[k+1]
    return idx

def solve(prog, X, Y, D, T, G, kappa, xK, piv, start_v_ret, label):
    nu = len(prog.u)
    rets = sorted(set(s['ret'] for s in prog.u if s['active'] == 'K') | {start_v_ret})
    vid = {r: nu+i for i, r in enumerate(rets)}
    N = nu+len(rets)
    X, Y, D, T, G = map(np.array, (X, Y, D, T, G))
    def mark_u(tau):
        aA, aK, aB = tau
        if (aA, aB) == (1, 0) and aK == 0: return X
        if (aA, aB) == (0, 1) and aK == 0: return Y
        return np.array([PB]*3)
    results = {}
    for dev in [None, 0, 1, 2]:
        # build per-state, per-deviator-label (reward vector over players, transition row)
        acts = []  # list over states of list over labels of (rew(3), row(N))
        for s in range(N):
            opts = []
            if s < nu:
                st = prog.u[s]
                prob1 = [0.0, 0.0, 0.0]
                if st['active'] is not None:
                    prob1['AKB'.index(st['active'])] = st['pulse']
                labels = [0, 1] if dev is not None else [None]
                for l in labels:
                    rew = np.zeros(3); row = np.zeros(N)
                    # distribution of tuple
                    for aA in (0, 1):
                        for aK in (0, 1):
                            for aB in (0, 1):
                                tau = (aA, aK, aB); pr = 1.0
                                for i in range(3):
                                    if dev == i:
                                        pr *= 1.0 if tau[i] == l else 0.0
                                    else:
                                        pr *= prob1[i] if tau[i] == 1 else 1-prob1[i]
                                if pr == 0: continue
                                if aA == 0 and aB == 0 and aK == 0:
                                    row[st['nxt']] += pr
                                elif aA == 0 and aB == 0 and aK == 1:
                                    if st['active'] == 'K':
                                        row[vid[st['ret']]] += pr*kappa; row[st['nxt']] += pr*(1-kappa)
                                    else:  # K's fault, dry row: native bound at actual child
                                        nat = np.array([0.0, 0, 0]); nat[1] = kappa*T[1]+(1-kappa)*G[1]
                                        rew += pr*nat
                                else:
                                    rew += pr*mark_u(tau)
                    opts.append((rew, row))
            else:
                r = rets[s-nu]
                labels = [0, 1] if dev is not None else [None]
                for l in labels:
                    rew = np.zeros(3); row = np.zeros(N)
                    for aA in (0, 1):
                        for aK in (0, 1):
                            for aB in (0, 1):
                                tau = (aA, aK, aB); pr = 1.0
                                p1 = [0.0, xK, 0.0]
                                for i in range(3):
                                    if dev == i:
                                        pr *= 1.0 if tau[i] == l else 0.0
                                    else:
                                        pr *= p1[i] if tau[i] == 1 else 1-p1[i]
                                if pr == 0: continue
                                if tau == (0, 0, 0):
                                    row[r] += pr*(1-piv); row[s] += pr*piv
                                elif tau == (0, 1, 0):
                                    rew += pr*D
                                elif tau in [(1, 0, 0), (1, 1, 0)]:
                                    m = np.array([PB]*3); m[0] = T[0]; rew += pr*m
                                elif tau in [(0, 0, 1), (0, 1, 1)]:
                                    m = np.array([PB]*3); m[2] = T[2]; rew += pr*m
                                else:
                                    rew += pr*np.array([PB]*3)
                    opts.append((rew, row))
            acts.append(opts)
        if dev is None:
            R = np.array([o[0][0] for o in acts]); P = np.array([o[0][1] for o in acts])
            Vh = np.linalg.solve(np.eye(N)-P, R)  # honest program is proper
            results['honest'] = Vh
        else:
            R = np.array([[o[k][0][dev] for k in range(2)] for o in acts])
            P = np.array([[o[k][1] for k in range(2)] for o in acts])
            V = np.zeros(N)
            for it in range(400000):
                Vn = np.max(R+np.einsum('skn,n->sk', P, V), axis=1)
                if np.max(np.abs(Vn-V)) < 1e-14: V = Vn; break
                V = Vn
            results[dev] = V
    Vh = results['honest']; s0 = vid[start_v_ret]
    print("== %s ==" % label)
    print(" honest payoff from v:", np.round(Vh[s0], 6), " target T:", np.round(T, 6))
    worst = 0.0
    for i in range(3):
        gain_root = results[i][s0]-Vh[s0][i]
        gain_all = np.max(results[i]-Vh[:, i])
        worst = max(worst, gain_all)
        print("  player %s: BR from v %.6f, gain at root %.2e, max gain over program states %.2e"
              % ('AKB'[i], results[i][s0], gain_root, gain_all))
    return worst

def p5_program(L, theta, h, kappa, nQ, nw):
    pr = Prog()
    # S-mode period: windows A, B, K (omit zero weights); conditional chances
    order = [('A', theta[0]), ('B', theta[1]), ('K', theta[2])]
    # placeholder build: S-mode first, then the Q-prefix pointing to S start
    S_idx = []; acc = 0.0
    wins = []
    for (pl, th) in order:
        if th <= 0: continue
        cj = h*th/(1-h*acc); acc += th
        wins.append((pl, cj))
    # build S windows
    first = None; prev_last = None; all_w = []
    for (pl, cj) in wins:
        idx = build_window(pr, pl, cj, nw, None, ret='Q', kappa=kappa)
        all_w.append(idx)
    for k in range(len(all_w)):
        last = all_w[k][-1]; nxt = all_w[(k+1) % len(all_w)][0]
        pr.u[last]['nxt'] = nxt
    S_start = all_w[0][0]
    if L > 0:
        q = build_window(pr, 'K', L, nQ, None, ret='Q', kappa=kappa)
        pr.u[q[-1]]['nxt'] = S_start
        Q_start = q[0]
    else:
        Q_start = S_start
    for s in pr.u:
        if s['ret'] == 'Q': s['ret'] = Q_start
    return pr, Q_start

def run(hs, nQ, nO, relay_p, nC):
    """hs: period masses varpi; nQ: dates of a K-window; nO: dates of an outsider window;
    relay_p: relay sprinkle; nC: dates per window of the centered calendar."""
    kappa = 0.5; worst = {}
    # ---- Instance 1: P.5 segment, two material monos, D in region I (two gifts)
    G = [2, 2, 2]; X = [2, 3, 1]; Y = [1, 1, 2]; D = [3, 2, 3]
    alpha, lam = 0.5, 0.5
    Q = [(1-lam)*G[i]+lam*D[i] for i in range(3)]
    T = [alpha*D[i]+(1-alpha)*Q[i] for i in range(3)]
    S = [0.3*X[i]+0.3*Y[i]+0.4*T[i] for i in range(3)]
    assert np.allclose(S, G)
    L = lam/(alpha+(1-alpha)*lam)
    # receiver: vertex crossing surely (piv=0), K mixes 1/2 -> alpha = 1/2
    for h in hs:
        pr, Qs = p5_program(L, (0.3, 0.3, 0.4), h, kappa, nQ=nQ, nw=1)
        worst[('P5', h)] = solve(pr, X, Y, D, T, G, kappa, 0.5, 0.0, Qs, "segment (P.5), two material monos, varpi=%g" % h)
    # ---- Instance 2: weak interval 2(a) (one material mono X, X-G=(0,0,-1), D=G+e_B, w'=0.4)
    G = [2, 2, 2]; X = [2, 2, 1]; Y = [2.5, 1, 2]; D = [2, 2, 3]; wq = 0.4
    Q = [2, 2, 2+wq]; T = [alpha*D[i]+(1-alpha)*Q[i] for i in range(3)]
    p = alpha*(1-wq)/(1+alpha*1+(1-alpha)*wq)
    pr = Prog()
    a_idx = build_window(pr, 'A', p, nO, None)
    relay = pr.add('K', relay_p, None, None)
    pr.u[relay]['nxt'] = relay
    pr.u[a_idx[-1]]['nxt'] = relay
    pr.u[relay]['ret'] = a_idx[0]
    worst['weak1'] = solve(pr, X, Y, D, T, G, kappa, 0.5, 0.0, a_idx[0], "weak interval 2(a) (A-window p=%.4f, then K relay)" % p)
    # ---- Instance 3: weak interval 2(b) (g0=0): X=(2,3,1), Y=(2,1,2), D=(2,2,3), w'=0.5
    G = [2, 2, 2]; X = [2, 3, 1]; Y = [2, 1, 2]; D = [2, 2, 3]; wq = 0.5
    pA = wq/(1+wq); uK = pA; pB = uK/(1+uK); pK = wq/1
    Q = [2, 2, 2+wq]; T = [alpha*D[i]+(1-alpha)*Q[i] for i in range(3)]
    piK = pK/(alpha+(1-alpha)*pK)
    pr = Prog()
    wK = build_window(pr, 'K', piK, nQ, None, ret=None, kappa=kappa)
    wB = build_window(pr, 'B', pB, nO, None)
    wA = build_window(pr, 'A', pA, nO, None)
    pr.u[wK[-1]]['nxt'] = wB[0]; pr.u[wB[-1]]['nxt'] = wA[0]; pr.u[wA[-1]]['nxt'] = wK[0]
    for k in wK: pr.u[k]['ret'] = wK[0]
    worst['weak2'] = solve(pr, X, Y, D, T, G, kappa, 0.5, 0.0, wK[0], "weak interval 2(b) (K->B->A windows, K-window cross chance psi_K %.4f)" % piK)
    # ---- Instance 4: centered combination at Q=G (gain equality, all six coefficients 1)
    G = [2, 2, 2]; X = [2, 3, 1]; Y = [3, 1, 2]; D = [1, 2, 3]
    T = [alpha*D[i]+(1-alpha)*G[i] for i in range(3)]
    for h in hs:
        th = (1/3, 1/3, 1/3)
        pr = Prog(); wins = []; acc = 0.0
        for pl, t in zip('ABK', th):
            cj = h*t/(1-h*acc); acc += t
            tot = cj/alpha if pl == 'K' else cj
            wins.append(build_window(pr, pl, tot, nC, None, kappa=kappa))
        for k in range(3):
            pr.u[wins[k][-1]]['nxt'] = wins[(k+1) % 3][0]
        for s in wins[2]: pr.u[s]['ret'] = wins[0][0]   # return advances to next slot (A of next period)
        worst[('centered', h)] = solve(pr, X, Y, D, T, G, kappa, 0.5, 0.0, wins[0][0], "centered combination (item 3), varpi=%g" % h)
    print("\nlargest gains:", {k: float('%.3e' % v) for k, v in worst.items()})


if __name__ == '__main__':
    print('##### coarse windows: varpi in (0.05, 0.01), K-windows of 40 dates, outsider windows of 30 dates,'
          ' relay sprinkle 0.02, one date per centered window')
    run([0.05, 0.01], nQ=40, nO=30, relay_p=0.02, nC=1)
    print()
    print('##### fine windows: varpi in (0.01, 0.002), K-windows of 400 dates, outsider windows of 300 dates,'
          ' relay sprinkle 0.002, ten dates per centered window')
    run([0.01, 0.002], nQ=400, nO=300, relay_p=0.002, nC=10)
