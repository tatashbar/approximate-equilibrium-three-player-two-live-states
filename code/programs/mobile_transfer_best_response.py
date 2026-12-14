"""Mobile transfer program of Lemma ax:mobile-transfer (Leaf DRYING), without the score test, on one explicit
game, with honest values in exact arithmetic and best responses by value iteration.  The windows and the
reset here have a fixed small number of dates (6, or 30 and 40 in the variants small and tape_small), so
their per-date probabilities do not tend to zero: these runs are outside the mesh condition of the lemma.
Runs that meet the mesh condition are in mobile_transfer_mesh_condition.py.

Coordinates (A, K, B).  Source u: (HC) edge with carrier K (h holds, c crosses with probability
kappa = 1/2), outsiders A, B with monos X, Y; G = (2, 2, 2), X - G = (0, 1, -1/2), Y - G = (1, -1/2, 0).
Rows at u in which K plays its cross label together with a nonquiet outsider pay the "c-context" marks
Xc, Yc.  Receiver v: (CC) edge with carrier A (both labels dry, crossing probabilities c(0), c(1));
K's mono at v pays R(l) for A's label l; B's mono at v pays b + v0 to B.  The program: at a trial at v,
K pulses with probability p and A draws its label from y = (1/2, 1/2); a cross starts the reset of K
(total cross chance 1 - varrho), then the B-window, then the A-window, then the launch, as in the lemma.
Each window has equal unconditional chances per date, so its last dates have the largest conditional
probabilities.  Honest values are computed exactly (sympy); best responses of each focal player by value
iteration (floating point).  An unsupported label executes the row and then holds the deviator to the
explicit constant 2 (an upper bound for the native in this game).  The carrier A may use either of its
labels at v (both are approved, as in the lemma); the last line repeats the computation with the label
outside the support of y treated as unsupported.
Variants (base, harmless and tape are run by default; small and tape_small take several minutes
each and are run only when named on the command line, for example
'python3 -I -B code/programs/mobile_transfer_best_response.py small tape_small'):
  base:       c-context marks Xc = (3,1,1), Yc = (1,1,3) differ from X, Y; p = 1/10; coarse windows.
  harmless:   Xc = X, Yc = Y.
  small:      as base with p = 1/100 and finer windows (30, 30, 40 dates; launch 1/50).
  tape:       Xc = X, Yc = Y, and c(1) = 1/8, so that A's choice of label changes its payoff: this
              is the deviation that the score test of the lemma is there to stop (the test itself is
              not modelled here).
  tape_small: tape with p = 1/100 and finer windows.
Output per variant: w_R, the honest value at the receiver root (expected W-hat = G + w_R e_B), the phase
values, the largest gain of each focal player over all modes, the largest per-date probability of a
pulse or cross attempt (pmax), and the carrier's score Gamma(l) of the two labels.
In the code h_K and r stand for upsilon_K and varrho of the lemma.
Not modelled: the score test, the trial cap, the elapsed cap and naming; natives are replaced by the
constant 2.
"""
from fractions import Fraction as Fr
import itertools
import sympy as sp


def run(VARIANT):
    print('=== variant', VARIANT)
    F = Fr
    a = k = b = F(2)
    a0, b0, g0, f0 = F(1), F(1, 2), F(1), F(1, 2)
    G = (a, k, b)
    def add(u, v): return tuple(x + y for x, y in zip(u, v))
    def sc(t, u): return tuple(t * x for x in u)
    X = add(G, (0, a0, -b0)); Y = add(G, (g0, -f0, 0))
    Xc = (F(3), F(1), F(1)); Yc = (F(1), F(1), F(3)); Zu = (F(1), F(1), F(1))   # rare-context marks
    kappa = F(1, 2)
    if VARIANT in ('harmless', 'tape', 'tape_small'):
        Xc, Yc = X, Y
    cv = {0: F(1, 2), 1: F(1, 4)}; yv = {0: F(1, 2), 1: F(1, 2)}
    if VARIANT in ('tape', 'tape_small'):
        cv = {0: F(1, 2), 1: F(1, 8)}
    Rl = {0: (F(1), F(2), F(3)), 1: (F(3, 2), F(2), F(5, 2))}       # K-mono at v by carrier label
    v0 = F(1, 10)
    RBl = {0: (F(5, 2), F(1), b + v0), 1: (F(3, 2), F(3), b + v0)}  # B-mono at v (own b+v0)
    Zv = (F(1), F(1), F(1))
    Rbar = tuple(yv[0] * Rl[0][i] + yv[1] * Rl[1][i] for i in range(3))
    cbar = yv[0] * cv[0] + yv[1] * cv[1]
    cR = a - Rbar[0]; kR = Rbar[2] - b
    wR = (a0 * g0 * kR - b0 * cR * f0) / (a0 * g0 + cR * (f0 + a0))
    pA = wR / (b0 + wR); uK = a0 * pA; pB = uK / (f0 + uK); uA = g0 * pB; hK = uA / (cR + uA)
    p = F(1, 10) if VARIANT not in ('small', 'tape_small') else F(1, 100)
    r = p * (1 - hK) / ((1 - p) * cbar * hK)
    print("w_R =", wR, float(wR), " p_A,p_B,upsilon_K =", float(pA), float(pB), float(hK), " varrho =", float(r))
    assert 0 <= r < 1
    nA = nB = 6; nR = 6; sL = F(1, 5)
    if VARIANT in ('small', 'tape_small'):
        nA = nB = 30; nR = 40; sL = F(1, 50)
    def split(total, n):   # per-slot conditional hit probabilities giving total exactly
        return [(total / n) / (1 - i * total / n) for i in range(n)]
    qA = split(pA, nA); qB = split(pB, nB); hR = split(1 - r, nR); sR = [h / kappa for h in hR]
    print("largest per-date pulse or cross attempt probability pmax = %.4f (launch %.4f)" % (float(max(qA + qB + sR + [p])), float(sL)))
    assert all(0 <= s <= 1 for s in sR)
    natives = {('A', 'u'): a, ('A', 'v'): a, ('B', 'u'): b, ('B', 'v'): b, ('K', 'u'): k, ('K', 'v'): k}
    PL = {'A': 0, 'K': 1, 'B': 2}
    modes = [('A', i) for i in range(nA)] + [('L', 0), ('V', 0)] + [('R', i) for i in range(nR)] + [('B', i) for i in range(nB)]
    def state_of(m): return 'v' if m[0] == 'V' else 'u'
    def nxt(m):
        t, i = m
        if t == 'A': return ('A', i + 1) if i + 1 < nA else ('L', 0)
        if t == 'B': return ('B', i + 1) if i + 1 < nB else ('A', 0)
        if t == 'R': return ('R', i + 1) if i + 1 < nR else ('B', 0)
        return m
    def honest_law(m):
        """independent label laws {player: {label: prob}} at mode m."""
        t, i = m
        if t == 'A': return {'A': {1: qA[i], 0: 1 - qA[i]}, 'K': {0: F(1)}, 'B': {0: F(1)}}
        if t == 'B': return {'B': {1: qB[i], 0: 1 - qB[i]}, 'K': {0: F(1)}, 'A': {0: F(1)}}
        if t == 'L': return {'K': {1: sL, 0: 1 - sL}, 'A': {0: F(1)}, 'B': {0: F(1)}}
        if t == 'R': return {'K': {1: sR[i], 0: 1 - sR[i]}, 'A': {0: F(1)}, 'B': {0: F(1)}}
        if t == 'V': return {'K': {1: p, 0: 1 - p}, 'A': dict(yv), 'B': {0: F(1)}}
    def row_outcomes(m, lab):
        """physical outcome of a joint label tuple at mode m: list of (prob, ('T', mark) | ('live', 'u'/'v'))."""
        st = state_of(m)
        if st == 'u':
            aA, aK, aB = lab['A'], lab['K'], lab['B']
            if aA and aB: return [(F(1), ('T', Zu))]
            if aA: return [(F(1), ('T', X if aK == 0 else Xc))]
            if aB: return [(F(1), ('T', Y if aK == 0 else Yc))]
            if aK == 0: return [(F(1), ('live', 'u'))]
            return [(kappa, ('live', 'v')), (1 - kappa, ('live', 'u'))]
        aA, aK, aB = lab['A'], lab['K'], lab['B']
        if aK and aB: return [(F(1), ('T', Zv))]
        if aK: return [(F(1), ('T', Rl[aA]))]
        if aB: return [(F(1), ('T', RBl[aA]))]
        return [(cv[aA], ('live', 'u')), (1 - cv[aA], ('live', 'v'))]
    def honest_next(m, lab, dest):
        """controller successor after a healthy live outcome."""
        t, i = m
        if t == 'V': return ('R', 0) if dest == 'u' else ('V', 0)
        if t == 'L': return ('V', 0) if dest == 'v' else ('L', 0)
        if t == 'R': return ('V', 0) if dest == 'v' else nxt(m)
        return nxt(m)   # A or B windows: dry rows stay at u
    idx = {m: j for j, m in enumerate(modes)}

    def honest_values():
        n = len(modes)
        Ms = [sp.zeros(n, n) for _ in range(3)]; bs = [sp.zeros(n, 1) for _ in range(3)]
        for m in modes:
            law = honest_law(m); j = idx[m]
            for la in itertools.product(*[list(law[q].items()) for q in ('A', 'K', 'B')]):
                pr = la[0][1] * la[1][1] * la[2][1]
                if pr == 0: continue
                lab = {'A': la[0][0], 'K': la[1][0], 'B': la[2][0]}
                for po, out in row_outcomes(m, lab):
                    if out[0] == 'T':
                        for c in range(3): bs[c][j] += sp.Rational(pr * po * out[1][c])
                    else:
                        jj = idx[honest_next(m, lab, out[1])]
                        for c in range(3): Ms[c][j, jj] += sp.Rational(pr * po)
        return [(sp.eye(n) - Ms[c]).LUsolve(bs[c]) for c in range(3)]
    Vh = honest_values()
    root = idx[('V', 0)]
    What = tuple(Vh[c][root] for c in range(3))
    print("honest value at receiver root:", What, " expected G + w_R e_B =", (a, k, b + wR))
    for m in modes:
        vals = tuple(Vh[c][idx[m]] for c in range(3))
        assert all(vals[c] >= G[c] for c in range(3)), (m, vals)
    print("all honest pending quotes >= G: OK")
    print("W_A at A-window start:", tuple(Vh[c][idx[('A', 0)]] for c in range(3)), " expected", (a, k + uK, b))
    print("W_B at B-window start:", tuple(Vh[c][idx[('B', 0)]] for c in range(3)), " expected", (a + uA, k, b))

    def best_response(focal, approve_both_carrier=True, iters=20000):
        """value iteration for focal's payoff; others honest. Unsupported focal label: execute row,
        then held at native of the actual live state (absorbing)."""
        fi = PL[focal]
        V = {m: 0.0 for m in modes}
        for it in range(iters):
            newV = {}
            for m in modes:
                law = honest_law(m)
                best = -1.0
                for my in (0, 1):
                    supported = law[focal].get(my, 0) > 0 or (approve_both_carrier and focal == 'A' and m[0] == 'V')
                    others = [q for q in ('A', 'K', 'B') if q != focal]
                    val = 0.0
                    for la in itertools.product(*[list(law[q].items()) for q in others]):
                        pr = float(la[0][1] * la[1][1])
                        if pr == 0: continue
                        lab = {others[0]: la[0][0], others[1]: la[1][0], focal: my}
                        for po, out in row_outcomes(m, lab):
                            if out[0] == 'T': val += pr * float(po) * float(out[1][fi])
                            elif supported: val += pr * float(po) * V[honest_next(m, lab, out[1])]
                            else: val += pr * float(po) * float(natives[(focal, out[1])])
                    best = max(best, val)
                newV[m] = best
            diff = max(abs(newV[m] - V[m]) for m in modes); V = newV
            if diff < 1e-15: break
        return V
    for focal in ('K', 'A', 'B'):
        V = best_response(focal)
        gain = max(V[m] - float(Vh[PL[focal]][idx[m]]) for m in modes)
        print(f"focal {focal}: best response at root {V[('V',0)]:.12f} vs honest {float(What[PL[focal]]):.12f};"
              f" max gain over all modes {gain:.3e}")
    # carrier A with the second carrier label treated as unsupported
    V = best_response('A', approve_both_carrier=False)
    print("focal A, carrier label outside y unsupported -> native: max gain",
          max(V[m] - float(Vh[0][idx[m]]) for m in modes))
    # per-trial carrier score Gamma(l)
    Vrs = tuple(Vh[c][idx[('R', 0)]] for c in range(3))
    for l in (0, 1):
        fl = p * (Rl[l][0] - What[0]) + (1 - p) * cv[l] * (Vrs[0] - What[0])
        print("carrier score Gamma(%d) = %s = %.5f" % (l, fl, float(fl)))


if __name__ == '__main__':
    import sys
    variants = sys.argv[1:] or ['base', 'harmless', 'tape']
    for v in variants:
        assert v in ('base', 'harmless', 'small', 'tape', 'tape_small'), v
        run(v)
        print()
