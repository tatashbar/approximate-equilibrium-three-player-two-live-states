"""Strict three-phase cycle of Lemma ax:wet-exact (i) (Leaf CYCLE), built on an explicit game, with exact
best responses.

Game: two live states.  s is an (HC) edge: h = (0,0,0) holds surely, c = (0,1,0) crosses to t with
probability kappa = 1/2; the monos X = A's (1,0,0) and Y = B's (0,0,1) are terminal; every other row at
s (collisions) is terminal with mark (M,M,M).  t is a crossing vertex: (0,0,0) stays with probability
1/2 and crosses back otherwise; K's mono (0,1,0) at t pays D; other rows at t are terminal with low
marks.  Players (A, K, B) = 0, 1, 2; G = (1,1,1); X - G = (0, 1/2, -1/2), Y - G = (1/2, -1/2, 0),
D - G = (-1/2, 0, 1) (gain 2).  Receiver product: K plays its nonquiet label with probability e = 1/3.
The program cycles through windows of A, K and B with total chances p_A, L and p_B (L the crossing chance
of the K-window in the proof of Lemma ax:wet-exact, p_A, p_B those of Lemma ax:alg); each window is
realized by n_slots independent pulses, the last one exact.  The mesh pbar is the largest pulse.  An unsupported label is
punished by the explicit value 1 for every player, which is the native of that player in this game
(the other two quiet at both states).
Output: the honest values at the window starts and at t (they must equal W_A, W_K, W_B and T exactly),
and for each player the largest best-response gain over all modes, computed exactly.  The gain comes
only from collisions (rows with two nonquiet outsiders, mark (M,M,M) with M = 3, above every phase
value); it should shrink with the mesh, and it is zero when the collision marks are 1/10.
Not modelled: cutoffs and caps; natives are given explicitly.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from itertools import product
from controller_engine import Program, TUP

def window(total, n):
    """n pulse probabilities, first n-1 equal to a rational approx of 1-(1-total)^(1/n), last exact."""
    if total == 0: return []
    import math
    q = Fr(1 - (1 - float(total)) ** (1.0 / n)).limit_denominator(10000)
    qs = [q] * (n - 1)
    rem = (1 - total)
    for x in qs: rem /= (1 - x)
    qs.append(1 - rem)
    assert all(0 < x < 1 for x in qs), qs
    return qs

def build(n_slots=2, e=Fr(1, 3), kappa=Fr(1, 2), pi_t=Fr(1, 2), M=Fr(3), marks=None):
    G = (Fr(1), Fr(1), Fr(1))
    A0, B0, C0, F0, J0, L0 = Fr(1, 2), Fr(1, 2), Fr(1, 2), Fr(1, 2), Fr(1, 2), Fr(1)
    X = (G[0], G[1] + A0, G[2] - B0)
    Y = (G[0] + C0, G[1] - F0, G[2])
    D = (G[0] - J0, G[1], G[2] + L0)
    w = (A0 * C0 * L0 - B0 * F0 * J0) / (A0 * C0 + J0 * (F0 + A0))
    pA = w / (B0 + w); uK = A0 * pA; pB = uK / (F0 + uK); uA = C0 * pB; pK = uA / (J0 + uA)
    c_t = (1 - e) * (1 - pi_t); alpha = e / (e + c_t)
    L = pK / (alpha + (1 - alpha) * pK)
    hi = M
    if marks is None: marks = {}
    s = {}
    for tau in TUP:
        if tau == (0, 0, 0): s[tau] = ('dry', {'s': Fr(1), 't': Fr(0)})
        elif tau == (0, 1, 0): s[tau] = ('dry', {'s': 1 - kappa, 't': kappa})
        elif tau == (1, 0, 0): s[tau] = ('term', X)
        elif tau == (0, 0, 1): s[tau] = ('term', Y)
        else: s[tau] = ('term', marks.get(('s', tau), (hi, hi, hi)))   # c-monos and doubles: worst case M
    t = {}
    for tau in TUP:
        if tau == (0, 0, 0): t[tau] = ('dry', {'t': pi_t, 's': 1 - pi_t})
        elif tau == (0, 1, 0): t[tau] = ('term', D)                      # K's t-mono = D
        elif tau == (1, 0, 0): t[tau] = ('term', marks.get(('t', tau), (Fr(1, 10), Fr(1), Fr(1))))
        elif tau == (0, 0, 1): t[tau] = ('term', marks.get(('t', tau), (Fr(1), Fr(1), Fr(1, 10))))
        else: t[tau] = ('term', marks.get(('t', tau), (Fr(1, 10), Fr(1, 10), Fr(1, 10))))
    game = {'s': s, 't': t}
    qa, qk, qb = window(pA, n_slots), [h / kappa for h in window(L, n_slots)], window(pB, n_slots)
    modes = {}
    def mk_next(kind, n, nslots, after):
        def nxt(tau, wst, kind=kind, n=n):
            if kind == 'K' and wst == 't': return ('T',)
            return (kind, n + 1) if n + 1 < nslots else (after, 0)
        return nxt
    for n, q in enumerate(qa): modes[('A', n)] = ('s', (q, Fr(0), Fr(0)), mk_next('A', n, len(qa), 'K'))
    for n, q in enumerate(qk): modes[('K', n)] = ('s', (Fr(0), q, Fr(0)), mk_next('K', n, len(qk), 'B'))
    for n, q in enumerate(qb): modes[('B', n)] = ('s', (Fr(0), Fr(0), q), mk_next('B', n, len(qb), 'A'))
    modes[('T',)] = ('t', (Fr(0), e, Fr(0)), lambda tau, wst: ('T',) if wst == 't' else ('K', 0))
    # explicit punishment values (the other two quiet for ever), computed by hand:
    # K: A,B quiet at both states -> K's best is its t-mono, own 1.  A: K,B at h/quiet -> a=1.  B: b=1.
    pun = {0: {'s': Fr(1), 't': Fr(1)}, 1: {'s': Fr(1), 't': Fr(1)}, 2: {'s': Fr(1), 't': Fr(1)}}
    info = dict(w=w, pA=pA, pB=pB, pK=pK, L=L, alpha=alpha, X=X, Y=Y, D=D, qa=qa, qk=qk, qb=qb,
                pmax=max(qa + qk + qb))
    return Program(game, modes, pun), info

if __name__ == '__main__':
    for ns in (1, 2, 4):
        prog, info = build(n_slots=ns)
        print('--- slots per window', ns, ' w=%s pA=%s pB=%s pK=%s L=%s alpha=%s mesh=%.4f' % (
            info['w'], info['pA'], info['pB'], info['pK'], info['L'], info['alpha'], float(info['pmax'])))
        H = prog.honest_values()
        for root in (('A', 0), ('K', 0), ('B', 0), ('T',)):
            print('honest', root, [str(H[i][root]) for i in range(3)])
        for i, nm in enumerate('AKB'):
            V, pol, ok = prog.best_response(i)
            gains = {m: V[m] - H[i][m] for m in prog.names}
            worst = max(gains, key=lambda m: gains[m])
            print('player %s: Bellman-exact=%s  max gain %s (= %.5f) at mode %s; gain at roots A0,K0,B0,T: %s' % (
                nm, ok, gains[worst], float(gains[worst]), worst,
                [str(gains[r]) for r in (('A', 0), ('K', 0), ('B', 0), ('T',))]))
    # same program with all collision marks 1/10, below every pending value (no collision premium)
    prog, info = build(n_slots=2, M=Fr(1, 10))
    H = prog.honest_values()
    print('--- collision marks 1/10')
    for i, nm in enumerate('AKB'):
        V, pol, ok = prog.best_response(i)
        print(nm, ok, 'max gain', max(V[m] - H[i][m] for m in prog.names))
