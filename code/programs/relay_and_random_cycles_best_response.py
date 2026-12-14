"""Exact best responses for (a) the relay of Lemma ax:cover / Lemma ax:wet-exact (iii) on one explicit game,
and (b) 40 random instances of the strict three-phase cycle of Lemma ax:wet-exact (i).

(a) Players (A, B, K) = 0, 1, 2.  At s: (0,0,0) holds, (0,0,1) crosses surely; a row with B nonquiet pays
(1, 1/10, 1), any other row with A nonquiet pays (1, 1/100, 3).  At t: (0,0,0) crosses back surely,
(1,1,1) pays (3,1,1), every other row pays (1/2,1/2,1/2).  The relay: K crosses with probability
pi_K at s; (1,1,1) is played at t.  Both pi_K = 1/10 and pi_K = 1 are tested.
(b) Random rational games of the shape of strict_cycle_best_response.py (s an (HC) edge, t a crossing
vertex where K plays its mono D with probability e), gain > 1, two pulses per window, random collision
mark Mc; explicit punishment values.  We check that the honest values equal the phase values W_A, W_K,
W_B and T exactly, and print the largest ratio (best-response gain)/(mesh * Mc) over the 40
instances, and whether every instance with Mc below all floors has zero gain.  Fixed seed.
Not modelled: cutoffs and caps; natives are replaced by explicit upper bounds.
"""
import os
import sys
import random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from controller_engine import Program, TUP
import strict_cycle_best_response as P1

# (a) one explicit game
X = (Fr(1), Fr(1,100), Fr(3)); Y = (Fr(1), Fr(1,10), Fr(1)); Tm = (Fr(3), Fr(1), Fr(1)); half = (Fr(1,2),)*3
s = {}; t = {}
for tau in TUP:
    if tau == (0,0,0): s[tau] = ('dry', {'s': Fr(1), 't': Fr(0)})
    elif tau == (0,0,1): s[tau] = ('dry', {'s': Fr(0), 't': Fr(1)})
    elif tau[1] == 1: s[tau] = ('term', Y)
    else: s[tau] = ('term', X)
    if tau == (0,0,0): t[tau] = ('dry', {'s': Fr(1), 't': Fr(0)})
    elif tau == (1,1,1): t[tau] = ('term', Tm)
    else: t[tau] = ('term', half)
for piK in (Fr(1,10), Fr(1)):
    modes = {('S',): ('s', (Fr(0), Fr(0), piK), lambda tau, w: ('T',) if w == 't' else ('S',)),
             ('T',): ('t', (Fr(1), Fr(1), Fr(1)), lambda tau, w: ('S',) if w == 's' else ('T',))}
    # punishers: never needed except K at s is supported both ways; A,B faults at s are terminal; t deviations terminal
    prog = Program({'s': s, 't': t}, modes, {i: {'s': Fr(0), 't': Fr(0)} for i in range(3)})
    H = prog.honest_values()
    res = []
    for i in range(3):
        V, pol, ok = prog.best_response(i)
        res.append((str(max(V[m]-H[i][m] for m in prog.names)), ok))
    print('relay program, K cross prob %s: honest from s %s, from t %s; largest gains (A,B,K) with Bellman-exact flag %s' % (
        piK, [str(H[i][('S',)]) for i in range(3)], [str(H[i][('T',)]) for i in range(3)], res))

# (b) random strict cycles
random.seed(20261214)
def rq(lo, hi, den=12):
    return Fr(random.randint(int(lo*den), int(hi*den)), den)
count = 0; worst_ratio = Fr(0); zero_ok = True
while count < 40:
    G = tuple(rq(0.75, 2) for _ in range(3))
    A0, B0, C0, F0, J0, L0 = (rq(0.1, 0.7) for _ in range(6))
    if A0*C0*L0 <= B0*F0*J0 or min(G[2]-B0, G[1]-F0, G[0]-J0) <= 0: continue
    e = rq(0.1, 0.8); kappa = rq(0.1, 1); pi_t = rq(0, 0.9)
    # build with these numbers by patching P1.build
    w = (A0*C0*L0 - B0*F0*J0)/(A0*C0 + J0*(F0+A0))
    pA = w/(B0+w); uK = A0*pA; pB = uK/(F0+uK); uA = C0*pB; pK = uA/(J0+uA)
    c_t = (1-e)*(1-pi_t); alpha = e/(e+c_t); L = pK/(alpha+(1-alpha)*pK)
    if L/kappa >= Fr(9,10): continue
    Xm = (G[0], G[1]+A0, G[2]-B0); Ym = (G[0]+C0, G[1]-F0, G[2]); Dm = (G[0]-J0, G[1], G[2]+L0)
    WK = (G[0], G[1], G[2]+w); T = tuple(alpha*Dm[i]+(1-alpha)*WK[i] for i in range(3))
    ZA = (rq(0.05, 0.5), rq(0.5, 2), rq(0.5, 2)); ZB = (rq(0.5, 2), rq(0.5, 2), rq(0.05, 0.5)); dbl = tuple(rq(0.05, 0.5) for _ in range(3))
    if (1-e)*ZA[0] + e*dbl[0] > T[0] or (1-e)*ZB[2] + e*dbl[2] > T[2]: continue
    Mc = rq(0.05, 3)
    sg = {}; tg = {}
    for tau in TUP:
        sg[tau] = ('dry', {'s': Fr(1), 't': Fr(0)}) if tau == (0,0,0) else ('dry', {'s': 1-kappa, 't': kappa}) if tau == (0,1,0) \
            else ('term', Xm) if tau == (1,0,0) else ('term', Ym) if tau == (0,0,1) else ('term', (Mc,)*3)
        tg[tau] = ('dry', {'t': pi_t, 's': 1-pi_t}) if tau == (0,0,0) else ('term', Dm) if tau == (0,1,0) \
            else ('term', ZA) if tau == (1,0,0) else ('term', ZB) if tau == (0,0,1) else ('term', dbl)
    ns = 2
    qa, qk, qb = P1.window(pA, ns), [x/kappa for x in P1.window(L, ns)], P1.window(pB, ns)
    modes = {}
    def mk(kind, n, nsl, after):
        def f(tau, wst, kind=kind, n=n):
            if kind == 'K' and wst == 't': return ('T',)
            return (kind, n+1) if n+1 < nsl else (after, 0)
        return f
    for n, q in enumerate(qa): modes[('A', n)] = ('s', (q, Fr(0), Fr(0)), mk('A', n, ns, 'K'))
    for n, q in enumerate(qk): modes[('K', n)] = ('s', (Fr(0), q, Fr(0)), mk('K', n, ns, 'B'))
    for n, q in enumerate(qb): modes[('B', n)] = ('s', (Fr(0), Fr(0), q), mk('B', n, ns, 'A'))
    modes[('T',)] = ('t', (Fr(0), e, Fr(0)), lambda tau, wst: ('T',) if wst == 't' else ('K', 0))
    pun = {0: {'s': max(G[0], ZA[0]), 't': max(G[0], ZA[0])}, 1: {'s': G[1], 't': G[1]}, 2: {'s': max(G[2], ZB[2]), 't': max(G[2], ZB[2])}}
    prog = Program({'s': sg, 't': tg}, modes, pun)
    Hh = prog.honest_values()
    # honest values must equal the phase quotes
    WA = (G[0], G[1]+uK, G[2]); WB = (G[0]+uA, G[1], G[2])
    assert all(Hh[i][('A',0)] == WA[i] and Hh[i][('K',0)] == WK[i] and Hh[i][('B',0)] == WB[i] and Hh[i][('T',)] == T[i] for i in range(3))
    pmax = max(qa+qk+qb)
    gmax = Fr(0)
    for i in range(3):
        V, pol, ok = prog.best_response(i)
        if not ok:
            Qd = {m: prog.q_values(i, m, None, True) for m in prog.names}
            for m in prog.names:
                qv = {a: Qd[m][a][0] + sum(p*V[mm] for p, mm in Qd[m][a][1]) for a in (0,1)}
                if max(qv.values()) != V[m]: print("FAIL player", i, m, "V", float(V[m]), {a: float(x) for a, x in qv.items()}, "pol", pol[m])
            sys.exit(1)
        gmax = max(gmax, max(V[m]-Hh[i][m] for m in prog.names))
    ratio = gmax/(pmax*Mc)
    worst_ratio = max(worst_ratio, ratio)
    if Mc <= min(min(G), min(T)) and gmax > 0:
        zero_ok = False
    count += 1
print('random strict cycles: 40 instances, honest values = phase quotes exactly in all; max over instances of (best-response gain)/(mesh*Mc) = %.4f' % float(worst_ratio))
print('instances with collision marks below every floor all had zero gain:', zero_ok)
