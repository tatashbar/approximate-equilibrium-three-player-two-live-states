"""Centered portfolio of Lemma ax:wet-centered (gain-one strict transfer, callback Q = G), built on an
explicit game, with exact best responses.

Game: s is an (HC) edge (h = (0,0,0) holds surely, c = (0,1,0) crosses with probability kappa = 1/2);
t is a crossing vertex ((0,0,0) stays with probability 1/2) where K plays its mono D with probability
e = 1/3.  G = (1,1,1), X = (1, 3/2, 1/2), Y = (3/2, 1/2, 1), D = (1/2, 1, 3/2) in the order (A, K, B):
all residuals 1/2, gain one, centered weights 1/3 each.  Collision marks 1/100; other rows at t pay 1/10.
Period of mass varpi (called h in the code): X-slot (A pulse), Y-slot (B pulse), D-slot (K cross attempt
with crossing chance equal to the slot chance divided by alpha); a return from t advances to the next slot.
Each slot is one date (one pulse).  Two slot orders.
Output: honest values (G at the period start, T at t), and for each player the largest best-response
gain over all modes and the ratio gain/varpi, computed exactly ("exact=True": the Bellman optimality
equation holds exactly).  The lemma bounds the gain by a constant times varpi (up to the factor
log(1/zeta) + 2, where zeta is the rarity of the caps, and the terms of the mesh and the caps).
Not modelled: caps and cutoffs (the program is uncapped); punishment values are explicit (value 1).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fractions import Fraction as Fr
from controller_engine import Program, TUP

def build(h, e=Fr(1,3), kappa=Fr(1,2), pi_t=Fr(1,2), Mc=Fr(1,100), order='XYD'):
    G = (Fr(1),)*3
    X = (Fr(1), Fr(3,2), Fr(1,2)); Y = (Fr(3,2), Fr(1,2), Fr(1)); D = (Fr(1,2), Fr(1), Fr(3,2))  # all residuals 1/2: gain one
    mu = {'X': Fr(1,3), 'Y': Fr(1,3), 'D': Fr(1,3)}
    c_t = (1-e)*(1-pi_t); alpha = e/(e+c_t)
    s = {}; t = {}
    for tau in TUP:
        s[tau] = ('dry', {'s': Fr(1), 't': Fr(0)}) if tau == (0,0,0) else ('dry', {'s': 1-kappa, 't': kappa}) if tau == (0,1,0) \
            else ('term', X) if tau == (1,0,0) else ('term', Y) if tau == (0,0,1) else ('term', (Mc,)*3)
        t[tau] = ('dry', {'t': pi_t, 's': 1-pi_t}) if tau == (0,0,0) else ('term', D) if tau == (0,1,0) \
            else ('term', (Fr(1,10), Fr(1,10), Fr(1,10)))
    game = {'s': s, 't': t}
    used = Fr(0); cond = {}
    for slot in order:
        cond[slot] = h*mu[slot]/(1-h*used); used += mu[slot]
    modes = {}
    nxt_slot = {order[i]: order[(i+1) % 3] for i in range(3)}
    for slot in order:
        nx = nxt_slot[slot]
        if slot == 'X':
            modes[('X',)] = ('s', (cond['X'], Fr(0), Fr(0)), lambda tau, w, nx=nx: (nx,))
        elif slot == 'Y':
            modes[('Y',)] = ('s', (Fr(0), Fr(0), cond['Y']), lambda tau, w, nx=nx: (nx,))
        else:
            q = cond['D']/alpha/kappa
            assert q < 1
            modes[('D',)] = ('s', (Fr(0), q, Fr(0)), lambda tau, w, nx=nx: ('T',) if w == 't' else (nx,))
    after_D = nxt_slot['D']
    modes[('T',)] = ('t', (Fr(0), e, Fr(0)), lambda tau, w, a=after_D: ('T',) if w == 't' else (a,))
    pun = {i: {'s': Fr(1), 't': Fr(1)} for i in range(3)}
    return Program(game, modes, pun), alpha

for order in ('XYD', 'DXY'):
    for h in (Fr(1,10), Fr(1,20), Fr(1,40), Fr(1,80)):
        prog, alpha = build(h, order=order)
        H = prog.honest_values()
        out = 'order %s varpi=%s: honest X-start %s T %s |' % (order, h, [str(H[i][(order[0],)]) for i in range(3)], [float(H[i][('T',)]) for i in range(3)])
        for i, nm in enumerate('AKB'):
            V, pol, ok = prog.best_response(i)
            g = max(V[m]-H[i][m] for m in prog.names)
            out += ' %s gain %.6f (gain/varpi %.4f, exact=%s)' % (nm, float(g), float(g/h), ok)
        print(out)
