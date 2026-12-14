"""Exact check (sympy) of the five identities of Lemma ax:calc-travel (travel identities), which
Lemma ax:calc-slopes (opposed slopes) uses.

Ledger (Lemma ax:ledger(c)): S = muX X + muY Y + z T - l e_K + E with muX + muY + z = 1 - eps0
(eps0 is epsilon_0 of the lemma).
Coordinates (A, K, B); X - G = (0, a0, -b0), Y - G = (g0, -f0, 0), D - G = (-c0, 0, k0),
G = (a, D_K, b); the native terms of the quote are inactive on the outsider coordinates,
so Q_A = (1-lam) S_A + lam a and Q_B = (1-lam) S_B + lam (b + omega w); T = alpha D + (1-alpha) Q;
theta = alpha + lam - alpha lam.  The program prints each difference between the computed
expression and the right side of the lemma and exits with code 1 unless all five vanish.
"""
import sys
import sympy as sp

a, b, DK, a0, b0, c0, f0, g0, k0, al, lam, om, w, z, muX, muY, eps, l = sp.symbols(
    'a b D_K a0 b0 c0 f0 g0 k0 alpha lam omega w z muX muY eps ell', real=True)
EA, EK, EB, SA, SK, SB, TKs = sp.symbols('E_A E_K E_B S_A S_K S_B T_K')
X = sp.Matrix([a, DK + a0, b - b0]); Y = sp.Matrix([a + g0, DK - f0, b]); D = sp.Matrix([a - c0, DK, b + k0])
theta = al + lam - al * lam
QA = (1 - lam) * SA + lam * a; QB = (1 - lam) * SB + lam * (b + om * w)
TA = al * D[0] + (1 - al) * QA; TB = al * D[2] + (1 - al) * QB
results = []


def report(name, diff):
    d = sp.simplify(sp.expand(diff))
    print(name, "->", "0 (PASS)" if d == 0 else "%s (FAIL)" % d)
    results.append(d == 0)


# (1) S_A - T_A = alpha c0 + theta (S_A - a)
report("S_A - T_A - [alpha c0 + theta(S_A - a)]", (SA - TA) - (al * c0 + theta * (SA - a)))
# (2) T_B - S_B = alpha k0 + (1-alpha) lam omega w - theta (S_B - b)
report("T_B - S_B - [alpha k0 + (1-alpha) lam omega w - theta(S_B - b)]",
       (TB - SB) - (al * k0 + (1 - al) * lam * om * w - theta * (SB - b)))
# (3) A coordinate of the ledger, solved for muY g0
eqA = sp.Eq(SA, muX * X[0] + muY * Y[0] + z * TA + EA)
solY = sp.solve(eqA.subs({muX: 1 - eps - z - muY}), muY)[0]
report("muY g0 - [z(S_A - T_A) + (1-z)(S_A - a) + eps0 a - E_A]",
       solY * g0 - (z * (SA - TA) + (1 - z) * (SA - a) + eps * a - EA))
# (4) B coordinate of the ledger, solved for muX b0
eqB = sp.Eq(SB, muX * X[2] + muY * Y[2] + z * TB + EB)
solX = sp.solve(eqB.subs({muY: 1 - eps - z - muX}), muX)[0]
report("muX b0 - [z(T_B - S_B) - (1-z)(S_B - b) - eps0 b + E_B]",
       solX * b0 - (z * (TB - SB) - (1 - z) * (SB - b) - eps * b + EB))
# (5) K coordinate: muX a0 - muY f0 = l + (S_K - D_K) - z(T_K - D_K) + eps D_K - E_K
eqK = sp.Eq(SK, muX * X[1] + muY * Y[1] + z * TKs - l + EK)
SKsol = sp.solve(eqK, SK)[0]
expr = (muX * a0 - muY * f0) - (l + (SK - DK) - z * (TKs - DK) + eps * DK - EK)
report("muX a0 - muY f0 - [l + (S_K - D_K) - z(T_K - D_K) + eps0 D_K - E_K]",
       expr.subs(SK, SKsol).subs(muX, 1 - eps - z - muY))
print("ALL PASS" if all(results) else "SOME FAIL")
sys.exit(0 if all(results) else 1)
