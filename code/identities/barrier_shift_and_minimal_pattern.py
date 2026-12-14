"""Exact checks (sympy) of displayed algebra in the sections "Original scalar upper bounds
and a smooth mass barrier" and "The common minimum and full dry components".

1. Lemma "Smooth barrier", proof: a common upward shift z of parent and child prices
   raises the slack of a literal guard b - (g + (1 - e) y) by exactly e*z; and
   subtracting mu*zbar from the convolution turns
   Htilde_u(b) <= mu (d + e zbar) + (1 - e) Htilde_v into H_u(b) <= mu d + (1 - e) H_v.
2. The inequality for the local first-cross game,
   Hmin <= p_C Hmin + 3 mu xi p_T + Hbar p_inf + mu reg with p_C = 1 - p_T - p_inf,
   rearranges to p_T (h - 3 mu xi) <= p_inf (Hbar - h) + mu reg, so p_T -> 0 when
   3 mu xi < Hmin, p_inf -> 0 and reg -> 0.
3. Minimal wet pattern of k = 2 and k = 3 players added with probability p at a dry
   pure profile (one wet row of hazard 1/3 with fixed conditional rewards):
   the displacements Delta_i(a_i) = (b'_i e_i(a_i) - g_i(a_i)) / (1 - e_i(a_i)) make every
   supported score equal to b'_i; the mean displacement equals e (b'_i - R'_i); the true
   hazard e is of exact order p^k and the second moment of the displacement is
   O(p^(2k-1)).  (b' is written B below.)
Exit code 1 if a check fails.
"""
import itertools
import sys
import sympy as sp

# ---- 1. common upward shift of a chart (Lemma "Smooth barrier") -------------------------
b, y, z, g, el, sl, mu, e, d, Hb, Hy, zb = sp.symbols('b y z g e_lit slack mu e d Hb Hy zbar')
# literal guard before: b - (g + (1-el)*y) = sl ; after shifting parent and child by z:
after = (b + z) - (g + (1 - el) * (y + z))
assert sp.simplify(after - (sl + z * el).subs(sl, b - (g + (1 - el) * y))) == 0
# barrier: Htilde_u(b) <= mu*(d + e*zb) + (1-e)*Htilde_v ; H = Htilde - mu*zb
lhs_minus_rhs = (Hb - mu * zb) - (mu * d + (1 - e) * (Hy - mu * zb))
orig = Hb - (mu * (d + e * zb) + (1 - e) * Hy)
assert sp.simplify(lhs_minus_rhs - orig) == 0
print("Smooth barrier: shift and cancellation identities: OK")

# ---- 2. local first-cross inequality: p_T -> 0 -------------------------------------------
h, a, n, L, xi, r = sp.symbols('h a n L xi r', nonnegative=True)
c = 1 - a - n
expr = sp.expand(c * h + 3 * mu * xi * a + L * n + mu * r - h)   # must be >= 0
# expr = a*(3 mu xi - h) + n*(L - h) + mu r  => a <= (n(L-h)+mu r)/(h-3 mu xi)
assert sp.simplify(expr - (a * (3 * mu * xi - h) + n * (L - h) + mu * r)) == 0
print("Local first-cross inequality rearrangement: OK")

# ---- 3. minimal wet pattern displacements --------------------------------------------------
p, B0, B1, B2 = sp.symbols('p B0 B1 B2', positive=True)
Bv = (B0, B1, B2)


def pattern_case(k):
    # dry pure profile (0,0,0); players 0..k-1 add label 1 with probability p.
    # a row is wet iff all k pattern players play 1; hazard and rewards fixed rationals.
    E = sp.Rational(1, 3)                       # hazard of the wet row
    Rw = (sp.Rational(1, 5), sp.Rational(2, 7), sp.Rational(3, 11))  # conditional rewards
    T = list(itertools.product((0, 1), repeat=3))
    probs = {}
    for t in T:
        if any(t[i] == 1 for i in range(k, 3)):
            continue
        w = 1
        for i in range(k):
            w *= p if t[i] else (1 - p)
        probs[t] = w
    wet = lambda t: all(t[i] == 1 for i in range(k))
    etot = sum(w * E for t, w in probs.items() if wet(t))
    mean = [0, 0, 0]
    second = 0
    for i in range(3):
        for ai in ((0, 1) if i < k else (0,)):
            # conditional hazard and numerator for own literal ai
            wi = sum(w for t, w in probs.items() if t[i] == ai)
            ei = sum(w * E for t, w in probs.items() if t[i] == ai and wet(t)) / wi
            gi = sum(w * E * Rw[i] for t, w in probs.items() if t[i] == ai and wet(t)) / wi
            Delta = (Bv[i] * ei - gi) / (1 - ei)
            # score check: g + (1-e)(B + Delta) == B
            assert sp.simplify(gi + (1 - ei) * (Bv[i] + Delta) - Bv[i]) == 0
            mean[i] += wi * (1 - ei) * Delta
            second += wi * (1 - ei) * Delta ** 2
    gtot = [sum(w * E * Rw[i] for t, w in probs.items() if wet(t)) for i in range(3)]
    for i in range(3):
        assert sp.simplify(mean[i] - (Bv[i] * etot - gtot[i])) == 0   # = e(B - R')
    lead_e = sp.limit(etot / p ** k, p, 0)
    lead_2 = sp.limit(sp.simplify(second / p ** (2 * k - 1)), p, 0)
    assert lead_e != 0 and lead_2 != sp.oo
    return lead_e, sp.simplify(lead_2)


for k in (2, 3):
    le, l2 = pattern_case(k)
    print("minimal pattern k=%d: supported scores = B, mean displacement = e(B - R'); "
          "e ~ %s p^%d; second moment / p^%d -> %s (finite): OK" % (k, le, k, 2 * k - 1, l2))
sys.exit(0)
