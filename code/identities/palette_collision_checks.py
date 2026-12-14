"""Checks used by the two-venue palette (Lemma ax:physical-palette), the strict three-phase cycle and
the rare-collision estimate (Lemma ax:collisions).

1. Strict cycle in coordinates (harmed, carrier, favored) relative to W: w = k0 p_K and the three phase
   identities of Lemma ax:alg (a), (b) (exact, sympy); the phase probabilities of one instance.
2. Window minimum (case (S) of the two-venue palette, property (P-a) of its proof): inside the window
   of the harmed player the pending value chi X + (1 - chi) W_K has favored coordinate 0 at chi = p_A, so
   it never drops below W on that axis.
3. Centered period with three slots and conditional chances varpi theta_k / (1 - varpi sum_{l<k} theta_l)
   (Lemma ax:alg (g); varpi is the period mass, h in the code): the value at the period start is the mean
   M = sum theta_k R_k (exact).
4. Lemma ax:collisions (b) with three outsiders: for nonquiet probabilities p_i <= zeta <= 1/2,
   P(two or more nonquiet) <= zeta sum p_i and P(exactly one) >= (1 - zeta)^2 sum p_i
   (1000 random cases, fixed seed).
Exit code 1 if a check fails.
"""
import random
import sys
import sympy as sp

random.seed(0)
ok = True


def report(name, cond):
    global ok
    print(name + ":", cond)
    ok = ok and bool(cond)


a0, b0, c0, f0, g0, k0 = sp.symbols('a0 b0 c0 f0 g0 k0', positive=True)
# Lemma ax:alg (a), (b): strict cycle in (H,K,F) coordinates relative to W
w = (a0*g0*k0-b0*c0*f0)/(a0*g0+c0*(f0+a0))
pA = w/(b0+w); uK = a0*pA; pB = uK/(f0+uK); uA = g0*pB; pK = uA/(c0+uA)
report("w = k0 pK", sp.simplify(w-k0*pK) == 0)
X = sp.Matrix([0, a0, -b0]); Y = sp.Matrix([g0, -f0, 0]); D = sp.Matrix([-c0, 0, k0])
WA = sp.Matrix([0, uK, 0]); WK = sp.Matrix([0, 0, w]); WB = sp.Matrix([uA, 0, 0])
for nm, e in [("W_A = pA X + (1-pA) W_K", WA-(pA*X+(1-pA)*WK)),
              ("W_B = pB Y + (1-pB) W_A", WB-(pB*Y+(1-pB)*WA)),
              ("W_K = pK D + (1-pK) W_B", WK-(pK*D+(1-pK)*WB))]:
    report(nm, all(sp.simplify(x) == 0 for x in e))
# numeric instance: gain a0 g0 k0 / (b0 c0 f0) = 2
sub = {a0: 1, b0: 1, c0: 1, f0: 1, g0: 2, k0: 1}
print("instance with gain 2: (w, pA, pB, pK) =", [sp.nsimplify(v.subs(sub)) for v in (w, pA, pB, pK)])
# window minimum: pending chi*X+(1-chi)WK over chi in [0,pA]; favored coordinate at chi=pA is 0
chi = sp.symbols('chi')
pend = chi*X+(1-chi)*WK
report("favored coordinate of the pending value at chi = pA equals 0", sp.simplify(pend[2].subs(chi, pA)) == 0)
# centered slot values
h = sp.Rational(1, 10); th = [sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 6)]
R = [sp.Integer(0), sp.Integer(1), sp.Rational(1, 2)]; M = sum(t*r for t, r in zip(th, R))
# V_k = chi_k R_k + (1-chi_k) V_{k+1}, V_4 = V_1 ; solve
chis = [h*th[k]/(1-h*sum(th[:k])) for k in range(3)]
V1 = sp.symbols('V1'); v = V1
for k in reversed(range(3)):
    v = chis[k]*R[k]+(1-chis[k])*v
sol = sp.solve(sp.Eq(V1, v), V1)[0]
report("centered period: value at the period start equals the mean M", sp.simplify(sol-M) == 0)
# Lemma ax:collisions (b), three outsiders
coll_ok = True
for _ in range(1000):
    z = random.uniform(0, 0.5); p = [random.uniform(0, z) for _ in range(3)]
    two = p[0]*p[1]*(1-p[2])+p[0]*p[2]*(1-p[1])+p[1]*p[2]*(1-p[0])+p[0]*p[1]*p[2]
    one = sum(p[i]*(1-p[(i+1) % 3])*(1-p[(i+2) % 3]) for i in range(3))
    coll_ok = coll_ok and two <= z*sum(p)+1e-15 and one >= (1-z)**2*sum(p)-1e-15
report("collision bounds hold on 1000 random cases", coll_ok)
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
