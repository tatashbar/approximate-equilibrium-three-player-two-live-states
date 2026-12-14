"""Exact checks (sympy) of the algebraic identities used in the appendix paragraph "Leaf PARTIAL"
(coordinates in the order (A, K, B), relative to G):
the segment identity (P.5) and L < 1 for lambda < 1; the weak-interval recipes 2(a) and 2(b)
(prefix probability; three phase identities with g0 = 0; the K-window with cross chance
psi_K = p_K/[alpha + (1-alpha) p_K] pays W_K); the elimination of the weights in (P.4)
(Lemma ax:alg(d)); the centered combination at the endpoint w' = 0 of 2(b); the conditional
window chances varpi theta_j/(1 - varpi sum_{l<j} theta_l) of item 1 (Lemma ax:alg(g); varpi is the period
mass, called h in the code); and the order d^(10/3) of the carrier loss at an inner zero-true stock with
delta = d^3 and s0 = d^(2/3) (printed).
Exit code 1 if a check fails.
"""
import sys
import sympy as sp

a0, b0, c0, f0, g0, k0, w, al, lam, z, wp = sp.symbols('a0 b0 c0 f0 g0 k0 w alpha lambda z wp', positive=True)
ok = True
def chk(name, expr):
    global ok
    e = sp.simplify(expr)
    print(name, "OK" if e == 0 else "FAIL: %s" % e)
    ok = ok and e == 0

# (P.5): Q=(1-lam)S+lam D, T=al D+(1-al)Q  ==>  Q=(1-L)S+L T, L=lam/(al+(1-al)lam)
S, D = sp.symbols('S D')
Q = (1-lam)*S+lam*D
T = al*D+(1-al)*Q
L = lam/(al+(1-al)*lam)
chk("P.5 segment identity", Q-((1-L)*S+L*T))
chk("L<1 iff lam<1 (L-1 has sign of lam-1)", sp.factor(L-1) - (lam-1)*al/(al+(1-al)*lam))

# weak interval 2(a): X-G=(0,0,-b0), D-G=(0,0,k0), Q-G=(0,0,wp); p as displayed; Q=pX+(1-p)T, T=al D+(1-al)Q (B-coord)
p = al*(k0-wp)/(b0+al*k0+(1-al)*wp)
TB = al*k0+(1-al)*wp
chk("weak interval 2(a): Q_B = p X_B + (1-p) T_B", wp-(p*(-b0)+(1-p)*TB))

# weak interval 2(b): g0=0
pA = wp/(b0+wp); uK = a0*pA; pB = uK/(f0+uK); pK = wp/k0
X = sp.Matrix([0, a0, -b0]); Y = sp.Matrix([0, -f0, 0]); Dv = sp.Matrix([0, 0, k0])
WA = sp.Matrix([0, uK, 0]); WK = sp.Matrix([0, 0, wp]); WB = sp.zeros(3, 1)
chk("weak interval 2(b): W_A", (WA-(pA*X+(1-pA)*WK)).norm()**2)
chk("weak interval 2(b): W_B", (WB-(pB*Y+(1-pB)*WA)).norm()**2)
chk("weak interval 2(b): W_K", (WK-(pK*Dv+(1-pK)*WB)).norm()**2)
pi = pK/(al+(1-al)*pK)
Tv = al*Dv+(1-al)*WK
chk("weak interval 2(b): K-window with cross chance psi_K pays W_K", (WK-(pi*Tv+(1-pi)*WB)).norm()**2)

# (P.4) elimination in the strict-transfer two-mono case
muA, muB = sp.symbols('muA muB')
X = sp.Matrix([0, a0, -b0]); Y = sp.Matrix([g0, -f0, 0]); Dv = sp.Matrix([-c0, 0, k0])
col = al*Dv+(1-al)*lam*sp.Matrix([0, 0, w])
eqs = muA*X+muB*Y+z*col
s = sp.solve([eqs[0], eqs[2]], [muA, muB], dict=True)[0]
res = sp.simplify(eqs[1].subs(s))
target = a0*g0*(al*k0+(1-al)*lam*w)-al*b0*c0*f0
chk("P.4 K-residual equals z[a0g0(al k0+(1-al)lam w) - al b0c0f0]/(b0 g0)", sp.simplify(res*b0*g0/z - target))

# centered weights at the weak endpoint w'=0 (g0=0): mu_D k0 = mu_X b0, mu_Y f0 = mu_X a0
muX, muY, muD = sp.symbols('muX muY muD')
Xg = sp.Matrix([0, a0, -b0]); Yg = sp.Matrix([0, -f0, 0]); Dg = sp.Matrix([0, 0, k0])
sub = {muD: muX*b0/k0, muY: muX*a0/f0}
chk("centered endpoint combination is zero", ((muX*Xg+muY*Yg+muD*Dg).subs(sub)).norm()**2)

# conditional chances varpi th_j/(1-varpi sum_{l<j} th_l) give unconditional varpi th_j (varpi = h)
h = sp.symbols('h', positive=True)
th = sp.symbols('t1 t2 t3', positive=True)
surv = 1; uncond = []
for j in range(3):
    cj = h*th[j]/(1-h*sum(th[:j]))
    uncond.append(sp.simplify(surv*cj)); surv = sp.simplify(surv*(1-cj))
chk("item 1 window chances: unconditional hits varpi*theta_j", sum((uncond[j]-h*th[j])**2 for j in range(3)))

# ledger loss bound at e_u=0: l <= d*delta/(beta*s0/2) with delta=d^3, s0=d^(2/3)
d = sp.symbols('d', positive=True)
print("carrier loss order: d*delta/s0 with delta=d^3, s0=d^(2/3) is", sp.simplify(d*d**3/d**sp.Rational(2, 3)))
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
