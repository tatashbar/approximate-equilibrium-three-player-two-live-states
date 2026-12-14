"""Exact checks (sympy) of identities used in the appendix paragraphs "Leaf DRYING", "Leaf CONST" and
Lemma ax:dry-constant-controller (constant callback with a drying receiver), with coordinates (A, K, B):
Lemma ax:alg (a), (b), (c), (e), (f); the reset identity (DR.8) of Lemma ax:mobile-transfer and the
centering of its score Gamma (Lemma ax:calc-tick (ii)); (CONST.3) and the solution of the
K-coordinate equation behind (CONST.2); the identity (DC.3) (Lemma ax:calc-renorm (ii)); the A- and
B-ledgers (DR.4) of Leaf DRYING without their O(s0) terms (lambda stands for lambda_u omega(e_v)); the
weak-cover prefix (Lemma ax:calc-phases (d)); and the bound e_v/alpha <= (d + beta L_v)/beta for
alpha = (d + beta e_v)/(d + beta L_v) in the proof of Lemma ax:calc-recv-tie (receiver carrier at a
held receiver), in the form 1 - (e_v/alpha) beta/(d + beta L_v) = d/(d + beta e_v).
In the code h_K and r stand for upsilon_K and varrho of Lemma ax:mobile-transfer.
Exit code 1 if a check fails.
"""
import sys
import sympy as sp

ok = []
def chk(name, expr):
    e = sp.simplify(expr)
    ok.append((name, e == 0))
    print(("OK   " if e == 0 else "FAIL ") + name + ("" if e == 0 else "  residual=" + str(e)))

a0, b0, c0, f0, g0, k0, w, al, lam = sp.symbols('a0 b0 c0 f0 g0 k0 w alpha lambda', positive=True)
a, b, k = sp.symbols('a b k', positive=True)

# credit formula (alg (a))
W = (a0*g0*k0 - b0*c0*f0)/(a0*g0 + c0*(f0 + a0))
pA = W/(b0 + W); uK = a0*pA; pB = uK/(f0 + uK); uA = g0*pB; pK = uA/(c0 + uA)
chk("alg(a): w = k0 pK at the formula", W - k0*pK)
chk("alg(a): k0 - w closed form", (k0 - W) - c0*(a0*k0 + b0*f0 + f0*k0)/(a0*g0 + c0*(f0 + a0)))

# alg(b) phase identities, coordinates (A,K,B), H = A harmed, F = B favored
G = sp.Matrix([a, k, b])
X = G + sp.Matrix([0, a0, -b0]); Y = G + sp.Matrix([g0, -f0, 0]); D = G + sp.Matrix([-c0, 0, k0])
WA = G + sp.Matrix([0, uK, 0]); WK = G + sp.Matrix([0, 0, W]); WB = G + sp.Matrix([uA, 0, 0])
for i, nm in enumerate("AKB"):
    chk("alg(b) W_A coord " + nm, WA[i] - (pA*X[i] + (1 - pA)*WK[i]))
    chk("alg(b) W_B coord " + nm, WB[i] - (pB*Y[i] + (1 - pB)*WA[i]))
    chk("alg(b) W_K coord " + nm, WK[i] - (pK*D[i] + (1 - pK)*WB[i]))

# alg(f): F_w(P) and the identity a0 g0 F_w(R) = (w_R^raw - w)(a0 g0 + cR (f0+a0))
PA, PB, wv, cR, kR = sp.symbols('P_A P_B w_v c_R k_R')
def Fw(PA_, PB_, w_):
    return PB_ - b - (b0*f0/(a0*g0) + w_*(f0 + a0)/(a0*g0))*(a - PA_) - w_
chk("alg(f): F_w(D) = 0 at formula w", Fw(a - c0, b + k0, W))
wR = (a0*g0*kR - b0*cR*f0)/(a0*g0 + cR*(f0 + a0))
chk("alg(f): a0 g0 F_w(R) = (wR - w)(a0 g0 + cR(f0+a0))",
    a0*g0*Fw(a - cR, b + kR, wv) - (wR - wv)*(a0*g0 + cR*(f0 + a0)))

# alg(c): K window restart
L = pK/(al + (1 - al)*pK)
chk("alg(c): total D-hit probability with restart = p_K", L*al/(1 - L*(1 - al)) - pK)

# reset identity (DR.8) of Lemma ax:mobile-transfer
p, cb, hK = sp.symbols('p cbar h_K', positive=True)
R_, WB_ = sp.symbols('R W_B')
r = p*(1 - hK)/((1 - p)*cb*hK)
What = hK*R_ + (1 - hK)*WB_
Vreset = (1 - r)*What + r*WB_
chk("mobile transfer: reset identity (DR.8)", What - (p*R_ + (1 - p)*((1 - cb)*What + cb*Vreset)))
# carrier score has mean zero under y (two labels)
y1 = sp.symbols('y1', positive=True)
c1, c2, R1, R2 = sp.symbols('c1 c2 R1 R2')
cbar = y1*c1 + (1 - y1)*c2; Rbar = y1*R1 + (1 - y1)*R2
r2 = p*(1 - hK)/((1 - p)*cbar*hK)
What2 = hK*Rbar + (1 - hK)*WB_
V2 = (1 - r2)*What2 + r2*WB_
f = lambda Rl, cl: p*(Rl - What2) + (1 - p)*cl*(V2 - What2)
chk("score Gamma of the mobile transfer: mean zero under y (calc-tick (ii))", y1*f(R1, c1) + (1 - y1)*f(R2, c2))
chk("score Gamma of the mobile transfer: one-trial change of the carrier = Gamma(l)",
    (p*R1 + (1 - p)*((1 - c1)*What2 + c1*V2) - What2) - f(R1, c1))

# CONST.3
DA, SA, GA = sp.symbols('D_A S_A G_A')
TA = al*DA + (1 - al)*((1 - lam)*SA + lam*GA)
chk("(CONST.3)", (TA - SA) - (al*(DA - GA) - (al + (1 - al)*lam)*(SA - GA)))
# CONST.2 (no clip)
DK, SK = sp.symbols('D_K S_K')
TK = sp.symbols('T_K')
expr = sp.solve(sp.Eq(TK, al*DK + (1 - al)*((1 - lam)*TK + lam*DK)), DK)
print("(CONST.2): solving T_K = al D_K + (1-al)((1-lam)T_K + lam D_K) for D_K gives", expr)

# DC.3: substitute receiver equation into the source ledger (mu + z = 1 exactly here)
mu, z = sp.symbols('mu z', positive=True)
Rs, Ds, Qs, Ls = sp.symbols('R D Q L')
S_ = mu*Rs + z*(al*Ds + (1 - al)*Qs) - Ls
lhs = mu*(Rs - S_) + z*al*(Ds - S_)
rhs = Ls + z*(1 - al)*(S_ - Qs)
chk("(DC.3) with mu+z=1", (lhs - rhs).subs(mu, 1 - z))

# drying strict transfer: A and B ledgers
SA, SB, TA_, TB_, muA, muB = sp.symbols('S_A S_B T_A T_B mu_A mu_B')
YA, XB = sp.symbols('Y_A X_B')
# with S_A = a, S_B = b exactly and mu_A + mu_B + z = 1
ledA = a - (muA*a + muB*YA + z*TA_)
ledB = b - (muA*XB + muB*b + z*TB_)
subsA = {TA_: a - al*c0}
subsB = {TB_: b + al*k0 + (1 - al)*lam*w}
chk("Leaf DRYING, A-ledger (DR.4): mu_B(Y_A-a) = z al c0",
    (ledA.subs(subsA).subs(muA, 1 - muB - z)) + (muB*(YA - a) - z*al*c0))
chk("Leaf DRYING, B-ledger (DR.4): mu_A(b-X_B) = z[al k0 + (1-al) lam w]",
    (ledB.subs(subsB).subs(muB, 1 - muA - z)) - (muA*(b - XB) - z*(al*k0 + (1 - al)*lam*w)))

# alg(e)
Sv, Tv = sp.symbols('S T')
Q_ = sp.symbols('Q_')
sol = sp.solve([sp.Eq(Q_, (1 - lam)*Sv + lam*Ds), sp.Eq(Tv, al*Ds + (1 - al)*Q_)], [Q_, Ds], dict=True)[0]
chk("alg(e)", sol[Q_] - (Sv + lam/(al + (1 - al)*lam)*(Tv - Sv)))

# weak-cover prefix probability (calc-phases (d))
P_ = al*(k0 - w)/(b0 + al*k0 + (1 - al)*w)
TB = b + al*k0 + (1 - al)*w
chk("weak-cover prefix: b + w = P (b - b0) + (1-P) T_B", (b + w) - (P_*(b - b0) + (1 - P_)*TB))

# alpha bound (proof of Lemma ax:calc-recv-tie): e_v/alpha <= (d + beta L_v)/beta
d, e, Lv, be = sp.symbols('d e_v L_v beta', positive=True)
alpha = (d + be*e)/(d + be*Lv)
ratio = sp.simplify(e/alpha*be/(d + be*Lv))
print("e_v/alpha * beta/(d + beta L_v) =", ratio)
chk("e_v/alpha <= (d + beta L_v)/beta: 1 - ratio = d/(d + beta e_v) > 0", (1 - ratio) - d/(d + be*e))

print("all OK" if all(x for _, x in ok) else "SOME FAILED")
sys.exit(0 if all(x for _, x in ok) else 1)
