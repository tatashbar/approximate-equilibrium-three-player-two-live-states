"""Exact symbolic checks (sympy) of the identities of Lemma ax:alg (algebraic identities) and of the
lemmas of the section "Calculations at a declaring source" of the appendix: ax:calc-phases (phase
identities), ax:calc-Fw (transfer functional), ax:calc-tick (context score), ax:calc-renorm
(renormalization), ax:calc-onemark (carrier receipt of the source mean) and ax:copy-sign (copy loss) (iv).
In ax:calc-phases the hit probabilities are written rho_K (varrho_K in the text) and psi; in ax:alg they
are p_A, p_K, p_B.  Item (h) of ax:alg is checked in one coordinate, with e_K written as a number E.
Each line prints PASS or FAIL with the lemma item it checks; exit code 1 if any check fails.
"""
import sys
import sympy as sp

ok = []
def check(name, expr):
    e = sp.simplify(expr)
    ok.append((name, e == 0))
    print(("PASS " if e == 0 else "FAIL ") + name + ("" if e == 0 else "   residual: " + str(e)))

a0,b0,c0,f0,g0,k0,w,al,lam,p,c,L,P = sp.symbols('a0 b0 c0 f0 g0 k0 w alpha lam p c L P', positive=True)
a,b,k = sp.symbols('a b k', positive=True)

# ---------- three-phase cycle elimination (calc-phases (a), (b)) ----------
pA = w/(b0+w); uK = a0*pA; pB = uK/(f0+uK); uA = g0*pB
check("calc-phases(a): u_A closed form", uA - a0*g0*w/(f0*b0+(f0+a0)*w))
pK = uA/(c0+uA)
wsol = (a0*g0*k0-b0*c0*f0)/(a0*g0+c0*(f0+a0))
# w = k0 pK  <=>  numerator of (k0*pK - w) vanishes at wsol
num = sp.numer(sp.together(k0*pK - w))
check("calc-phases(a), alg(a): w* solves w = k0 p_K", num.subs(w, wsol))
check("calc-phases(a), alg(a): k0 - w* closed form", (k0-wsol) - c0*(a0*k0+b0*f0+f0*k0)/(a0*g0+c0*(f0+a0)))

# phase values W_A=G+uK e_K, W_K=G+w e_B, W_B=G+uA e_A in coordinates (A,K,B) relative to G
X = sp.Matrix([0,a0,-b0]); Y = sp.Matrix([g0,-f0,0]); D = sp.Matrix([-c0,0,k0])
WA = sp.Matrix([0,uK,0]); WK = sp.Matrix([0,0,w]); WB = sp.Matrix([uA,0,0])
check("calc-phases(b), alg(b): W_A = pA X + (1-pA) W_K", sp.simplify(pA*X+(1-pA)*WK-WA).norm())
check("calc-phases(b), alg(b): W_B = pB Y + (1-pB) W_A", sp.simplify(pB*Y+(1-pB)*WA-WB).norm())
WKc = (pK*D+(1-pK)*WB).subs(w, wsol);
check("calc-phases(b), alg(b): W_K = pK D + (1-pK) W_B at w*", sp.simplify(WKc - WK.subs(w,wsol)).norm())

# K phase hit: p_K = L alpha/(1-L(1-alpha)) and inverse
pKL = L*al/(1-L*(1-al))
check("calc-phases(c): hit probability rho_K = psi alpha + psi (1-alpha) rho_K", sp.simplify(pKL - (L*al + L*(1-al)*pKL)))
q = sp.symbols('q', positive=True)
check("calc-phases(c): inverse psi = rho_K/[alpha+(1-alpha)rho_K]", sp.simplify(pKL.subs(L, q/(al+(1-al)*q)) - q))
# alg(c): W_K = pi[al D + (1-al) W_K] + (1-pi) W_B with pi = pK/[al+(1-al)pK], given W_K = pK D + (1-pK) W_B
Dv, WBv = sp.symbols('Dv WBv')
WKv = q*Dv+(1-q)*WBv; pi = q/(al+(1-al)*q)
check("calc-phases(c), alg(c): restart identity for W_K", sp.simplify(pi*(al*Dv+(1-al)*WKv)+(1-pi)*WBv - WKv))

# ---------- weak cover c0=a0=0 prefix (calc-phases (d), (e)) ----------
Psol = al*(k0-w)/(b0+al*k0+(1-al)*w)
check("calc-phases(d), alg(c): weak-cover prefix probability", sp.simplify(w - (-Psol*b0 + (1-Psol)*(al*k0+(1-al)*w))))
# c0=g0=0, a0>0 phases
pK2 = w/k0; pA2 = w/(b0+w); uK2 = a0*pA2; pB2 = uK2/(f0+uK2)
X2 = sp.Matrix([0,a0,-b0]); Y2 = sp.Matrix([0,-f0,0]); D2 = sp.Matrix([0,0,k0])
WA2 = sp.Matrix([0,uK2,0]); WK2 = sp.Matrix([0,0,w]); WB2 = sp.Matrix([0,0,0])
check("calc-phases(e): c0=g0=0, W_A", sp.simplify(pA2*X2+(1-pA2)*WK2-WA2).norm())
check("calc-phases(e): c0=g0=0, W_K", sp.simplify(pK2*D2+(1-pK2)*WB2-WK2).norm())
check("calc-phases(e): c0=g0=0, W_B", sp.simplify(pB2*Y2+(1-pB2)*WA2-WB2).norm())

# ---------- centered source with a partial gate (calc-phases (f), alg (d)) ----------
z, muX, muY = sp.symbols('z muX muY', positive=True)
# S=G, S-G = muX(X-G)+muY(Y-G)+z(T-G), T-G = al(D-G)+(1-al)lam w e_B
T_G = al*D + (1-al)*lam*sp.Matrix([0,0,w])
eqs = muX*X + muY*Y + z*T_G
sol = sp.solve([eqs[0], eqs[1]], [muX, muY], dict=True)[0]
resid = sp.simplify(eqs[2].subs(sol))
target = (a0*g0*(al*k0+(1-al)*lam*w) - al*b0*c0*f0)
check("calc-phases(f), alg(d): B-residual = z[a0g0(al k0+(1-al)lam w) - al b0c0f0]/(a0g0)",
      sp.simplify(resid*(a0*g0)/z - target))
# alg(d): at w* the condition equals N * positive factor
N = a0*g0*k0-b0*c0*f0
fac = sp.simplify(target.subs(w, wsol)/N)
print("   calc-phases(f) factor:", sp.factor(fac))
check("calc-phases(f), alg(d): factor = al + (1-al) lam a0g0/den", fac - (al + (1-al)*lam*a0*g0/(a0*g0+c0*(f0+a0))))

# ---------- Q = S + [lam/theta](T-S) ----------
S_, D_ = sp.symbols('S_ D_')
Qv = (1-lam)*S_+lam*D_; Tv = al*D_+(1-al)*Qv; th = al+(1-al)*lam
check("calc-phases(g), alg(e): Q = S + [lam/(al+(1-al)lam)](T-S)", sp.simplify(Qv - (S_ + lam/th*(Tv-S_))))
check("calc-phases(g): T = (1-theta)S + theta D", sp.simplify(Tv - ((1-th)*S_+th*D_)))
# X prefix probability
TB, QB, XB = sp.symbols('TB QB XB')
Pp = (TB-QB)/(TB-XB)
check("calc-phases(h): X prefix reproduces Q_B", sp.simplify(Pp*XB+(1-Pp)*TB-QB))

# ---------- transfer functional F_w (calc-Fw) ----------
PA, PB, wR_raw, cR, GR = sp.symbols('PA PB wRraw cR GR')
def F(PA_, PB_, ww):
    return PB_-b-(b0*f0+ww*(f0+a0))*(a-PA_)/(a0*g0)-ww
check("calc-Fw(a), alg(f): F_w(D) = 0 at w*", sp.simplify(F(a-c0, b+k0, wsol)))
wR = (a0*g0*GR-b0*cR*f0)/(a0*g0+cR*(f0+a0))
check("calc-Fw(b), alg(f): a0g0 F_w(R) = (w_R - w)(a0g0+c_R(f0+a0))",
      sp.simplify(a0*g0*F(a-cR, b+GR, w) - (wR-w)*(a0*g0+cR*(f0+a0))))
v = sp.symbols('v', nonnegative=True)
PAlt = sp.symbols('PAlt')
print("   calc-Fw(c): F_w(mark with P_B=b+v, P_A=a-h):", sp.simplify(F(a-PAlt, b+v, w)), "(h=PAlt>0 => <= v-w)")

# tick recurrence
R_, WK_, Wt = sp.symbols('R_ WK_ Wt')
Wt_sol = sp.solve(sp.Eq(Wt, p*R_+(1-p)*((1-c)*Wt+c*WK_)), Wt)[0]
check("calc-tick(i): W_t - W_x = alpha_R (R - W_x)", sp.simplify(Wt_sol-WK_ - p/(p+(1-p)*c)*(R_-WK_)))
# centering: sum_j y_j Gamma(j) = 0 with c=sum y c(j), R = sum y R(j): two-label example
y1 = sp.symbols('y1', positive=True); c1,c2,R1,R2 = sp.symbols('c1 c2 R1 R2', positive=True)
cbar = y1*c1+(1-y1)*c2; Rbar = y1*R1+(1-y1)*R2
Wt2 = Wt_sol.subs({c:cbar, R_:Rbar})
G1 = p*(R1-Wt2)+(1-p)*c1*(WK_-Wt2); G2 = p*(R2-Wt2)+(1-p)*c2*(WK_-Wt2)
check("calc-tick(ii): Gamma centered under y", sp.simplify(y1*G1+(1-y1)*G2))

# ---------- renormalization and invariant law (calc-renorm, alg (h)) ----------
SS,TT,QQ,DD,mu,Lu,Eu = sp.symbols('SS TT QQ DD mu Lu Eu')
Lv = (1-al)*sp.Max(SS-QQ,0); Ev=(1-al)*sp.Max(QQ-SS,0)
for vals in [{SS:3,QQ:1},{SS:1,QQ:3}]:
    check("calc-renorm(iii): T = al D + (1-al) S - J^-_v + J^+_v at "+str(vals), sp.simplify((al*DD+(1-al)*QQ - (al*DD+(1-al)*SS - Lv + Ev)).subs(vals)))
zz = sp.symbols('zz', positive=True)
pv = zz/(zz+1-al); pu = 1-pv
Ssrc = sp.symbols('Rr')  # R
# source: S = mu R + z T - L_u + E_u with mu = 1-z ; receiver: T = al D + (1-al) S - L_v + E_v
Rr, Lvv, Evv = sp.symbols('Rr Lvv Evv')
src = sp.Eq(SS, (1-zz)*Rr + zz*TT - Lu + Eu)
rcv = sp.Eq(TT, al*DD + (1-al)*SS - Lvv + Evv)
H = pu*(1-zz)+pv*al
lhs = (pu*(1-zz)*Rr + pv*al*DD)/H
rhs = (pu*(1-zz)*SS+pv*al*TT)/H + (pu*Lu+pv*Lvv)/H - (pu*Eu+pv*Evv)/H
expr = (lhs-rhs)
# substitute Rr and DD from the equations
Rr_s = sp.solve(src, Rr)[0]; DD_s = sp.solve(rcv, DD)[0]
check("calc-renorm(iii): invariant-law identity", sp.simplify(expr.subs({Rr:Rr_s, DD:DD_s})))
check("calc-renorm(iii): pi_u z = pi_v (1-alpha)", sp.simplify(pu*zz - pv*(1-al)))
# renormalization of copy-loss chart
l0, lK, eK = sp.symbols('l0 lK eK', positive=True)
mu_, z_ = sp.symbols('mu_ z_', positive=True)
Sx = sp.symbols('Sx')
lhs8 = mu_*Rr + z_*TT - lK*eK  # = S
check("calc-renorm(i): renormalized ledger", sp.simplify((mu_/(1-l0))*Rr + (z_/(1-l0))*TT - (lK*eK + l0*lhs8)/(1-l0) - lhs8))
# invariant identity (alg h): V_u = mu_u R_u + z_u V_v - lK_u E, mu_u + z_u + l0_u = 1, pi_s z_s = pi_t z_t
zs, zt, Rs, Rt, l0s, l0t, lKs, lKt, Ek = sp.symbols('zs zt Rs Rt l0s l0t lKs lKt E', positive=True)
ms, mt = 1 - zs - l0s, 1 - zt - l0t
Vs, Vt = sp.symbols('Vs Vt')
pis, pit = zt/(zs+zt), zs/(zs+zt)
sol = sp.solve([sp.Eq(Vs, ms*Rs+zs*Vt-lKs*Ek), sp.Eq(Vt, mt*Rt+zt*Vs-lKt*Ek)], [Vs,Vt], dict=True)[0]
expr = pis*ms*Rs+pit*mt*Rt - (pis*(ms+l0s)*Vs+pit*(mt+l0t)*Vt + (pis*lKs+pit*lKt)*Ek)
check("alg(h): invariant identity (two states, with the losses l_0 and l_K)", sp.simplify(expr.subs(sol)))

# ---------- source ledger: bonus over B and mu lower bound ----------
d, s0, kap, gam, cu, pk = sp.symbols('d s0 kappa gamma c_u p_K', positive=True)
beta = 1-d
Bsym = sp.symbols('B', positive=True)
zexpr = beta*cu/Bsym
check("copy-sign(iv): gamma p_K/B_c = z gamma/(beta kappa) when c_u = kappa p_K",
      sp.simplify((gam*pk/Bsym - zexpr*gam/(beta*kap)).subs(cu, kap*pk)))
# mu(R_K - T_K) = l + mu gamma/(beta kappa) from S_K = T_K + g/(bk), S_K = mu R_K + z T_K - l + z g/(bk), mu+z=1
RK, TK, ell, muu = sp.symbols('RK TK ell muu')
SK = TK + gam/(beta*kap)
eq = sp.Eq(SK, muu*RK + (1-muu)*TK - ell + (1-muu)*gam/(beta*kap))
check("calc-onemark(a): mu(R_K-T_K) = l + mu gamma/(beta kappa)", sp.simplify(sp.solve(eq, ell)[0] - (muu*(RK-TK) - muu*gam/(beta*kap))))

print()
print("ALL PASS" if all(t for _,t in ok) else "SOME FAIL")
sys.exit(0 if all(t for _,t in ok) else 1)
