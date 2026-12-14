"""Exact checks (sympy) of the phase identities of the appendix section "Programs with a genuinely wet
receiver" (Lemma ax:wet-exact (i), (ii): the strict three-phase cycle, the K-window with restarts, the
prefix program and the weak three-phase cycle) and of Lemma ax:mobile-transfer (Mobile transfer, Leaf DRYING):
w_R = k_R upsilon_K, the three phase identities, the reset identity (DR.8) and
upsilon_K = p/[p + (1-p) cbar varrho].  Coordinates (A, K, B).
In the first part the residuals are named A0, B0, C0, F0, J0, L0 for a0, b0, g0, f0, c0, k0; in the
mobile-transfer part c0, k0 stand for c_R, k_R.
Printed only: the closed form of 1/x_1 for a three-cycle with x_l = g_l p_l, p_l = x_(l+1)/(h_l + x_(l+1))
(the recursion for the phase premia in the proof of Lemma ax:dry-receiver-palette).
Exit code 1 if a check fails.
"""
import sys
import sympy as sp

A0,B0,C0,F0,J0,L0,w = sp.symbols('A0 B0 C0 F0 J0 L0 w', positive=True)
ok = True
def chk(name, expr):
    global ok
    e = sp.simplify(expr)
    print(name, 'OK' if e == 0 else 'FAIL: %s' % e)
    if e != 0: ok = False

# strict three-phase cycle (Lemma ax:wet-exact (i)), coordinates (A,K,B)
wf = (A0*C0*L0 - B0*F0*J0)/(A0*C0 + J0*(F0+A0))
uB = wf
pA = uB/(B0+uB); uK = A0*pA; pB = uK/(F0+uK); uA = C0*pB; pK = uA/(J0+uA)
chk('strict cycle: pK = w/L0', pK - wf/L0)
X = sp.Matrix([0,A0,-B0]); Y = sp.Matrix([C0,-F0,0]); D = sp.Matrix([-J0,0,L0])  # residuals from G
WA = sp.Matrix([0,uK,0]); WK = sp.Matrix([0,0,uB]); WB = sp.Matrix([uA,0,0])
for i,(lhs,rhs) in enumerate([(WA, pA*X+(1-pA)*WK),(WB,pB*Y+(1-pB)*WA),(WK,pK*D+(1-pK)*WB)]):
    for c in range(3): chk('strict cycle: phase %d coord %d'%(i,c), lhs[c]-rhs[c])
chk('strict cycle: L0 - w formula (Lemma ax:alg (a))', (L0-wf) - J0*(A0*L0+B0*F0+F0*L0)/(A0*C0+J0*(F0+A0)))
# K-window inversion: L = pK/(alpha+(1-alpha)pK), restart after failed receiver visit
al, p = sp.symbols('alpha p', positive=True)
L = p/(al+(1-al)*p)
Wk, Wb, Dd = sp.symbols('Wk Wb Dd')
T = al*Dd + (1-al)*Wk
sol = sp.solve(sp.Eq(Wk, L*T + (1-L)*Wb), Wk)[0]
chk('K-window with restarts: W_K = pK D + (1-pK) W_B', sol - (p*Dd + (1-p)*Wb))

# prefix program (Lemma ax:wet-exact (ii))
ell, ww, b0 = sp.symbols('ell ww b0', positive=True)
pp = al*(ell-ww)/(b0+al*ell+(1-al)*ww)
Q_B = ww; T_B = al*ell + (1-al)*Q_B
chk('prefix program: B-coordinate Q = pX + (1-p)T', Q_B - (pp*(-b0) + (1-pp)*T_B))
# weak three-phase cycle c0=g0=0 (Lemma ax:wet-exact (ii))
pK2 = ww/ell; pA2 = ww/(b0+ww); a0,f0 = sp.symbols('a0 f0', positive=True)
uK2 = a0*pA2; pB2 = uK2/(f0+uK2)
X2 = sp.Matrix([0,a0,-b0]); Y2 = sp.Matrix([0,-f0,0]); D2 = sp.Matrix([0,0,ell])
WA2 = sp.Matrix([0,uK2,0]); WK2 = sp.Matrix([0,0,ww]); WB2 = sp.Matrix([0,0,0])
for i,(lhs,rhs) in enumerate([(WA2,pA2*X2+(1-pA2)*WK2),(WB2,pB2*Y2+(1-pB2)*WA2),(WK2,pK2*D2+(1-pK2)*WB2)]):
    for c in range(3): chk('weak cycle: phase %d coord %d'%(i,c), lhs[c]-rhs[c])
# Lemma alg (c) weak-cover prefix probability in its own notation: alpha(k0-w)/[b0+alpha k0+(1-alpha)w]: same as pp

# mobile return of K (Lemma ax:mobile-transfer); coordinates (A,K,B); residuals X=(0,a0,-b0), Y=(g0,-f0,0), R=(-c0,0,k0)
a0,b0,c0,f0,g0,k0 = sp.symbols('a0 b0 c0 f0 g0 k0', positive=True)
wR = (a0*g0*k0-b0*c0*f0)/(a0*g0+c0*(f0+a0))
pA = wR/(b0+wR); uK = a0*pA; pB = uK/(f0+uK); uA = g0*pB; pK = uA/(c0+uA)
chk('mobile transfer: w_R = k_R upsilon_K', wR - k0*pK)
X = sp.Matrix([0,a0,-b0]); Y = sp.Matrix([g0,-f0,0]); R = sp.Matrix([-c0,0,k0])
WA = sp.Matrix([0,uK,0]); WK = sp.Matrix([0,0,wR]); WB = sp.Matrix([uA,0,0])
for i,(lhs,rhs) in enumerate([(WA,pA*X+(1-pA)*WK),(WB,pB*Y+(1-pB)*WA),(WK,pK*R+(1-pK)*WB)]):
    for c in range(3): chk('mobile transfer: phase %d coord %d'%(i,c), lhs[c]-rhs[c])
# reset identity (DR.8): varrho = r, upsilon_K = PK, cbar = cc, W-hat = Wk_
pp, cc, PK = sp.symbols('pp cc PK', positive=True)
r = pp*(1-PK)/((1-pp)*cc*PK)
Wk_, Wb_, R_ = sp.symbols('Wk_ Wb_ R_')
V = (1-r)*Wk_ + r*Wb_
sol = sp.solve(sp.Eq(Wk_, pp*R_ + (1-pp)*((1-cc)*Wk_ + cc*V)), Wk_)[0]
chk('mobile transfer: W-hat = upsilon_K R + (1-upsilon_K) W_B from the reset identity (DR.8)', sol - (PK*R_ + (1-PK)*Wb_))
chk('mobile transfer: upsilon_K = p/[p+(1-p) cbar varrho]', PK - pp/(pp+(1-pp)*cc*r))

# strict cycle recurrence along a 3-cycle: x_l = g_l p_l, p_l = x_{l+1}/(h_l+x_{l+1})
g1,g2,g3,h1,h2,h3 = sp.symbols('g1 g2 g3 h1 h2 h3', positive=True)
# 1/x_l = 1/g_l + (h_l/g_l)/x_{l+1}; solve for y=1/x_1 along the cycle 1->2->3->1
y1 = sp.symbols('y1')
y3 = None
# y1 = 1/g1 + (h1/g1) y2, y2 = 1/g2 + (h2/g2) y3, y3 = 1/g3 + (h3/g3) y1
y2e = lambda y3v: 1/g2 + (h2/g2)*y3v
y3e = 1/g3 + (h3/g3)*y1
eq = sp.Eq(y1, 1/g1 + (h1/g1)*y2e(y3e))
y1s = sp.solve(eq, y1)[0]
print('three-cycle recurrence: 1/x1 =', sp.factor(y1s))
print('all identities OK' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
