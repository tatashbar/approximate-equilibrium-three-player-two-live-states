"""Checks of estimates in the appendix section "Programs with a genuinely wet receiver: a common deviation
bound" (Lemma ax:wet-centered and the window bounds of its notation subsection), of the honest value of the
return mode in item 1 of the paragraph "Leaf PARTIAL", of the prefix program, and of the score of
Lemma ax:mobile-transfer.

1. Centered portfolio (Lemma ax:wet-centered, proof): 200 random gain-one strict transfers X, Y, D with
   centered weights (mu_X X + mu_Y Y + mu_D D = G), exact rational arithmetic, period mass varpi <= alpha/4
   (called w in the code).  Slot-start values
   P_l = G + varpi sum_{q<l} mu_q (G - R_q) / (1 - varpi sum_{q<l} mu_q) satisfy the Bellman equation
   P_l = psi_l R_l + (1 - psi_l) P_{l+1} exactly (with P after the last slot = G), and the values at the slot
   starts and inside the D-window and the X-window lie within 2 varpi Pbar of G (the bound
   |W - G| <= 2 varpi Pbar of the proof).
2. Leaf PARTIAL, item 1 (honest values): a return mode that is a K-window with crossing chance
   L = lambda/(alpha + (1-alpha) lambda), followed by the S-mode, has value Q = (1-lambda) S + lambda D when the
   value at v is T = alpha D + (1-alpha) Q (exact).
3. Prefix program (Lemma ax:wet-exact (ii), Lemma ax:calc-phases (d)): Q = P X + (1-P) T in every coordinate
   for P = alpha (k0 - w)/(b0 + alpha k0 + (1-alpha) w) (exact).
4. Score of Lemma ax:mobile-transfer: the coefficient (1-p) c varrho of the crossing term of Gamma, with
   varrho = p (1-upsilon_K)/((1-p) cbar upsilon_K) (printed).
5. Window of hit chance psi <= 1/2 realised by L equal pulses (kappa' = 1): the pulse 1-(1-psi)^(1/L) is at
   most log(1/(1-psi))/L, and the exposure L*pulse <= log(1/(1-psi)) <= 2 psi (floating point, 9 cases).
Exit code 1 if a check fails.  Fixed seed.
"""
from fractions import Fraction as Fr
import math
import random
import sys
import sympy as sp

random.seed(1)
ok = True


# 1. centered portfolio with exact conditional rates: slot-start values, internal values
def check_centered(G, R, mu, alpha, w):
    # R: list of marks for slots in order (X,Y,D) as vectors; mu weights sum 1 with sum mu R = G
    n = len(R)
    P = []
    for l in range(n):
        Pl = [G[c] + w*sum(mu[q]*(G[c]-R[q][c]) for q in range(l))/(1-w*sum(mu[q] for q in range(l))) for c in range(3)]
        P.append(Pl)
    # verify Bellman: P_l = r_l R_l + (1-r_l) P_{l+1}, P_n = G (period restart)
    for l in range(n):
        r = w*mu[l]/(1-w*sum(mu[q] for q in range(l)))
        nxt = P[l+1] if l+1 < n else G
        for c in range(3):
            assert P[l][c] == r*R[l][c] + (1-r)*nxt[c]
    return P


for trial in range(200):
    # random centered gain-one triple in coordinates (A,B,K)
    a, b, GK = [Fr(random.randint(5, 20), 10) for _ in range(3)]
    a0, b0, f0, g0, c0 = [Fr(random.randint(1, 9), 20) for _ in range(5)]
    k0 = b0*c0*f0/(a0*g0)   # gain one
    G = (a, b, GK)
    X = (a, b-b0, GK+a0); Y = (a+g0, b, GK-f0); D = (a-c0, b+k0, GK)
    # weights: A-coord: mu_Y g0 = mu_D c0 ; K: mu_X a0 = mu_Y f0 ; B: mu_D k0 = mu_X b0
    mX = Fr(1); mY = mX*a0/f0; mD = mY*g0/c0
    assert mD*k0 == mX*b0
    s = mX+mY+mD; mu = [mX/s, mY/s, mD/s]
    assert all(sum(m*V[c] for m, V in zip(mu, (X, Y, D))) == G[c] for c in range(3))
    Pbar = max(max(X), max(Y), max(D), max(G))
    alpha = Fr(random.randint(1, 10), 10)
    w = alpha/4 * Fr(random.randint(1, 10), 10)
    P = check_centered(G, [X, Y, D], mu, alpha, w)
    for l in range(3):
        for c in range(3):
            if abs(P[l][c]-G[c]) > 2*w*Pbar:
                ok = False; print('slot start bound fails')
    # internal values in the D-window: P_next + rho*alpha*(D-P_next), rho <= r_D/alpha
    rD = w*mu[2]/(1-w*(mu[0]+mu[1])); Pn = G  # the slot after D is the period start
    for rho in (rD/alpha, rD/(2*alpha)):
        val = [Pn[c] + rho*alpha*(D[c]-Pn[c]) for c in range(3)]
        if any(abs(val[c]-G[c]) > 2*w*Pbar for c in range(3)):
            ok = False; print('D window bound fails')
    # internal values in the X-window
    rX = w*mu[0]
    for rho in (rX, rX/3):
        val = [rho*X[c] + (1-rho)*P[1][c] for c in range(3)]
        if any(abs(val[c]-G[c]) > 2*w*Pbar for c in range(3)):
            ok = False; print('X window bound fails')
print('centered portfolio, 200 random instances (Bellman equation, |value - G| <= 2 varpi Pbar):', 'OK' if ok else 'FAIL')
# 2. Leaf PARTIAL item 1: return mode (K-window with L), S-mode start S, value at v T=alpha D+(1-alpha)Q
al, lam, S, D = sp.symbols('alpha lambda S D', positive=True)
Q = (1-lam)*S + lam*D; T = al*D + (1-al)*Q; L = lam/(al+(1-al)*lam)
Qt = sp.symbols('Qt')
sol = sp.solve(sp.Eq(Qt, L*(al*D+(1-al)*Qt) + (1-L)*S), Qt)[0]
c2 = sp.simplify(sol-Q) == 0
print('Leaf PARTIAL item 1: value of the return mode equals Q:', c2)
# 3. prefix identity in all coordinates, coordinates (A,B,K): D-G = k0 e_B, X-G = -b0 e_B
k0, b0, w = sp.symbols('k0 b0 w', positive=True)
p = al*(k0-w)/(b0+al*k0+(1-al)*w)
Qv = sp.Matrix([0, w, 0]); Dv = sp.Matrix([0, k0, 0]); Xv = sp.Matrix([0, -b0, 0])
Tv = al*Dv + (1-al)*Qv
c3 = all(sp.simplify(Qv[c] - (p*Xv[c] + (1-p)*Tv[c])) == 0 for c in range(3))
print('prefix identity:', c3)
# 4. score of the mobile transfer: (1-p) c varrho = p c (1-upsilon_K)/(cbar upsilon_K) <= p c/(cbar upsilon_K)
p_, c_, cb, pK = sp.symbols('p c cbar upsilon_K', positive=True)
psi = p_*(1-pK)/((1-p_)*cb*pK)
print('mobile transfer score: (1-p) c varrho =', sp.simplify((1-p_)*c_*psi), ' <= p c/(cbar upsilon_K)')
# 5. window pulse: 1-(1-psi)^(1/L) <= log(1/(1-psi))/L, exposure sum <= log(1/(1-psi)) <= 2 psi for psi<=1/2 (r below)
c5 = True
for r in (0.01, 0.2, 0.5):
    for Ln in (1, 3, 50):
        pi = 1-(1-r)**(1/Ln)
        c5 = c5 and pi <= math.log(1/(1-r))/Ln + 1e-15 and Ln*pi <= math.log(1/(1-r)) + 1e-15 \
            and math.log(1/(1-r)) <= 2*r + 1e-15
print('window bounds:', 'OK' if c5 else 'FAIL')
ok = ok and c2 and c3 and c5
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
