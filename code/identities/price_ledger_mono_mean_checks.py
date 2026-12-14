"""Checks of four statements of the appendix sections "The selector map: fallbacks, inner limits and the
credit" and "Calculations at a declaring source".

1. Lemma ax:calc-price (price functional): with Lambda(t) = (b0 f0 t^2/(a0 g0), 1, b0 t/a0) in the order
   (A, B, K), the prices of X - G, Y - G, D - G are b0 (t - 1), (b0 f0/a0) t (t - 1) and
   (a0 g0 k0 - b0 c0 f0 t^2)/(a0 g0) (exact; printed in factored form and compared).
2. Lemma ax:copy-sign (copy loss) (iii): the rearrangement of the Bellman equation of the source with the
   copy fallback into B_c V_u = d rho R + d (1-rho)(1-chi) F^d + beta c_u V_v + gamma p_K - d (1-rho) chi (V_u - F^c)
   (exact; one coordinate, written V, T, c, p in the code).
3. Lemma ax:calc-renorm (i) and (ii) (exact).
4. Lemma ax:mono-mean (mono decomposition): for three outsiders with nonquiet probabilities at most 1/4
   and arbitrary marks in [0, 1] (so Pbar = 1), the conditional terminal mean differs from the
   mono-card mixture by at most 4 Pbar p_max, and the missing weight 1 - sum pi_i is at most 4 p_max.
   3000 random exact cases (fixed seed); we print the largest of |E|/(Pbar p_max) and
   (1 - sum pi)/p_max, which must be at most 4.
Exit code 1 if a check fails.
"""
import itertools
import random
import sys
from fractions import Fraction as Fr
import sympy as sp

random.seed(0)
ok = True


def report(name, cond):
    global ok
    print(name + ":", "OK" if cond else "FAIL")
    ok = ok and bool(cond)


a0, b0, c0, f0, g0, k0, t = sp.symbols('a0 b0 c0 f0 g0 k0 t', positive=True)
# 1. price vector in (A,B,K): L_B=1, L_K=(b0/a0)t, L_A=(b0/a0)(f0/g0)t^2
LB = 1; LK = b0/a0*t; LA = b0*f0/(a0*g0)*t**2
pX = sp.simplify(a0*LK-b0*LB); pY = sp.simplify(g0*LA-f0*LK); pD = sp.simplify(k0*LB-c0*LA)
print('X price', sp.factor(pX), '; Y price', sp.factor(pY), '; D price', sp.factor(pD))
report("price functional values", sp.simplify(pX - b0*(t-1)) == 0 and sp.simplify(pY - b0*f0/a0*t*(t-1)) == 0
       and sp.simplify(pD - (a0*g0*k0-b0*c0*f0*t**2)/(a0*g0)) == 0)
# 2. copy-loss Bellman rearrangement
d, beta, c, rho, chi, R, Fd, Fc, T, gam, p, V = sp.symbols('d beta c rho chi R Fd Fc T gamma p V')
lhs = V*(d+beta*c)-(d*rho*R+d*(1-rho)*((1-chi)*Fd+chi*Fc)+beta*c*T+gam*p)
Bc = d*(1-(1-rho)*chi)+beta*c
rhs = V*Bc-(d*rho*R+d*(1-rho)*(1-chi)*Fd+beta*c*T+gam*p-d*(1-rho)*chi*(V-Fc))
report("copy-loss rearrangement", sp.simplify(lhs-rhs) == 0)
# 3. renormalization (i)
mu, z, l0, lK, eK, S, Rr, TT = sp.symbols('mu z l0 lK eK S Rr TT')
Sx = mu*Rr+z*TT-lK*eK
report("renormalization (i)", sp.simplify(mu/(1-l0)*Rr+z/(1-l0)*TT-(l0*Sx+lK*eK)/(1-l0)-Sx) == 0)
# renormalization (ii) = (DC.3): S=mu R+zT-L (mu+z=1), T=al D+(1-al)Q
al, D, Q, L = sp.symbols('alpha D Q L')
Sv = (1-z)*Rr+z*(al*D+(1-al)*Q)-L
report("renormalization (ii), (DC.3)", sp.simplify((1-z)*(Rr-Sv)+z*al*(D-Sv)-(L+z*(1-al)*(Sv-Q))) == 0)
# 4. mono-mean bound: random exact cases, 3 outsiders, card marks
worst = 0
for _ in range(3000):
    ps = [Fr(random.randint(0, 250), 1000) for _ in range(3)]
    pm = max(ps)
    if pm == 0:
        continue
    P = [Fr(random.randint(0, 100), 100) for _ in range(3)]  # one coordinate of each mono card
    # marks of rows with several nonquiet outsiders arbitrary in [0,1]
    g = 0; e = 0; only = [0, 0, 0]
    for s in itertools.product([0, 1], repeat=3):
        pr = 1
        for i in range(3):
            pr *= ps[i] if s[i] else 1-ps[i]
        k = sum(s)
        if k == 0:
            continue
        e += pr
        if k == 1:
            i = s.index(1); only[i] += pr; g += pr*P[i]
        else:
            g += pr*Fr(random.randint(0, 100), 100)
    pis = [o/e for o in only]
    err = abs(g/e-sum(pi*Pi for pi, Pi in zip(pis, P)))
    worst = max(worst, err/pm, (1-sum(pis))/pm)
print('mono decomposition: largest of |E|/(Pbar p_max) and (1-sum pi)/p_max =', float(worst), '(lemma: <= 4)')
report("mono decomposition bound", worst <= 4)
print("ALL PASS" if ok else "SOME FAIL")
sys.exit(0 if ok else 1)
