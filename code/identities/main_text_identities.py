"""Checks of five displayed steps of the main text (before the appendix).

1. Native-valid parent ("The common minimum and full dry components", the paragraph
   after the frozen normal game): for a one-state problem in which every label is wet
   (e > 0), the conditional true reward rho is below b, and a cross pays b + eta, the value
   W-bar of the problem is at most max over labels of e*rho + (1-e)*b, plus eta.
   20,000 random cases, value iteration; we print the largest value of
   W-bar - (max_label [e rho + (1-e) b] + eta), which must be <= 0 up to floating-point error.
2. Displacement identity of the minimal-pattern and single-label paragraphs: with
   Delta(a) = (b' e(a) - g(a)) / (1 - e(a)) and weights x(a)(1 - e(a)), the mean
   displacement is b' e - g, and every supported score equals b' (exact, sympy).
3. Reduction to ordinary approximate equilibria (Section "Introduction and result"):
   a play absorbed at the end of stage theta with vector r has T-average
   ((T - theta - 1)^+ / T) r and normalized lambda-discounted payoff (1 - lambda)^(theta+1) r
   (exact, for T < 30, theta < 35; the discounted sum symbolically for theta = 4 and
   0 < lambda < 1).
4. Frozen deficit identity (items (b) and (d) of the index paragraph):
   g + (1 - e) b = b - e (b - R') with R' = g / e (exact).
5. Shift identity in the proof of Lemma "Smooth barrier" (subtracting the constant
   c = mu E sum z from the convolution cancels the extra e*c term) (exact).
Exit code 1 if a check fails.  Fixed seed.
"""
import random
import sys
from fractions import Fraction as F
import sympy as sp

random.seed(1)
failed = []


def report(name, ok):
    print(name + ":", "OK" if ok else "FAIL")
    if not ok:
        failed.append(name)


# 1. Native-valid: one-state problem, two labels, every label wet (e>0), rho<b, cross pays b+eta.
worst = -1e9
for trial in range(20000):
    b = random.uniform(0.05, 3.0)
    eta = random.choice([0.0, 1e-3])
    labels = []
    for _ in range(2):
        e = random.uniform(1e-3, 1.0)
        c = random.uniform(0, 1 - e)
        rho = random.uniform(0, b * 0.999)
        labels.append((e, c, rho))
    # value iteration (a contraction since e > 0)
    W = 0.0
    for _ in range(20000):
        Wn = max(e * rho + c * (b + eta) + (1 - e - c) * W for e, c, rho in labels)
        if abs(Wn - W) < 1e-13:
            W = Wn
            break
        W = Wn
    P = max(e * rho + (1 - e) * b for e, c, rho in labels)  # frozen score with tau = 0 (tau only raises it)
    worst = max(worst, W - (P + eta))
print("native-valid parent: largest W-bar - (P + eta) over 20000 random cases =", worst)
report("native-valid parent bound", worst <= 1e-9)

# 2. Displacement identity: E_live[Delta_j] = b'_j e - g_j (sum over own labels).
x1, bp = sp.symbols('x1 bp', positive=True)
e1, e2, g1, g2 = sp.symbols('e1 e2 g1 g2', nonnegative=True)
xs = [x1, 1 - x1]
es = [e1, e2]
gs = [g1, g2]
lhs = sum(xs[k] * (1 - es[k]) * (bp * es[k] - gs[k]) / (1 - es[k]) for k in range(2))
rhs = bp * (xs[0] * e1 + xs[1] * e2) - (xs[0] * g1 + xs[1] * g2)
report("displacement identity", sp.simplify(lhs - rhs) == 0)
k = 0
score = gs[k] + (1 - es[k]) * (bp + (bp * es[k] - gs[k]) / (1 - es[k]))
report("supported score after displacement equals b'", sp.simplify(score - bp) == 0)

# 3. T-average and discounted payoff of a play absorbed at the end of stage theta.
ok = True
for T in range(1, 30):
    for theta in range(0, 35):
        avg = F(sum(1 for n in range(T) if n > theta), T)
        if avg != F(max(T - theta - 1, 0), T):
            ok = False
report("T-average formula", ok)
lam = sp.symbols('lam', positive=True)
n = sp.symbols('n', integer=True, nonnegative=True)
th = 4
# normalized discounted payoff: lam * sum_{n > theta} (1 - lam)^n, a geometric series for 0 < lam < 1;
# sympy returns it as lam * Piecewise(...), whose first branch holds for |1 - lam| < 1.
disc = sp.piecewise_fold(sp.summation(lam * (1 - lam) ** n, (n, th + 1, sp.oo)))
first_branch = disc.args[0][0] if isinstance(disc, sp.Piecewise) else disc
report("discounted formula", sp.simplify(first_branch - (1 - lam) ** (th + 1)) == 0)

# 4. Frozen deficit identity: phi^0 = g + (1-e) b = b - e (b - R'), R' = g/e.
e, g, b = sp.symbols('e g b', positive=True)
report("frozen deficit identity", sp.simplify((g + (1 - e) * b) - (b - e * (b - g / e))) == 0)

# 5. Shift identity in the barrier proof: H = Jhat - c, c = mu E sum z.
#    Jhat(b) <= mu d + e*c + (1-e)*Jhat_avg  ==>  H(b) <= mu d + (1-e) H_avg.
mu, d, c, Ja = sp.symbols('mu d c Ja')
Jb_bound = mu * d + e * c + (1 - e) * Ja
H_bound = Jb_bound - c
report("barrier shift identity", sp.simplify(H_bound - (mu * d + (1 - e) * (Ja - c))) == 0)

print("all checks passed" if not failed else "FAILED: " + ", ".join(failed))
sys.exit(1 if failed else 0)
