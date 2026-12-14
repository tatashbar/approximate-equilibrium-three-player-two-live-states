"""Mobile transfer program of Lemma ax:mobile-transfer (Leaf DRYING) on one explicit game, with windows and
a reset that meet the mesh condition of the lemma, with and without the score test of the carrier of v,
and, as a contrast, with a coarse reset of fixed length that the lemma excludes.

Instance (coordinates (A, B, K) as in the lemma; every mark lies in [0, 1], so Pbar = 1):
  u (HC) edge: carrier K (its cross label c crosses with probability kappa = 1/2), outsiders A, B with
    h-monos X = (1/2, 1/4, 3/4) and Y = (3/4, 1/2, 1/4); rows in which an outsider is nonquiet while K
    plays c (the c-context monos) and rows with two nonquiet players (collisions) pay (1, 1, 1), the
    largest mark, which is the worst case for the honest players.
  v (CC) edge with carrier A: two dry labels l1, l2 with weights y = (1/2, 1/2) and crossing
    probabilities c(l1) = 1/4, c(l2) = 3/4 (so cbar = 1/2); K's mono at v pays R(l1) = (0, 1, 1/2),
    R(l2) = (1/2, 1, 1/2), mean R = (1/4, 1, 1/2); B's mono at v pays (1, 1/2, 1) or (0, 1/2, 0).
  G = (1/2, 1/2, 1/2), so a0 = b0 = g0 = f0 = c_R = 1/4, k_R = 1/2, w_R = 1/12, v0 = 0 and T = G.
The program is the one in the proof of the lemma: trial at v (K pulses with probability p, A draws its
label from y); after a crossing from v the reset at u (K's cross attempts s_m, where kappa s_m are the
pulses of a window of total hit 1 - varrho); then the B-window (total hit p_B), the A-window (total hit
p_A), and the launch (K's cross label with probability p_c), which leads back to a trial.  Every window
is split into pulses that are at most the mesh pbar; the reset has every attempt s_m <= pbar, so its
number of dates grows as pbar -> 0 and as p -> 0 (the mesh is chosen after p).  The score test of A
(optional) adds the score Gamma(l) of the lemma at each trial and raises an alarm when the sum reaches
the threshold vartheta; A is then held to the upper bound of its native.

What is computed: for each player, the best value of a unilateral deviation against the others'
prescribed play, at the first trial, minus the honest value W-hat of the lemma (the "gain").  The value
of a deviator as a function of the value at the next trial is a convex piecewise-linear function; we
compute it backwards through the launch, the windows and the reset as an upper envelope of lines, and
take the least fixed point at the trial by bisection.  For A with the score test we use value iteration
over the levels of the score (to 1e-13).  All of this is floating point.
Not modelled: the trial cap N_tr, the elapsed cap and the naming at a cap (the program is uncut); the
natives are replaced by the upper bounds that the lemma assumes, m(u) <= G and m(v) <= T = G.

Runs: (1) vartheta = 0.05, p decreasing, and then mesh = p_c = p/4; (2) p = 0.01 and the mesh decreasing;
(3) the coarse reset (attempts up to 0.9, which violates the mesh condition), other windows as in (1);
(4) p = 0.005, mesh = p/4, vartheta decreasing.
Checks (exit code 1 if one fails): under the mesh condition every reset attempt is at most the mesh, and
the gains of B and K are at most Pbar times the mesh and fall when the mesh falls; with the test A's gain
is below vartheta and falls with vartheta; without the test A's gain is the same in every run; with the
coarse reset the gains of A and B stay above 0.3 for every p.  This is a test on one instance, not a proof.
"""
import math
import sys
import numpy as np

PBAR = 1.0
KAPPA = 0.5
X = np.array([.5, .25, .75]); Y = np.array([.75, .5, .25])
XC = np.array([1., 1., 1.]); YC = np.array([1., 1., 1.]); COLL = np.array([1., 1., 1.])
Y_LAW = [0.5, 0.5]; C_LAB = [0.25, 0.75]
R_LAB = [np.array([0., 1., .5]), np.array([.5, 1., .5])]
RB_LAB = [np.array([1., .5, 1.]), np.array([0., .5, 0.])]
G = np.array([.5, .5, .5]); a0 = b0 = g0 = f0 = cR = .25; kR = .5
wR = (a0*g0*kR - b0*cR*f0)/(a0*g0 + cR*(f0 + a0))
pA = wR/(b0+wR); uK = a0*pA; pB = uK/(f0+uK); uA = g0*pB; upsK = uA/(cR+uA)
W_HAT = G + np.array([0, wR, 0]); W_A = G + np.array([0, 0, uK]); W_B = G + np.array([uA, 0, 0])
CBAR = sum(y*c for y, c in zip(Y_LAW, C_LAB))
M_U = G.copy(); M_V = G.copy()          # upper bounds for the natives (hypotheses of the lemma)


def window(q, mesh):
    """Pulses of a window of total hit q, each at most mesh (the pulses of the lemma)."""
    n = max(1, math.ceil(q*(1-mesh)/(mesh*(1-q)) - 1e-12))
    while True:
        pul = [(q/n)/(1-(m-1)*q/n) for m in range(1, n+1)]
        if max(pul) <= mesh + 1e-15:
            return pul
        n += 1


# ---------- convex piecewise-linear functions of x on [0, 1], as arrays of lines (slope, intercept) ----------
def prune(lines):
    """Upper envelope on [0, 1] of a family of lines (ties up to 1e-15)."""
    keep = []
    for s, c in sorted(map(tuple, lines)):
        if keep and abs(keep[-1][0]-s) < 1e-15:
            keep[-1] = (s, max(keep[-1][1], c))
        else:
            keep.append((s, c))
    hull = []
    for s, c in keep:
        while len(hull) >= 2:
            s1, c1 = hull[-2]; s2, c2 = hull[-1]
            if (c - c1)*(s2 - s1) >= (c2 - c1)*(s - s1):
                hull.pop()
            else:
                break
        hull.append((s, c))
    out = []
    for i, (s, c) in enumerate(hull):
        lo = -math.inf if i == 0 else (c - hull[i-1][1])/(hull[i-1][0] - s)
        hi = math.inf if i == len(hull)-1 else (hull[i+1][1] - c)/(s - hull[i+1][0])
        if hi >= 0 and lo <= 1 and hi >= lo:
            out.append((s, c))
    return np.array(out)


def ev(L, x):
    x = np.asarray(x, dtype=float)
    return (np.outer(x, L[:, 0]) + L[:, 1]).max(axis=1) if x.ndim else (L[:, 0]*x + L[:, 1]).max()


def affine(L, s, c0, t):
    """The function c0 + s*L(x) + t*x."""
    M = L.copy(); M[:, 0] = s*M[:, 0] + t; M[:, 1] = s*M[:, 1] + c0
    return M


# ---------- one date at u: the options of deviator i ----------
def u_options(i, probs):
    """probs = (A nonquiet, B nonquiet, K plays c).  Returns the options (c0, s, t) of player i:
    value = c0 + s*V_next(x) + t*x, where x is the value at the next trial."""
    opts = []
    for lab in (0, 1):            # 0 = quiet or h, 1 = nonquiet or c
        pr = list(probs)
        honest_p = pr[i] if lab == 1 else 1-pr[i]
        supported = honest_p > 0
        pr[i] = float(lab)
        c0 = s = t = 0.0
        for an in (0, 1):
            for bn in (0, 1):
                for kc in (0, 1):
                    w = (pr[0] if an else 1-pr[0])*(pr[1] if bn else 1-pr[1])*(pr[2] if kc else 1-pr[2])
                    if w == 0:
                        continue
                    if an and bn:
                        c0 += w*COLL[i]
                    elif an:
                        c0 += w*(XC if kc else X)[i]
                    elif bn:
                        c0 += w*(YC if kc else Y)[i]
                    else:
                        cross = KAPPA if kc else 0.0
                        if supported:
                            s += w*(1-cross); t += w*cross
                        else:                 # a fault on a dry row: held to the native bound
                            c0 += w*((1-cross)*M_U[i] + cross*M_V[i])
        opts.append((c0, s, t))
    return opts


def u_chain(i, mesh, p_c, varrho, reset_mesh):
    """Backwards through launch, A-window, B-window and reset.  Returns the value at the first reset date
    as a function of the value at the next trial, and the reset attempts s_m (each at most reset_mesh)."""
    L = prune(np.array([(t/(1-s), c0/(1-s)) for c0, s, t in u_options(i, (0., 0., p_c)) if s < 1-1e-15]))
    for q in reversed(window(pA, mesh)):
        L = prune(np.vstack([affine(L, s, c0, t) for c0, s, t in u_options(i, (q, 0., 0.))]))
    for q in reversed(window(pB, mesh)):
        L = prune(np.vstack([affine(L, s, c0, t) for c0, s, t in u_options(i, (0., q, 0.))]))
    pulses = window(1-varrho, KAPPA*reset_mesh)     # kappa*s_m are the pulses, so s_m <= reset_mesh
    for q in reversed(pulses):
        L = prune(np.vstack([affine(L, s, c0, t) for c0, s, t in u_options(i, (0., 0., q/KAPPA))]))
    return L, [q/KAPPA for q in pulses]


# ---------- the trial at v ----------
def trial_value(i, p, Z, x):
    """Best one-trial value of deviator i, given the value x at the next trial and the reset value Z(x)."""
    zx = ev(Z, x)
    if i == 0:   # A, the carrier of v, chooses its label
        return max(p*R_LAB[l][0] + (1-p)*((1-C_LAB[l])*x + C_LAB[l]*zx) for l in (0, 1))
    best = -1
    for lab in (0, 1):
        if i == 2:   # K: pulse or not, both supported
            if lab == 1:
                val = sum(Y_LAW[l]*R_LAB[l][2] for l in (0, 1))
            else:
                val = sum(Y_LAW[l]*((1-C_LAB[l])*x + C_LAB[l]*zx) for l in (0, 1))
        else:        # B: quiet, or nonquiet (a fault, terminal)
            if lab == 0:
                val = sum(Y_LAW[l]*(p*R_LAB[l][1] + (1-p)*((1-C_LAB[l])*x + C_LAB[l]*zx)) for l in (0, 1))
            else:
                val = sum(Y_LAW[l]*(p*COLL[1] + (1-p)*RB_LAB[l][1]) for l in (0, 1))
        best = max(best, val)
    return best


def least_fixed_point(F):
    lo, hi = 0.0, PBAR
    for _ in range(200):
        mid = (lo+hi)/2
        if F(mid) <= mid + 1e-15:
            hi = mid
        else:
            lo = mid
    return hi


def carrier_with_test(p, Z, vartheta, varrho):
    """Value of the carrier A with the score test: value iteration over the levels of the score."""
    VR_A = (1-varrho)*W_HAT[0] + varrho*W_B[0]
    gam = [p*(R_LAB[l][0]-W_HAT[0]) + (1-p)*C_LAB[l]*(VR_A-W_HAT[0]) for l in (0, 1)]
    assert abs(sum(Y_LAW[l]*gam[l] for l in (0, 1))) < 1e-12     # the score is centered under y
    g = gam[1]                                   # here gam[0] = -g
    Lv = math.ceil(vartheta/g)                   # alarm when the score reaches vartheta
    D = 3*Lv + 50
    levels = np.arange(-D, Lv)                   # score = g*level
    x = np.zeros(len(levels))
    for _ in range(200000):
        up = np.append(x[1:], np.nan); dn = np.insert(x[:-1], 0, x[0])
        zup = ev(Z, np.nan_to_num(up)); zdn = ev(Z, dn)
        alarm_up = levels + 1 >= Lv
        v2 = p*R_LAB[1][0] + (1-p)*np.where(alarm_up, (1-C_LAB[1])*M_V[0] + C_LAB[1]*M_U[0],
                                              (1-C_LAB[1])*np.nan_to_num(up) + C_LAB[1]*zup)
        v1 = p*R_LAB[0][0] + (1-p)*((1-C_LAB[0])*dn + C_LAB[0]*zdn)
        xn = np.maximum(v1, v2)
        if np.max(np.abs(xn-x)) < 1e-13:
            x = xn
            break
        x = xn
    return x[D]


def run(p, mesh, p_c, vartheta, reset_mesh=None):
    varrho = p*(1-upsK)/((1-p)*CBAR*upsK)
    assert p <= CBAR*upsK/4 + 1e-15                 # hypothesis of the lemma
    res = {}
    for i, nm in enumerate("ABK"):
        Z, attempts = u_chain(i, mesh, p_c, varrho, mesh if reset_mesh is None else reset_mesh)
        res[nm] = least_fixed_point(lambda x: trial_value(i, p, Z, x)) - W_HAT[i]
        if i == 0:
            res['A_test'] = carrier_with_test(p, Z, vartheta, varrho) - W_HAT[0]
    s_max = max(attempts)
    C_tr = PBAR*(1 + 2/(CBAR*upsK))
    part = vartheta + 2*C_tr*p + PBAR*(p + max(mesh, s_max) + p_c)
    return res, s_max, len(attempts), part


if __name__ == "__main__":
    failed = []

    def check(name, ok):
        if not ok:
            failed.append(name)
        print("check: %s: %s" % (name, "OK" if ok else "FAIL"))

    print("instance: w_R = %.6f, p_A = %.4f, p_B = %.4f, upsilon_K = %.6f, cbar = %.3f, W-hat = %s"
          % (wR, pA, pB, upsK, CBAR, W_HAT))
    print("gain = best value of a unilateral deviation at the first trial minus W-hat (uncut program,"
          " floating point);")
    print("'A' = the carrier of v without the score test, 'A+test' = with it; s_max = largest reset attempt;"
          " n_reset = reset dates;")
    print("'(DR.7) part' = vartheta + 2 C_tr p + Pbar (p + max(mesh, s_max) + p_c), the first terms of (DR.7)")
    hdr = "%8s %9s %8s %9s | %9s %9s %9s %9s | %10s" % ("p", "mesh", "s_max", "n_reset", "gain A", "A+test",
                                                        "gain B", "gain K", "(DR.7) part")
    fmt = "%8.4f %9.6f %8.5f %9d | %9.5f %9.5f %9.5f %9.5f | %10.5f"
    vartheta = 0.05
    no_test = []

    print("\n(1) mesh condition, vartheta = %.2f; p decreasing, then mesh = p_c = p/4 (windows and reset"
          " attempts <= mesh):" % vartheta)
    print(hdr)
    rows = []
    for p in [0.02, 0.01, 0.005, 0.0025]:
        r, s_max, n_res, part = run(p, p/4, p/4, vartheta)
        print(fmt % (p, p/4, s_max, n_res, r['A'], r['A_test'], r['B'], r['K'], part))
        rows.append((p/4, s_max, r)); no_test.append(r['A'])

    print("\n(2) mesh condition, p = 0.01, vartheta = %.2f; mesh = p_c decreasing:" % vartheta)
    print(hdr)
    rows2 = []
    for mesh in [0.01, 0.0025, 0.001, 0.0004]:
        r, s_max, n_res, part = run(0.01, mesh, mesh, vartheta)
        print(fmt % (0.01, mesh, s_max, n_res, r['A'], r['A_test'], r['B'], r['K'], part))
        rows2.append((mesh, s_max, r)); no_test.append(r['A'])
    for label, rr in (("(1)", rows), ("(2)", rows2)):
        check(label + " every reset attempt is at most the mesh", all(s <= m + 1e-12 for m, s, _ in rr))
        check(label + " gains of B and K are at most Pbar * mesh",
              all(r[k] <= PBAR*m for m, _, r in rr for k in "BK"))
        check(label + " gains of B and K fall with the mesh",
              all(rr[j+1][2][k] < rr[j][2][k] for j in range(len(rr)-1) for k in "BK"))
        check(label + " gain of A with the test is below vartheta", all(r['A_test'] < vartheta for _, _, r in rr))
    print("gain/mesh in (1) and (2): B %s, K %s"
          % (["%.3f" % (r['B']/m) for m, _, r in rows + rows2], ["%.3f" % (r['K']/m) for m, _, r in rows + rows2]))

    print("\n(3) coarse reset of fixed length (K's attempts up to 0.9, outside the mesh condition); windows"
          " and p_c = p/4:")
    print(hdr)
    rows3 = []
    for p in [0.02, 0.01, 0.005, 0.0025]:
        r, s_max, n_res, part = run(p, p/4, p/4, vartheta, reset_mesh=0.9)
        print(fmt % (p, p/4, s_max, n_res, r['A'], r['A_test'], r['B'], r['K'], part))
        rows3.append((p, s_max, r))
    check("(3) the reset attempts are not small (largest above 0.8)", all(s > 0.8 for _, s, _ in rows3))
    check("(3) gains of A (with and without the test) and of B stay above 0.3 for every p",
          all(r[k] > 0.3 for _, _, r in rows3 for k in ("A", "A_test", "B")))

    print("\n(4) mesh condition, p = 0.005, mesh = p_c = p/4; vartheta decreasing:")
    rows4 = []
    for th in [0.2, 0.1, 0.05, 0.025, 0.0125]:
        r, s_max, n_res, part = run(0.005, 0.00125, 0.00125, th)
        print("vartheta = %.4f: gain A without the test %.5f, A with the test %.5f, B %.5f, K %.5f"
              % (th, r['A'], r['A_test'], r['B'], r['K']))
        rows4.append((th, r)); no_test.append(r['A'])
    check("(4) gain of A with the test is below vartheta and falls with vartheta",
          all(r['A_test'] < th for th, r in rows4)
          and all(rows4[j+1][1]['A_test'] < rows4[j][1]['A_test'] for j in range(len(rows4)-1)))
    check("(1), (2), (4) gain of A without the test is the same in every run (it does not fall)",
          max(no_test) - min(no_test) < 1e-6 and min(no_test) > 0.1)

    print("all checks passed" if not failed else "FAILED: " + "; ".join(failed))
    sys.exit(1 if failed else 0)
