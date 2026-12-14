"""Mobile return of K with a score test of the context carrier (Lemma ax:mobile-transfer; the score is that
of Lemma ax:calc-tick and the alarm rule that of Lemma ax:monitor-gain), on one explicit game.

Game, coordinates (A, K, B) = players 0, 1, 2.  s is an (HC) edge: h = (0,0,0) holds surely,
c = (0,1,0) crosses to t with probability kappa = 1/2; A's and B's monos X, Y at s.  t is a (CC) edge
with carrier A: the dry rows (k,0,0), k in {0,1}, cross back with probability c(k) = 1/2, 1/4; K's mono
at t pays R(k) (its mean over y = (1/2,1/2) is G + (-c0, 0, k0)); B's mono at t pays Z(k).
G = (1,1,1), all residuals 1/2 except k0 = 1.  Rows with two nonquiet players pay the collision mark
(Mc, Mc, Mc).  Calendar: A-window, launch (K crosses with a small probability), trials at t (K pulses with
probability p; A draws k from y), reset window of K (total crossing chance 1 - varrho), B-window, back to
the A-window.  Score of A: the sum of the centered one-trial changes Gamma(k) over the reached trials at t;
an alarm (score above the threshold vartheta) names A, who is then held to 1.  The trial cap
N_tr = ceil(log(1/zeta)/p) of the lemma (zeta = 0.01; called H in the code) ends the program; the deviator
then receives either 1 (named) or the worst case U = 3.
The deviator's best value is computed by backward induction in the number of reached trials (floating
point); "honest" is the value of honest play; TT is the value at the first trial, A0 at the A-window start.

Mesh condition.  Lemma ax:mobile-transfer asks that the mesh (the largest per-date probability of the A- and
B-windows and of the reset attempts) be chosen after p, so that the reset, whose total crossing chance
1 - varrho tends to 1 as p -> 0, has more and more dates.  Experiments 1, 2 and 4 use coarse windows of a
fixed number of dates (4 in the A- and B-windows, 6 in the reset), which are outside that condition;
experiment 3 meets it for p = 1/50.  Runs under the mesh condition for several p are in
mobile_transfer_mesh_condition.py.

Four experiments:
 1. Mc = 3 (collisions pay more than every pending value), coarse windows: focal A with and without the
    score test, and foreign focals K and B with the test (vartheta = 0.05).  Here the coarse windows have
    large per-date probabilities, so the collision charge dominates the gains.
 2. Mc = 1/100 (no collision premium): isolates the context channel.  Without the test A gains the same
    amount for every p; with it A's gain is below vartheta plus a small term; honest loss from false alarms.
 3. Mc = 3 with refined windows (largest per-date probability mu, the mesh): gains of A, K and B against
    the reference number 2 Mc mu.
 4. Mc = 1/100, foreign focal K exploiting an innocent alarm of A: K's gain with and without the test,
    and the number p log(1/zeta)/vartheta^2 (the order of the innocent-alarm term 2 Pbar Phi of (DR.7)).
Not modelled: the elapsed cap; the naming rule (replaced by the fixed payoffs above); natives are
explicit values (1).
"""
import numpy as np
from fractions import Fraction as Fr
import math, sys

def setup(p, kappa=Fr(1, 2), Mc=Fr(3), nA=4, nB=4, nR=6, qL=Fr(1, 20)):
    G = (Fr(1), Fr(1), Fr(1))
    a0, b0, g0, f0, c0, k0 = Fr(1, 2), Fr(1, 2), Fr(1, 2), Fr(1, 2), Fr(1, 2), Fr(1)
    X = (G[0], G[1] + a0, G[2] - b0); Y = (G[0] + g0, G[1] - f0, G[2])
    R = {0: (Fr(1, 4), Fr(1), Fr(2)), 1: (Fr(3, 4), Fr(1), Fr(2))}          # mean over y=(1/2,1/2): G+(-c0,0,k0)
    Z = {0: (Fr(1), Fr(1), Fr(1)), 1: (Fr(1), Fr(1), Fr(1))}                # B's t-mono, own 1 <= W_K,B
    ct = {0: Fr(1, 2), 1: Fr(1, 4)}; cbar = (ct[0] + ct[1]) / 2
    wR = (a0 * g0 * k0 - b0 * c0 * f0) / (a0 * g0 + c0 * (f0 + a0))
    pA = wR / (b0 + wR); uK = a0 * pA; pB = uK / (f0 + uK); uA = g0 * pB; pK = uA / (c0 + uA)
    r = p * (1 - pK) / ((1 - p) * cbar * pK)
    assert 0 < r < 1
    WK = (G[0], G[1], G[2] + wR); WB = (G[0] + uA, G[1], G[2]); WA = (G[0], G[1] + uK, G[2])
    V = tuple((1 - r) * WK[i] + r * WB[i] for i in range(3))
    D = {k: p * (R[k][0] - WK[0]) + (1 - p) * ct[k] * (V[0] - WK[0]) for k in (0, 1)}
    assert D[0] == -D[1], D
    def win(total, n):
        qf = 1 - (1 - float(total)) ** (1.0 / n)
        qs = [Fr(qf).limit_denominator(10 ** 6)] * (n - 1)
        rem = 1 - total
        for x in qs: rem /= (1 - x)
        qs.append(1 - rem); return qs
    qa = win(pA, nA); qb = win(pB, nB); qr = [x / kappa for x in win(1 - r, nR)]
    assert all(0 < x < 1 for x in qa + qb + qr)
    P = dict(p=p, kappa=kappa, Mc=Mc, X=X, Y=Y, R=R, Z=Z, ct=ct, r=r, WK=WK, WB=WB, WA=WA, V=V, D1=D[1],
             qa=qa, qb=qb, qr=qr, qL=qL, pK=pK, wR=wR)
    return {k: (float(v) if isinstance(v, Fr) else v) for k, v in P.items()}

def F(x):
    if isinstance(x, tuple): return tuple(float(y) for y in x)
    if isinstance(x, dict): return {k: F(v) for k, v in x.items()}
    if isinstance(x, list): return [float(y) for y in x]
    return float(x)

def solve(P, focal, mode, theta, H, deadline, alarm_pay):
    """focal in {0,1,2}; mode 'br' or 'honest'; theta=None means no score monitor.
    deadline: payoff to the focal at the trial deadline (named -> native 1, or worst case U).
    alarm_pay: focal's payoff once A is named by the score alarm (A held to its native).
    Returns value at TT(0,0) and at A_slot0(0,0), plus (for honest) false-alarm and deadline probabilities."""
    p, kap, Mc = P['p'], P['kappa'], P['Mc']
    X, Y, R, Z, ct = F(P['X']), F(P['Y']), F(P['R']), F(P['Z']), F(P['ct'])
    qa, qb, qr, qL = F(P['qa']), F(P['qb']), F(P['qr']), float(P['qL'])
    D1 = float(P['D1'])
    mth = H + 1 if theta is None else int(math.floor(theta / D1 + 1e-12))   # alarm when m > mth
    mlo = -H
    Mn = mth - mlo + 1                      # m in [mlo, mth]
    ms = np.arange(mlo, mth + 1)
    br = (mode == 'br')
    pun = 1.0                               # explicit punishers give 1 to the named player at either state
    f = focal
    def pick(vals, nominal_w):
        # vals: list of arrays per focal label; nominal_w: nominal prob of label 1 for the focal
        if br: return np.maximum(vals[0], vals[1])
        return (1 - nominal_w) * vals[0] + nominal_w * vals[1]
    # s-chain from a given TT value vector VT (same n, m): returns RESET0 entry value and A_slot0 value
    def s_chain(VT):
        # LAUNCH: K crosses w.p. qL*kappa per date; A,B quiet.
        if f == 1:
            VL = VT.copy() if br else VT.copy()     # K's best/honest: eventually cross -> VT (stalling gives 0)
        else:
            # focal outsider: quiet -> VT eventually; fault (nonquiet) one shot: (1-qL) own mono + qL*Mc
            own_mono = X[0] if f == 0 else Y[2]
            fault = (1 - qL) * own_mono + qL * Mc
            VL = np.maximum(VT, fault) if br else VT.copy()
        # A window (backwards)
        nxt = VL
        for q in reversed(qa):
            if f == 0:   # A is issuer: label 1 gives X (K,B quiet)
                v0 = nxt; v1 = np.full(Mn, X[0])
                nxt = pick([v0, v1], q)
            elif f == 1:  # K: H nominal; C is a fault
                v0 = q * X[1] + (1 - q) * nxt
                v1 = q * Mc + (1 - q) * pun
                nxt = np.maximum(v0, v1) if br else v0
            else:         # B: quiet nominal; nonquiet fault
                v0 = q * X[2] + (1 - q) * nxt
                v1 = q * Mc + (1 - q) * Y[2]
                nxt = np.maximum(v0, v1) if br else v0
        VA0 = nxt
        nxt = VA0
        for q in reversed(qb):
            if f == 2:
                v0 = nxt; v1 = np.full(Mn, Y[2]); nxt = pick([v0, v1], q)
            elif f == 1:
                v0 = q * Y[1] + (1 - q) * nxt; v1 = q * Mc + (1 - q) * pun
                nxt = np.maximum(v0, v1) if br else v0
            else:
                v0 = q * Y[0] + (1 - q) * nxt; v1 = q * Mc + (1 - q) * X[0]
                nxt = np.maximum(v0, v1) if br else v0
        VB0 = nxt
        nxt = VB0
        for q in reversed(qr):
            if f == 1:   # K is the reset owner: C -> kappa VT + (1-kappa) next ; H -> next
                v0 = nxt; v1 = kap * VT + (1 - kap) * nxt
                nxt = pick([v0, v1], q)
            else:
                v0 = q * (kap * VT + (1 - kap) * nxt) + (1 - q) * nxt
                own_mono = X[0] if f == 0 else Y[2]
                v1 = q * Mc + (1 - q) * own_mono
                nxt = np.maximum(v0, v1) if br else v0
        VR0 = nxt
        return VR0, VA0
    # backward induction in n
    VT_next = np.full(Mn, float(deadline))
    VR_next, VA_next = s_chain(VT_next)
    def shift(vec, d):
        # value at m+d for each m (index), alarm if m+d > mth -> marker NaN handled by caller
        out = np.full(Mn, np.nan)
        if d == 1: out[:-1] = vec[1:]
        else: out[1:] = vec[:-1]
        return out
    # honest probabilities (only meaningful for mode honest): track separately with focal-independent chain
    for n in range(H - 1, -1, -1):
        vals = {}
        for k in (0, 1):
            d = 1 if k == 1 else -1
            hold = shift(VT_next, d); cross = shift(VR_next, d)
            alarm = np.isnan(hold) | ((ms + d) > mth)
            hold = np.where(alarm, alarm_pay, hold); cross = np.where(alarm, alarm_pay, cross)
            live = (1 - ct[k]) * hold + ct[k] * cross
            vals[k] = live
        if f == 0:
            v = {k: p * R[k][0] + (1 - p) * vals[k] for k in (0, 1)}
            VT = pick([v[0], v[1]], 0.5)
        elif f == 1:
            live = 0.5 * vals[0] + 0.5 * vals[1]
            pulse = 0.5 * R[0][1] + 0.5 * R[1][1]
            v0 = live; v1 = np.full(Mn, pulse)
            VT = pick([v0, v1], p)
        else:
            quiet = 0.5 * (p * R[0][2] + (1 - p) * vals[0]) + 0.5 * (p * R[1][2] + (1 - p) * vals[1])
            fault = 0.5 * ((1 - p) * Z[0][2] + p * Mc) + 0.5 * ((1 - p) * Z[1][2] + p * Mc)
            VT = np.maximum(quiet, fault) if br else quiet
        VR, VA = s_chain(VT)
        VT_next, VR_next, VA_next = VT, VR, VA
    i0 = 0 - mlo
    return VT_next[i0], VA_next[i0]

def experiment_1():
    U = 3.0
    zeta = 0.01
    print('=== experiment 1: collision mark Mc = 3, coarse windows (outside the mesh condition of the lemma)')
    print('focal A (tested carrier).  payoff after an alarm 1; payoff at the trial cap: named (1) / worst (U=3)')
    for pden in (25, 50, 100, 200, 400):
        p = Fr(1, pden)
        P = setup(p)
        H = int(math.ceil(math.log(1 / zeta) / float(p)))
        hon = solve(P, 0, 'honest', None, H, 1.0, 1.0)
        nomon = solve(P, 0, 'br', None, H, 1.0, 1.0)
        line = 'p=1/%d varrho=%.4f Gamma=%.5f N_tr=%d  honest TT=%.5f A0=%.5f | no test BR TT=%.5f (gain %.4f) A0=%.5f (gain %.4f)' % (
            pden, P['r'], P['D1'], H, hon[0], hon[1], nomon[0], nomon[0] - hon[0], nomon[1], nomon[1] - hon[1])
        print(line)
        for theta in (0.1, 0.05, 0.02):
            honm = solve(P, 0, 'honest', theta, H, 1.0, 1.0)
            b1 = solve(P, 0, 'br', theta, H, 1.0, 1.0)
            b2 = solve(P, 0, 'br', theta, H, U, 1.0)
            print('     vartheta=%.2f honest TT=%.5f | BR TT gain (named at the cap) %.5f, (worst at the cap) %.5f ; vartheta + Gamma = %.4f' % (
                theta, honm[0], b1[0] - honm[0], b2[0] - honm[0], theta + float(P['D1'])))
    print()
    print('foreign focals K and B with the test on honest A (vartheta=0.05).')
    print('When A is named, K and B stay quiet and A takes X at s: payoffs after an alarm of A = X = (1, 3/2, 1/2).')
    for pden in (25, 50, 100, 200):
        p = Fr(1, pden); P = setup(p)
        H = int(math.ceil(math.log(1 / zeta) / float(p)))
        for f, nm, apay in ((1, 'K', 1.5), (2, 'B', 0.5)):
            hon = solve(P, f, 'honest', 0.05, H, 1.0, apay)
            b1 = solve(P, f, 'br', 0.05, H, 1.0, apay)
            b2 = solve(P, f, 'br', 0.05, H, U, apay)
            hon0 = solve(P, f, 'honest', None, H, 1.0, apay)
            print('p=1/%d focal %s: honest TT=%.5f (no test %.5f) A0=%.5f | BR gain TT named %.5f worst %.5f ; A0 named %.5f' % (
                pden, nm, hon[0], hon0[0], hon[1], b1[0] - hon[0], b2[0] - hon[0], b1[1] - hon[1]))


def experiment_2():
    zeta = 0.01; U = 3.0
    print('=== experiment 2: no collision premium (Mc = 1/100), coarse windows')
    for pden in (25, 50, 100, 200):
        p = Fr(1, pden); P = setup(p, Mc=Fr(1, 100))
        H = int(math.ceil(math.log(1/zeta)/float(p)))
        hon = solve(P, 0, 'honest', None, H, 1.0, 1.0); nom = solve(P, 0, 'br', None, H, 1.0, 1.0)
        out = 'p=1/%d N_tr=%d focal A: no test gain TT %.5f A0 %.5f' % (pden, H, nom[0]-hon[0], nom[1]-hon[1])
        for th in (0.1, 0.05, 0.02):
            hm = solve(P, 0, 'honest', th, H, 1.0, 1.0); b = solve(P, 0, 'br', th, H, 1.0, 1.0); bw = solve(P, 0, 'br', th, H, U, 1.0)
            out += ' | vartheta=%.2f gain %.5f (worst at the cap %.5f), honest loss %.5f' % (th, b[0]-hm[0], bw[0]-hm[0], 1-hm[0])
        print(out)
        for f, nm, apay in ((1, 'K', 1.5), (2, 'B', 0.5)):
            hon = solve(P, f, 'honest', 0.05, H, 1.0, apay); b1 = solve(P, f, 'br', 0.05, H, 1.0, apay); b2 = solve(P, f, 'br', 0.05, H, U, apay)
            print('        focal %s vartheta=0.05: honest TT %.5f A0 %.5f; BR gain TT named %.5f worst %.5f; A0 named %.5f' % (nm, hon[0], hon[1], b1[0]-hon[0], b2[0]-hon[0], b1[1]-hon[1]))


def experiment_3():
    zeta = 0.01
    print('=== experiment 3: collision mark Mc = 3, p = 1/50, windows and reset refined so that every per-date probability is <= mu (the mesh)')
    p = Fr(1, 50); H = int(math.ceil(math.log(1/zeta)/float(p)))
    for mu in (0.04, 0.02, 0.01, 0.005):
        P0 = setup(p)
        r = P0['r']; kap = 0.5
        nR = int(math.ceil(math.log(1/r)/(kap*mu))); nA = int(math.ceil(-math.log(1-0.25)/mu)); nB = int(math.ceil(-math.log(1-0.2)/mu))
        P = setup(p, Mc=Fr(3), nA=nA, nB=nB, nR=nR, qL=Fr(mu).limit_denominator(1000))
        pmax = max(P['qa'] + P['qb'] + P['qr'] + [P['qL']])
        out = 'mu=%.3f (pmax %.4f, nA=%d nB=%d nR=%d):' % (mu, pmax, nA, nB, nR)
        for f, nm, apay in ((0, 'A', 1.0), (1, 'K', 1.5), (2, 'B', 0.5)):
            hon = solve(P, f, 'honest', 0.05, H, 1.0, apay); b = solve(P, f, 'br', 0.05, H, 1.0, apay)
            out += '  %s gain TT %.4f A0 %.4f;' % (nm, b[0]-hon[0], b[1]-hon[1])
        print(out, ' 2*Mc*pmax = %.4f' % (2*3*pmax))


def experiment_4():
    zeta = 0.01
    print('=== experiment 4: foreign focal K and the score alarm of honest A (Mc = 1/100), coarse windows')
    for pden in (25, 50, 100, 200):
        p = Fr(1, pden); P = setup(p, Mc=Fr(1, 100)); H = int(math.ceil(math.log(1/zeta)/float(p)))
        for th in (0.05, 0.02):
            hon = solve(P, 1, 'honest', th, H, 1.0, 1.5); br = solve(P, 1, 'br', th, H, 1.0, 1.5)
            hon0 = solve(P, 1, 'honest', None, H, 1.0, 1.5); br0 = solve(P, 1, 'br', None, H, 1.0, 1.5)
            print('p=1/%d vartheta=%.2f: K gain with the test %.5f, without the test %.5f; p log(1/zeta)/vartheta^2 = %.4f' % (
                pden, th, br[0]-hon[0], br0[0]-hon0[0], float(p)*math.log(1/zeta)/th**2))


if __name__ == '__main__':
    experiment_1()
    print()
    experiment_2()
    print()
    experiment_3()
    print()
    experiment_4()
