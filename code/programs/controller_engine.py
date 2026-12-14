"""Finite-controller engine used by several programs in this folder (not run on its own).

A program is a finite public automaton; each mode fixes the live state, each player's prescribed
probability of label 1, and the next mode for each dry row and each realized successor state.
A label of prescribed probability 0 is a fault: the current row is executed; if it is terminal the
mark is paid, otherwise the deviator is held at the realized live successor to the value pun[i][w]
(an explicit upper bound for the punishment value).
honest_values() solves the honest linear system exactly (sympy rationals); it assumes honest play
is absorbed with probability one.
best_response(i) solves the deviator's Markov decision problem (positive model, Never pays 0) by
value iteration in floating point, then improves and evaluates the policy found exactly with
Fractions and reports whether the Bellman optimality equation holds exactly.
"""
from fractions import Fraction as Fr
from itertools import product
import numpy as np

TUP = list(product((0, 1), repeat=3))

class Program:
    def __init__(self, game, modes, pun):
        # game[u][tau] = ('dry', {'s': prob, 't': prob}) or ('term', mark)
        # modes[name] = (u, (p0,p1,p2), nextfun) ; nextfun(tau, w) -> mode name
        self.g, self.modes, self.pun = game, modes, pun
        self.names = list(modes)
        self.idx = {m: k for k, m in enumerate(self.names)}

    def q_values(self, i, m, V, exact):
        """Return {a: (const, [(prob, mode)])} for focal i's label a at mode m."""
        u, probs, nxt = self.modes[m]
        out = {}
        for a in (0, 1):
            const = Fr(0); trans = []
            fault = (a == 1 and probs[i] == 0) or (a == 0 and probs[i] == 1)
            others = [j for j in range(3) if j != i]
            for lj in product((0, 1), repeat=2):
                tau = [0, 0, 0]; tau[i] = a
                pr = Fr(1)
                for j, l in zip(others, lj):
                    tau[j] = l
                    pr *= probs[j] if l == 1 else 1 - probs[j]
                if pr == 0: continue
                tau = tuple(tau)
                row = self.g[u][tau]
                if row[0] == 'term':
                    const += pr * row[1][i]
                else:
                    for w, pw in row[1].items():
                        if pw == 0: continue
                        if fault:
                            const += pr * pw * self.pun[i][w]
                        else:
                            trans.append((pr * pw, nxt(tau, w)))
            out[a] = (const, trans)
        return out

    def honest_values(self):
        """Exact honest value vectors (3 players) at every mode; assumes honest play is proper."""
        import sympy as sp
        n = len(self.names)
        res = {}
        for i in range(3):
            M = sp.zeros(n, n); b = sp.zeros(n, 1)
            for m in self.names:
                k = self.idx[m]; u, probs, nxt = self.modes[m]
                M[k, k] += 1
                for tau in TUP:
                    pr = Fr(1)
                    for j in range(3):
                        pr *= probs[j] if tau[j] == 1 else 1 - probs[j]
                    if pr == 0: continue
                    row = self.g[u][tau]
                    if row[0] == 'term':
                        b[k] += sp.Rational(pr.numerator, pr.denominator) * sp.Rational(row[1][i].numerator, row[1][i].denominator)
                    else:
                        for w, pw in row[1].items():
                            if pw == 0: continue
                            q = pr * pw
                            M[k, self.idx[nxt(tau, w)]] -= sp.Rational(q.numerator, q.denominator)
            sol = M.LUsolve(b)
            res[i] = {m: Fr(int(sp.fraction(sol[self.idx[m]])[0]), int(sp.fraction(sol[self.idx[m]])[1])) for m in self.names}
        return res

    def best_response(self, i, iters=200000, tol=1e-15):
        n = len(self.names)
        Q = {m: self.q_values(i, m, None, True) for m in self.names}
        # float VI
        V = np.zeros(n)
        cst = {m: {a: float(Q[m][a][0]) for a in (0, 1)} for m in self.names}
        trs = {m: {a: [(float(p), self.idx[mm]) for p, mm in Q[m][a][1]] for a in (0, 1)} for m in self.names}
        for it in range(iters):
            Vn = np.array([max(cst[m][a] + sum(p * V[j] for p, j in trs[m][a]) for a in (0, 1)) for m in self.names])
            if np.max(np.abs(Vn - V)) < tol:
                V = Vn; break
            V = Vn
        pol = {m: max((0, 1), key=lambda a: cst[m][a] + sum(p * V[j] for p, j in trs[m][a])) for m in self.names}
        for _it in range(50):
            Vex = self._eval_exact(Q, pol)
            changed = False
            for m in self.names:
                qv = {a: Q[m][a][0] + sum(p * Vex[mm] for p, mm in Q[m][a][1]) for a in (0, 1)}
                if qv[1 - pol[m]] > qv[pol[m]]:
                    pol[m] = 1 - pol[m]; changed = True
            if not changed: break
        Vex = self._eval_exact(Q, pol)
        bell_ok = True
        for m in self.names:
            best = max(Q[m][a][0] + sum(p * Vex[mm] for p, mm in Q[m][a][1]) for a in (0, 1))
            if best != Vex[m]:
                bell_ok = False
        return Vex, pol, bell_ok

    def _eval_exact(self, Q, pol):
        # exact evaluation of pol: states that never absorb get 0
        import sympy as sp
        # reachability to "absorbing mass": states with const>0 or leading to such
        absorbing = set()
        changed = True
        while changed:
            changed = False
            for m in self.names:
                if m in absorbing: continue
                c, t = Q[m][pol[m]]
                if c > 0 or any(mm in absorbing for _, mm in t) or sum(p for p, _ in t) < 1:
                    absorbing.add(m); changed = True
        act = [m for m in self.names if m in absorbing]
        ai = {m: k for k, m in enumerate(act)}
        M = sp.zeros(len(act), len(act)); b = sp.zeros(len(act), 1)
        for m in act:
            k = ai[m]; c, t = Q[m][pol[m]]
            M[k, k] += 1; b[k] += sp.Rational(c.numerator, c.denominator)
            for p, mm in t:
                if mm in ai:
                    M[k, ai[mm]] -= sp.Rational(p.numerator, p.denominator)
        sol = M.LUsolve(b) if act else []
        Vex = {m: Fr(0) for m in self.names}
        for m in act:
            num, den = sp.fraction(sp.Rational(sol[ai[m]]))
            Vex[m] = Fr(int(num), int(den))
        return Vex
