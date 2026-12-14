# Programs for "binary three-player games with two live states"

The programs in this folder are not part of the proofs; the proofs in the paper are written proofs and do not
depend on any computation. The programs recompute displayed identities of the text in exact arithmetic, and test
some of the strategy profiles ("programs") of the appendix on small explicit games by computing best responses
against them.

## Requirements and use

Python 3.11 with sympy (we used 1.14) and numpy (we used 2.4). No program reads or writes files, uses the network,
or depends on the current directory. Every random choice uses a fixed seed, so the output is deterministic.
Each command below is given from the repository root, where this folder is `code/`; each program exits with
code 0 when its checks hold and with code 1 when an asserted check fails. The saved output of each program is in
`outputs/`, under the same relative name with the extension `.txt`. Run times were measured on a desktop
computer (Windows 11, Python 3.11.0); each program uses one core.

Labels such as `ax:alg` and `lem:mass` are the LaTeX labels of the lemmas in the current text; "(P.5)", "(DR.8)",
"(CONST.3)" are equation tags of the appendix. A statement is named by its title and label so that it can be
found by a text search. Symbols follow the text: `pbar` is the mesh (the largest per-date probability of a
program), `varpi` the mass of a centered period, `psi` the hit chance of a window, `zeta` the rarity of the
cutoffs, `vartheta` the alarm threshold of a score test, `varrho` and `upsilon_K` the reset parameter and the
effective hit probability of Lemma "Mobile transfer" (`ax:mobile-transfer`), `Pbar` the bound on the marks.
Where a program uses another name in its code, its docstring says so.

Words used below: an *exact* check is done in rational arithmetic or symbolically with sympy, so that "holds"
means equality of rational functions or numbers; a *numerical* test uses floating point (value iteration to a
tolerance of about 1e-12 to 1e-15), so its small numbers such as 1e-16 are zero up to floating-point error.

## 1. Layers: `layers/`

### `layers/layer_reduction_random_games.py`
- Command: `python3 -I -B code/layers/layer_reduction_random_games.py` (about 10 s; numpy).
- Statement: Section "Reduction to literal sure absorption or no absorption" (`sec:layers`): the honest stopped
  payoff of the layered profile equals `V^N`, and the recursion `err_k <= eta + (1 - e_min) err_{k-1}` together
  with the tail term `Rbar_0 (1 - e_min)^N`.
- What it computes: 40 random games with two live states, three players and two actions per player and state,
  whose wet rows absorb only with some probability. For each layer we fix an arbitrary stationary product profile
  (not an equilibrium), compute by value iteration the honest values `V^k` of the auxiliary games, their largest
  unilateral regrets `eta_k`, and the best deviation payoff in the original game against the layered profile
  (with the largest prize after the `N`-th surviving wet occurrence). It checks that the honest stopped payoff is
  `V^N` and that every deviation gain is at most `sum_k (1-e_min)^(N-k) eta_k + Rbar_0 (1-e_min)^N`.
- Result: all 40 games pass; the largest ratio of gain to bound is 0.81. This is a numerical test of the
  inequality on random instances, not a proof.

## 2. Identities: `identities/`

All programs in this folder are exact (sympy or Python fractions), except where a random search or floating
point is stated.

### `identities/main_text_identities.py`
- Command: `python3 -I -B code/identities/main_text_identities.py` (about 7 s; sympy).
- Statements: (1) the native-valid parent in Section "The common minimum and full dry components" (the chain
  `W-bar <= e rho + (1-e) b + eta <= hat b + eta` for a one-state problem in which every label is wet);
  (2) the displacement identity `E_live Delta = b' e - g` and "all supported scores equal `b'`" of the
  minimal-pattern and single-label paragraphs of the same section; (3) the T-average `((T-theta-1)^+/T) r` and the
  normalized discounted payoff `(1-lambda)^(theta+1) r` of a play absorbed at the end of stage `theta`
  (Section "Introduction and result"); (4) the frozen deficit identity `g + (1-e) b = b - e (b - R')` (items (b)
  and (d) of the index paragraph); (5) the shift identity in the proof of Lemma "Smooth barrier" (`lem:mass`).
- What it computes: (1) is a numerical test on 20,000 random cases by value iteration (largest excess
  -1.7e-6, that is, no violation); (2)-(5) are exact.

### `identities/barrier_shift_and_minimal_pattern.py`
- Command: `python3 -I -B code/identities/barrier_shift_and_minimal_pattern.py` (about 10 s; sympy).
- Statements: Lemma "Smooth barrier" (`lem:mass`), proof: a common upward shift raises the slack of a literal
  guard by `e z`, and subtracting `mu zbar` cancels the extra term; the rearrangement of the inequality of the
  local first-cross game (displayed after Lemma "Never exclusion", `lem:never`) that gives `p_T -> 0`; the
  minimal wet pattern paragraph of Section "The common minimum and full dry components": with the displacements
  `Delta_i`, every supported score equals `b'`, the mean displacement is `e (b' - R')`, the true hazard is of exact
  order `p^k`, and the second moment of the displacement is `O(p^(2k-1))`.
- What it computes: exact algebra; the minimal-pattern part is checked for `k = 2` and `k = 3` on one explicit
  wet row (hazard 1/3, fixed rational rewards), with the prices `b'` symbolic. It checks the orders on this
  example, not in general.

### `identities/selector_algebra.py`
- Command: `python3 -I -B code/identities/selector_algebra.py` (about 9 s; sympy).
- Statements: Lemma "algebraic identities" (`ax:alg`), items (a)-(h) (item (h) with the losses `l_0` and `l_K`,
  in one coordinate); in the appendix section "Calculations at a declaring source": Lemma "phase identities"
  (`ax:calc-phases`) (a)-(h), Lemma "transfer functional" (`ax:calc-Fw`) (a)-(c), Lemma "context score"
  (`ax:calc-tick`) (i)-(ii), Lemma "renormalization" (`ax:calc-renorm`) (i), (iii), Lemma "carrier receipt of the
  source mean" (`ax:calc-onemark`) (a); and Lemma "copy loss" (`ax:copy-sign`) (iv). Each printed line names the
  item it checks.
- What it computes: 30 exact identities, all PASS. Inequalities stated in these lemmas (for example signs and
  bounds) are not checked, except that the factor in `ax:calc-phases` (f) is displayed.

### `identities/travel_slopes.py`
- Command: `python3 -I -B code/identities/travel_slopes.py` (about 5 s; sympy).
- Statement: the five identities of Lemma "travel identities" (`ax:calc-travel`), which Lemma "opposed slopes"
  (`ax:calc-slopes`) uses.
- What it computes: the difference between each computed expression and the right side of the lemma; all five
  vanish exactly. The inequalities of `ax:calc-slopes` are not checked.

### `identities/partial_leaf_identities.py`
- Command: `python3 -I -B code/identities/partial_leaf_identities.py` (about 6 s; sympy).
- Statement: the identities of the appendix paragraph "Leaf PARTIAL": the segment identity (P.5) and `L < 1` for
  `lambda < 1`; the weak-interval recipes of item 2 (prefix probability of 2(a); the three phase identities and
  the K-window identity of 2(b), with `psi_K = p_K/[alpha + (1-alpha) p_K]`); the elimination of the weights in
  (P.4) (Lemma `ax:alg` (d)); the centered combination at the endpoint `w' = 0`; the conditional window chances
  `varpi theta_j / (1 - varpi sum_{l<j} theta_l)` of item 1 (Lemma `ax:alg` (g)); and the order `d^(10/3)` of the
  carrier loss for `delta = d^3`, `s0 = d^(2/3)` (printed).
- What it computes: exact identities, all OK.

### `identities/drying_and_constant_identities.py`
- Command: `python3 -I -B code/identities/drying_and_constant_identities.py` (about 9 s; sympy).
- Statements: identities used in the paragraphs "Leaf DRYING" and "Leaf CONST" and in Lemma "Constant callback
  with a drying receiver" (`ax:dry-constant-controller`): Lemma `ax:alg` (a), (b), (c), (e), (f); the reset
  identity (DR.8) of Lemma "Mobile transfer" (`ax:mobile-transfer`) and the centering of its score `Gamma`
  (Lemma `ax:calc-tick` (ii)); (CONST.3) and the solution of the K-coordinate equation behind (CONST.2); the
  identity (DC.3); the A- and B-ledgers (DR.4) of Leaf DRYING, without their `O(s0)` terms; the weak-cover
  prefix; and the bound `e_v/alpha <= (d + beta L_v)/beta` in the proof of Lemma "receiver carrier at a held
  receiver" (`ax:calc-recv-tie`).
- What it computes: exact identities, all OK; the solution behind (CONST.2) is only printed.

### `identities/wet_and_mobile_program_identities.py`
- Command: `python3 -I -B code/identities/wet_and_mobile_program_identities.py` (about 6 s; sympy).
- Statements: the phase identities of Lemma "exact phase programs" (`ax:wet-exact`) (i) strict three-phase cycle
  and the K-window with restarts, (ii) prefix program and weak three-phase cycle; the phase values, `w_R = k_R
  upsilon_K`, the reset identity (DR.8) and `upsilon_K = p/[p + (1-p) cbar varrho]` of Lemma "Mobile transfer"
  (`ax:mobile-transfer`).
- What it computes: exact identities, all OK; the closed form of `1/x_1` for the recursion of the phase premia of
  a three-cycle (proof of Lemma "Receiver palette", `ax:dry-receiver-palette`) is printed.

### `identities/palette_collision_checks.py`
- Command: `python3 -I -B code/identities/palette_collision_checks.py` (about 5 s; sympy).
- Statements: Lemma `ax:alg` (a), (b) in the coordinates (harmed, carrier, favored) used in case (S) of the
  two-venue palette (Lemma `ax:physical-palette`); the fact that inside the window of the harmed player the
  pending value does not drop below the target on the favored axis (property (P-a) of its proof); the value at
  the start of a centered period equals the mean of the marks (conditional chances of Lemma `ax:alg` (g)); and
  the two bounds of Lemma "rare collisions" (`ax:collisions`) (b).
- What it computes: exact identities; the collision bounds are checked in floating point on 1000 random cases
  with three outsiders.

### `identities/price_ledger_mono_mean_checks.py`
- Command: `python3 -I -B code/identities/price_ledger_mono_mean_checks.py` (about 7 s; sympy).
- Statements: the three prices in the proof of Lemma "price functional" (`ax:calc-price`); the rearrangement in
  Lemma "copy loss" (`ax:copy-sign`) (iii); Lemma `ax:calc-renorm` (i), (ii) (= (DC.3)); and the bounds
  `||E|| <= 4 Pbar p_max`, `sum pi_i >= 1 - 4 p_max` of Lemma "mono decomposition" (`ax:mono-mean`).
- What it computes: exact identities; the mono-decomposition bounds on 3000 random exact cases with three
  outsiders (nonquiet probabilities at most 1/4, marks in [0, 1]); the largest observed ratio is 1.06 (the lemma
  allows 4).

### `identities/centered_window_bounds.py`
- Command: `python3 -I -B code/identities/centered_window_bounds.py` (about 5 s; sympy).
- Statements: proof of Lemma "centered portfolio" (`ax:wet-centered`): the slot-start values satisfy the Bellman
  equation exactly, and the values at the slot starts and inside the windows lie within `2 varpi Pbar` of `G`;
  the honest value `Q` of the return mode in item 1 of Leaf PARTIAL; the prefix identity of the prefix program in
  every coordinate; the coefficient `(1-p) c varrho` of the score of Lemma `ax:mobile-transfer` (printed); the
  window bounds `pulse <= log(1/(1-psi))/L` and exposure `<= log(1/(1-psi)) <= 2 psi` of the notation subsection
  of Section "Programs with a genuinely wet receiver".
- What it computes: the centered part on 200 random gain-one instances in exact rational arithmetic; the window
  bounds in floating point on nine cases.

## 3. Best-response tests of programs: `programs/`

Each of these programs builds a profile ("program") of the appendix on one or a few explicit games with two live
states, computes the honest values (exactly where stated) and, for each player, the best value of a unilateral
deviation against the others' prescribed play, at every state of the program's finite controller. The
"gain" is best value minus honest value. These are tests on chosen instances: a small gain is consistent with
the lemma's bound for those parameters, and a gain that shrinks when the parameters that the lemma sends to zero
are made smaller is consistent with the order of limits of the lemma. They do not prove the lemmas. What each test
models and what it leaves out is stated for each program; in all of them, after an unsupported label the
deviator is held to an explicit number (an exact native in the simplest games, otherwise an upper bound for it, or
a numerical approximation where stated), and the cutoffs, caps and naming rules of the lemmas are not modelled
unless stated.

`programs/controller_engine.py` is a shared file of functions used by three of the programs below (finite
controller, exact honest values, best response by value iteration followed by exact policy evaluation and an
exact check of the Bellman optimality equation); it is not run on its own.

### `programs/anchor_and_cover_best_response.py`
- Command: `python3 -I -B code/programs/anchor_and_cover_best_response.py` (about 130 s; numpy).
- Statements: Lemma "anchor" (`ax:anchor`) and Lemma "receiver cover" (`ax:cover`).
- Modelled: the anchor (the issuer offers with probability `p = 0.001` per date, the others play the HOLD labels)
  and the cover (K crosses with probability `pi = 0.001`, the receiver product is pure). Deviation values by
  value iteration in floating point. Punishment values are a discounted minmax (discount 0.9995) over a grid of
  the punishers' mixed actions, an approximation of the natives.
- Instances: one fixed game (anchor with hypotheses holding; an offer where hypothesis (A1) fails, as a control;
  a cover), and random games in which s is an (HC) edge and t a vertex that crosses surely: 20 anchor instances
  and 6 cover instances.
- Result: largest anchor gain 1e-10 (zero up to floating point) with no instance above the bound `p Pbar` of the
  lemma; the control offer gives a gain 0.09 to B, as expected when (A1) fails; largest cover gain 2.0e-4, below
  `pi Pbar = 1e-3`.

### `programs/strict_cycle_best_response.py`
- Command: `python3 -I -B code/programs/strict_cycle_best_response.py` (about 5 s; numpy, sympy).
- Statement: Lemma "exact phase programs" (`ax:wet-exact`) (i), the strict three-phase cycle of Leaf CYCLE.
- Modelled: an (HC) edge s and a crossing vertex t; gain 2; the receiver product with K mixing (probability 1/3);
  windows of A, K and B realised by 1, 2 or 4 independent pulses per window. Honest values and best responses
  exact (rational). Natives are exact here (value 1 for every player).
- Not modelled: cutoffs, caps, the elapsed cap.
- Result: the honest values equal the phase values `W_A, W_K, W_B` at the window starts and `T` at t exactly.
  The deviation gains come only from collisions (two nonquiet players; collision mark 3 for everyone): the largest
  gain is 1.14, 0.62, 0.32 with 1, 2, 4 pulses per window (mesh `pbar` = 0.57, 0.31, 0.16), below the term
  `Pbar pbar` of the lemma with `Pbar = 3`, and it is exactly zero when the collision marks are 1/10.

### `programs/relay_and_random_cycles_best_response.py`
- Command: `python3 -I -B code/programs/relay_and_random_cycles_best_response.py` (about 10 s; numpy, sympy).
- Statements: (a) Lemma "receiver cover" (`ax:cover`), the relay of Lemma `ax:wet-exact` (iii); (b) Lemma
  `ax:wet-exact` (i) on random instances.
- Modelled: (a) one explicit game, relay with K's cross probability 1/10 and 1, the receiver plays (1,1,1);
  (b) 40 random rational strict cycles (gain > 1, two pulses per window, random collision mark `Mc`), exact.
  Punishment values are explicit upper bounds for the natives.
- Result: (a) honest payoff (3,1,1) from both states and every gain exactly 0; (b) honest values equal the phase
  values exactly in all 40 instances; the largest ratio of gain to `pbar Mc` (mesh times collision mark) is 0.75;
  every instance whose collision mark is below all floors has gain 0.

### `programs/centered_portfolio_best_response.py`
- Command: `python3 -I -B code/programs/centered_portfolio_best_response.py` (about 6 s; numpy, sympy).
- Statement: Lemma "centered portfolio" (`ax:wet-centered`).
- Modelled: a gain-one strict transfer with all residuals 1/2 and centered weights 1/3; periods of mass
  `varpi = 1/10, 1/20, 1/40, 1/80` (each slot one date); two slot orders. Exact.
- Not modelled: the caps on periods and entries and the elapsed cap (the program is uncapped).
- Result: honest value `G` at the period start; the largest gain divided by `varpi` is 0.091, 0.087, 0.085,
  0.084, that is, the gain is of order `varpi`, as in the lemma.

### `programs/partial_leaf_best_response.py`
- Command: `python3 -I -B code/programs/partial_leaf_best_response.py` (about 60 s; numpy).
- Statement: the programs of the paragraph "Leaf PARTIAL": the segment (P.5), the weak interval 2(a) and 2(b),
  and the centered combination of item 3; their deviation bound is (P.6).
- Modelled: four explicit instances; u an (HC) edge with `kappa = 1/2`, v a vertex at which only K mixes (alpha
  = 1/2); collisions pay `Pbar = 3` to everyone; a coarse and a fine mesh (with period masses `varpi` = 0.05,
  0.01 and 0.01, 0.002). Floating-point value iteration.
- Not modelled: the receiver is a vertex (not an edge); natives are replaced by upper bounds (G_K at u, T_K at v);
  the cap on dates at v, the cap on periods, the elapsed cap and the naming rule are not modelled, so the
  bound (P.6) itself is not computed.
- Result: the honest payoff from v equals `T` in every instance. The largest gain over all program states is
  0.086 (coarse) and 0.0060 (fine); every instance's gain shrinks with the mesh.

### `programs/mobile_transfer_best_response.py`
- Command: `python3 -I -B code/programs/mobile_transfer_best_response.py` (about 10 s; sympy). The variants
  `small` and `tape_small` (finer windows, `p = 1/100`) can be named on the command line; they take several
  minutes each and are not part of the saved output.
- Statement: Lemma "Mobile transfer" (`ax:mobile-transfer`), Leaf DRYING.
- Modelled: u an (HC) edge, v a (CC) edge with carrier A; the calendar of the lemma (A-window, launch, trial,
  reset, B-window). Honest values exact; best responses by floating-point value iteration. Natives replaced
  by the constant 2.
- Not modelled: the score test of the lemma, the trial cap, the elapsed cap and naming.
- Outside the lemma's condition: the windows and the reset have a fixed number of dates (6; 30 and 40 in the
  variants `small`, `tape_small`), so their per-date probabilities do not tend to zero; the lemma asks for a mesh
  `pbar`, chosen after `p`, that bounds every pulse of the A- and B-windows and every reset attempt. Runs that
  meet this condition are in `programs/mobile_transfer_mesh_condition.py`.
- Result: in every variant the honest value at the receiver root is `W-hat = G + w_R e_B` exactly, the phase
  values are as in the lemma, and every pending honest value is at least `G`; K gains 0. Variant `base`: A gains
  0.20 and B gains 0.21, through collisions (a nonquiet outsider at a date where K crosses, with the "c-context"
  marks above X and Y); the A gain equals the launch probability 1/5 times the difference 1 of the marks; the
  largest per-date probability is 0.25, so these gains are of the size of the collision term `Pbar pbar` of
  (DR.7), but this test does not show that they vanish. Variant `harmless` (c-context marks equal to X, Y): every
  gain is 0. Variant `tape` (A's label changes its continuation): A gains 0.091 by choosing its label; this is
  the deviation that the score test of the lemma is there to stop, and the test is not part of this program.

### `programs/mobile_return_score_monitor.py`
- Command: `python3 -I -B code/programs/mobile_return_score_monitor.py` (about 57 s; numpy).
- Statements: Lemma "Mobile transfer" (`ax:mobile-transfer`) with the score of Lemma "context score"
  (`ax:calc-tick`) and the alarm of Lemma "gain of a tested player" (`ax:monitor-gain`); the innocent-alarm term
  `2 Pbar Phi` of (DR.7).
- Modelled: the mobile return of K with the score test of the carrier A, the trial cap
  `N_tr = ceil(log(1/zeta)/p)` (`zeta = 0.01`), on one explicit game; the deviator's best value by backward
  induction (floating point). Not modelled: the elapsed cap; the naming rule (replaced by fixed payoffs: 1 if
  named, or the worst case 3 at the cap); natives are the explicit value 1.
- Outside the lemma's condition: experiments (1), (2) and (4) use windows and a reset of a fixed number of dates
  (4 and 6), whose per-date probabilities do not tend to zero; the lemma's mesh condition is met only in
  experiment (3), for one value of `p`. Runs that meet the condition for several `p` are in
  `programs/mobile_transfer_mesh_condition.py`.
- Results, by experiment: (1) collision mark 3 with coarse windows: the reset window has 6 dates and total chance
  `1 - varrho`, which tends to 1 as `p` decreases, so the largest per-date probability grows from 0.19 at
  `p = 1/25` to 0.86 at `p = 1/400`; the gains are large (A gains 0.29 to 1.72, with or without the test) and come
  from collisions; this experiment shows the collision charge outside the mesh condition, not the score test.
  (2) No collision premium: without the test A gains 0.050 for every `p` (it does not vanish); with the test A
  gains 0.043, 0.032, 0.016 at `vartheta = 0.1, 0.05, 0.02` (below `vartheta` plus a small term); the honest loss
  from false alarms is at most 5e-4. (3) Collision mark 3, `p = 1/50`, windows and reset whose per-date
  probability is at most `mu` (the mesh): as `mu` goes from 0.04 to 0.005, the largest gains of K and B fall from
  0.091 and 0.071 to 0.030 and 0.010, and A's from 0.080 to 0.034 (below `vartheta = 0.05`). The printed number
  `2 Mc pmax` is a reference value, not the bound of the lemma (which also contains `vartheta`, the
  innocent-alarm term and the other terms of (DR.7)); at `mu = 0.005` K's gain 0.0302 is slightly above it.
  (4) A foreign deviator K can gain from an innocent alarm of A: 0.22 at `vartheta = 0.02`, `p = 1/25`, falling
  to 0.014 at `p = 1/200` (0 without the test). This is the term `2 Pbar Phi` of (DR.7), of order
  `p log(1/zeta)/vartheta^2`, and it vanishes only because `p` is chosen after `zeta` and `vartheta`.

### `programs/mobile_transfer_mesh_condition.py`
- Command: `python3 -I -B code/programs/mobile_transfer_mesh_condition.py` (about 126 s; numpy).
- Statement: Lemma "Mobile transfer" (`ax:mobile-transfer`), Leaf DRYING, under its mesh condition: the mesh
  `pbar` bounds every pulse of the A- and B-windows and every reset attempt, and is chosen after `p`; and the
  score test of the carrier of v with threshold `vartheta`.
- Modelled: u an (HC) edge (`kappa = 1/2`), v a (CC) edge with carrier A (`cbar = 1/2`), `G = (1/2,1/2,1/2)`,
  `w_R = 1/12`, all marks in [0, 1] (`Pbar = 1`); collisions and c-context monos pay (1,1,1). The calendar of
  the lemma (trial, reset, B-window, A-window, launch) with windows split into pulses of at most `pbar` and a
  reset of total crossing chance `1 - varrho` whose attempts are all at most `pbar` (its number of dates grows
  as `pbar` and `p` fall); the launch sprinkle `p_c` equals the mesh. The best value of each deviator at the
  first trial in floating point (upper envelopes of lines, a least fixed point by bisection, and value
  iteration over the score levels for A with the test).
- Not modelled: the trial cap, the elapsed cap and the naming at a cap (the program is uncut); natives are
  replaced by the bounds `m(u) <= G`, `m(v) <= T = G` that the lemma assumes.
- Result: (a) under the mesh condition (`mesh = p/4` with `p = 0.02` to `0.0025`, and `p = 0.01` with
  `mesh = 0.01` to `0.0004`) the gains of the two untested players B and K are 0.382 and 0.400 times the mesh in
  every run (for example 0.00191 and 0.00200 at mesh 0.005, 0.00015 and 0.00016 at mesh 0.0004); (b) with the
  score test the tested carrier A gains 0.040 to 0.044 at `vartheta = 0.05`, and 0.110, 0.073, 0.042, 0.023,
  0.011 as `vartheta` falls from 0.2 to 0.0125 (always below `vartheta`); (c) without the test A gains 0.150 in
  every run, whatever `p` and the mesh; (d) with a coarse reset of fixed length (attempts up to 0.9, outside the
  mesh condition) A gains about 0.41 (0.40 with the test) and B about 0.36 for every `p` from 0.02 to 0.0025: the
  gains do not fall. The program asserts these four points. This is a test on one instance, not a proof.

## Total run time

All programs one after the other: about 8 minutes (484 s).

## Not included

The text contains further programs (for example the two-venue palette of Lemma `ax:physical-palette`, the
receiver palette of Lemma `ax:dry-receiver-palette`, the programs of Lemma `ax:dry-constant-controller` and the
fast stationary program of Lemma `ax:fast`) for which no test here runs within five minutes or none was written;
the identities they use are among those above where stated.
