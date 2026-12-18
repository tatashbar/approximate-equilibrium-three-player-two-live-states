# Approximate Nash Equilibrium Without Observable Mixing: An Existence Theorem for Binary Three-Player Games with Two Live States

Tohid Atashbar. Version v1.3, 13 December 2026. Not yet peer reviewed.

**Revised version.** Version 1.3 is revised in a separate paper, *How Long Does Approximate
Equilibrium Take? Polynomial Horizons and Sharp Memory Separations in Recursive Stochastic Games*
(https://doi.org/10.5281/zenodo.25183884; text and programs at
https://github.com/tatashbar/polynomial-horizons-memory-separations-recursive-games). The text and
programs of version 1.3 remain here unchanged. Neither version has yet been peer reviewed.

**What is revised.** The revised paper moves from existence to two quantities: how long the horizon
must be and how much memory an approximate equilibrium needs. For the class of version 1.3 it bounds
the horizon and the number of modes of a finite public controller by a polynomial in 1/epsilon and
1/kappa, where epsilon is the tolerance and kappa the least positive transition probability; the
constants and the exponent are not computed. In one fixed deterministic game of the class, the least
horizon is of order epsilon^-3 for unrestricted play, attained with one bit that records actual
action history, and of order epsilon^-4 for fresh draws that depend only on the date and the state.
A family of games with k live states, outside the class when k is at least 3, gives the exponents
k+1 and 2^k. These orders are proved for the constructed games only. The paper also relates the
results to earlier work.

**Why.** The existence theorem of version 1.3 (Theorem 1) is contained in a broader theorem. On 12
December 2026, before version 1.3 appeared, Yannik Ole Schiffner made public a Lean 4 formalization
of a proof that every finite stochastic game with public states and realized actions has a uniform
equilibrium payoff from every initial state (doi:10.5281/zenodo.25130585). The existence statement
does not bound the horizon or the memory; the revised paper studies these two quantities in the
two-live-state class. The proof of version 1.3 was developed independently; this is not a claim of
earlier release.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25175665 (all versions). Version 1.3: https://doi.org/10.5281/zenodo.25175666 .

## What this is

A text in the theory of stochastic games (`paper/binary_three_player_two_live.pdf`, with its LaTeX source
`paper/binary_three_player_two_live.tex`) and programs that recompute displayed identities of the text and test
some of its strategy profiles on small explicit games, with their saved outputs.

- `paper/`: the text and its source (one file).
- `code/`: Python programs and `code/README.md`, which describes every program, the statement it corresponds to
  and what it does and does not show.
- `code/outputs/`: the saved output of each program.

## The question

A recursive stochastic game pays nothing until it is absorbed and then pays a fixed terminal vector for ever; if
it is never absorbed, it pays zero. Does every such game with three players have a uniform approximate Nash
equilibrium when the players observe only the realized actions and the state, and not the probabilities with
which the others mixed? For three players and one nonabsorbing ("live") state the answer is yes (Solan, 1999).
For two players it is yes with any number of live states (Vieille, 2000). This text treats three players and
two live states.

## Result and its status

Theorem 1. Every three-player recursive stochastic game with two live states, exactly two actions for each
player at each live state, nonnegative terminal rewards and arbitrary transition probabilities has, for every
positive tolerance and each initial live state, a uniform approximate Nash equilibrium in independently
randomized behavioral strategies. Only realized actions and states are observed; no public correlation device
and no observation of mixed actions is used.

Status: a written proof, given in full in the text. Sections 1 to 6 reduce the theorem to one lemma on
"thin" comparison games (the selector lemma, stated in Section 6.2): a hypothetical gap in regret gives a smooth
barrier function, a common minimum of the barrier at the two states, and, by an index argument, one full dry
component at each state; a dry square is handled directly, and vertices and edges are handled by the selector
lemma. Appendices A to H prove the selector lemma: a fixed-point construction with a continuous selection, a tree
of eight cases, and for each case an explicit strategy profile with its honest payoff and a bound on every
unilateral gain. The proof is long (the text has 97 pages, most of them the appendices). It has been read in full
twice in AI-assisted checks, but by no one outside this work; until it has been, Theorem 1 should be read as a
result with a complete written proof that awaits outside verification. It has not yet been peer reviewed.

## What is known and is used as such

Solan (1999), three-player absorbing games: used for the one-live-state games that appear in the reduction and
for the splice at first entry into the other state. The index theory of Nash components (Gul, Pearce and
Stacchetti, 1993; Ritzberger, 1994; Govindan and Wilson, 1997): used for the uniqueness of the dry component.
Kuhn's theorem, Kakutani's fixed-point theorem and standard martingale inequalities are used in the appendix.
Related results that do not cover the theorem: Solan (2000) and Vieille (2000) for two players; Flesch,
Thuijsman and Vrieze (1997) on the failure of stationary equilibria; Solan and Vieille (2025) on positive
recursive absorbing games with one live state; Neyman (2026), whose lim-average result assumes observable mixed
actions.

## Limits

- Exactly two actions for each player at each live state, exactly two live states, three players, nonnegative
  terminal rewards, recursive payoffs (no reward before absorption). No claim is made for larger action sets,
  more live states, more players, signed rewards or rewards at live states.
- The equilibria are approximate and history dependent; nothing is claimed about exact or stationary equilibria.
- The proof is not constructive in the tolerance: it argues by contradiction from a regret gap.
- The programs are not part of the proof. They recompute identities exactly and test some strategy profiles on
  chosen small games; a passed test is consistent with a lemma and does not prove it.
- The checks of the proof were AI-assisted and share the limits of such checking. The results have not yet been
  peer reviewed.

## How to check

The proofs are in the text. For the programs, run every command from the repository root on Python 3.11 with
sympy and numpy; `code/README.md` gives the command, run time, the statement concerned and the result of each
program. The saved outputs are in `code/outputs/`, with LF line endings; on Windows compare with
`diff --strip-trailing-cr`. All programs together take about eight minutes.

- Section 3 (layers): `python3 -I -B code/layers/layer_reduction_random_games.py`.
- Identities of the main text and the appendix: the ten programs in `code/identities/`, for example
  `python3 -I -B code/identities/selector_algebra.py`.
- Strategy profiles of the appendix on explicit games, with exact or numerical best responses: the eight programs
  in `code/programs/`, for example `python3 -I -B code/programs/strict_cycle_best_response.py`.

To build the text, run `pdflatex binary_three_player_two_live.tex` three times in `paper/`. The reference list is
written out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.2 (OpenAI)
and Claude Fable 5.2 (Anthropic), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance.
The author chose the problem, directed the work at each stage, decided which results to pursue and set the
standards of verification. Under that direction the theorem, the strategy of its proof, the constructions of the
appendices and the first version of the text and programs were obtained with Astra 6.2. Claude Fable 5.2 carried
out separate checks of the proofs, reran and extended the programs and made the
corrections that came out of the checks: definitions before first use; proofs written out in full where the
first version gave them in outline; one statement of the lemma on thin comparison games and one notation for its
proof; conditions and error terms that the checks found missing; and corrected and added citations. The author
has read the statements of the results and followed the overall structure of the proofs, but has not checked
every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable
5.2, which checked the arguments separately and corrected them where needed. The author is responsible
for the content and for any errors. The results have not yet been peer reviewed.

## Licence

Text, saved outputs and documentation: CC BY 4.0. Programs: MIT License. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
