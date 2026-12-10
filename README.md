# From Zigzag Walks to Quantum Dynamics

A derivation of quantum mechanics, and of the first tools of quantum field theory, from random walks
that are local in spacetime and run on real numbers. Work in progress.

## The idea in one paragraph

A walker moves at the speed *c* along a line that serves as its clock. What flips at random is whether
its time runs forward or backward. Its two counters are ordinary probabilities. Read with time as the
clock, the flip becomes a quarter-turn of the pair of counters, and that quarter-turn is the *i* of the
Dirac equation: nothing imaginary is put in by hand. Mass is the rate of the flips. The same construction
is then carried to three space dimensions on eight real counters, to the electromagnetic field, to two
walkers and Bell's inequality, and to the vacuum. The eight are two rows of four: four counters for time
running forward and four for time running backward. A boost moves an amount along a row and never changes
the time sense; the flip moves it from one row to the other.

## Where to start

Read in this order. Each one stands on its own.

| If you have | Read |
|---|---|
| ten minutes | `notes/walk_to_dirac_propagator_1plus1.pdf`: seven pages, one space dimension, from the walk to the Dirac propagator. Every step is on real counters, with the usual formula quoted beside it |
| ten minutes, in the usual notation | `notes/walk_to_dirac_propagator_1plus1_usual_symbols.pdf`: six pages, the same note with its last part written with *i*, as physicists usually read it |
| an hour | `go_and_come_back_sums_casimir_2026_11_30.pdf`: the companion document, "Go-and-come-back sums: Euler–Maclaurin, zeta and the Casimir energy". The walk applied to one problem from start to finish: the Casimir energy between two walls. Start at Part 2, which restates the walk it needs |
| an afternoon | `diffusion_and_telegraph_v62.md`: the main document, in six parts (version 62, 9 December 2026) |

## What the companion document covers

It takes one problem from the walk's equation to a number that is measured.

- **Part 1.** A formula for a sum with a number of terms that is not whole: go far out, jump, come back.
  The Euler–Maclaurin formula and the zeta function at negative whole numbers come out of it.
- **Part 2.** The walk between two walls. The walk and its two counters; the wall as a certain flip, for
  the walker and for light; the table of one tick written out; all the ways back to the start; the force
  on a wall as a sum over bounces; the energy −π/24L, by returns and by the patterns that fit. Then where
  Part 1 appears in it: the small-step limit, the sum up to the gap, and zeta as its Taylor coefficients.
- **Part 3.** A flip rate in the gap and three dimensions, in short. Real plates in full: Lifshitz's
  formula with the reflection derived from the plates' own walkers.

It ends with what is put in and what is not shown.

## What the main document covers

- **Part I.** The Schrödinger equation from a diffusing particle (Nelson's route), every step written out.
- **Part II.** The Klein–Gordon equation from the same walk taken in spacetime.
- **Part III.** The Dirac equation in one space dimension from a walk whose time sense flips at a real rate;
  its kernels and propagators as sums over zigzag paths; what a measurement is in the walk.
- **Part IV.** Three space dimensions: the Dirac equation on eight real counters, spin, and the propagators,
  including Feynman's rule. The counters are named by time sense and by the boost that brings each one in
  (IV.5a). One thing is put in: the flip sends the forward counter to a counter that no boost makes out of
  it. The walker at rest, in its two ways, is then a result.
- **Part V.** The electromagnetic field as a turn of the counters.
- **Part VI.** Two and many walkers: exclusion, Bell's inequality (the value 2√2, and which of Bell's
  assumptions the walk does not satisfy), the vacuum and its energy, vacuum polarization in one space
  dimension.

## Where it stands

- It is a reformulation. It rederives known equations and does not yet predict a new number.
- It has not been peer reviewed.
- It was written with publicly available AI models, in their consumer versions, with no special access.
  Results that cite a script are checked by that script.
- The inputs it assumes are listed in one table near the end of the main document
  ("What is put in, and where"), followed by the open questions. The companion document has its own
  list in its section 15.
- Not done: the interacting theory in three space dimensions. Vacuum polarization is worked out in one
  space dimension only. References are still being completed.
- One point is open between the two documents. With the walk's tick kept, the main document (VI.4) and
  the companion document (its section 9) weigh closed walks differently. They agree for a small tick.
  Both now say so: the main document in VI.4, the companion document in its section 15.

## What is new in version 62 (9 December 2026)

- **The eight counters have new names** (IV.5a, rewritten): forward in time *f*₀, *f*ₓ, *f*ᵧ, *f*ₓᵧ and
  backward in time *b*₀, *b*ₓ, *b*ᵧ, *b*ₓᵧ. The subscript is the boost that brings the counter in from the
  starting one. The eight lines, the tick (IV.5c) and the walk as signed paths (IV.5d) are written in these
  names.
- **The input of Part IV is restated.** Before: "the walker can rest". Now: the flip sends the forward
  counter to a counter that no boost makes out of it. Rest follows from it.
- **No equation of the earlier version changes.** The earlier form, two sets of four counters *u* and *v*
  with the flip inside each set, is the same system; the link between the two forms is IV.5a (13). The
  sections that work with *u* and *v* are kept.
- Numbers that count signed paths depend on the counters the paths are counted in. Those of IV.5d were
  computed again in the new names; the values of version 61 are given in its closing paragraph.

## Checked in Lean

`lean_walk_core/` holds 791 statements taken from the two documents, each proved in Lean 4 with Mathlib.
`lean_walk_core/README.md` says what a reader checks, `docs/map.md` lists each statement with its place
in the documents, and `docs/definitions_ledger.md` lists every definition and how it is tied to the walk.

- Each of the 791 rests only on Lean's three standard axioms. There is no `sorry`.
- Lean's comparator accepts the proofs against the statements. It was run without its sandbox.
- A Lean proof shows that a statement follows from the definitions. Whether the statement is the one the
  text makes, and whether a definition is the right one, are the questions an audit should ask;
  `docs/definitions_ledger.md` is written for that.
- Most statements are identities of small matrices, limits and sums. The package does not contain a
  proof of "quantum mechanics from the walk" as one theorem.

To rebuild: install Lean with `elan`, then in `lean_walk_core/` run `lake exe cache get` and
`lake build WalkCore WalkStatements`. It needs about 11 GB of disk and access to `cache.mathlib.org`.

## The checks

`scripts/` and its subfolders hold 212 scripts. 206 are cited by name in the two documents. Six more
are kept: five that an earlier version of one of the documents cited, and
`scripts/casimir_doc/check_section_7_walk_along_x.py`, the check of its section 7. Each one checks the
statements made at the place where it is cited.

```
python3 run_all_checks.py          # one at a time
python3 run_all_checks.py -j 2     # two at a time
```

It needs Python 3 with numpy, scipy, sympy, mpmath and matplotlib (tested with Python 3.13, numpy 2.5,
scipy 1.18, sympy 1.14, mpmath 1.3, matplotlib 3.11). Each script runs in its own process, from inside its own folder. A script is clean
when it exits with code 0 and prints no line starting with `FAIL`. A report is written to
`CHECK_REPORT.md`. `run_all_checks.py` now runs the subfolders too. The largest script, `feynman_bottom_row.py`, needs 5.5 GB of memory at its peak. With 8 GB, run at
most two at a time: at three it was stopped for lack of memory.

The last full run, on 10 December 2026, from a copy of this repository: **212 scripts, 212 clean,
1461 PASS lines, 0 FAIL lines.** Ten of the clean scripts print numbers or figures without PASS lines.
The whole run takes about ten minutes at two at a time. Its report is in `CHECK_REPORT.md`.

What a check is, and is not:

- Algebraic identities are checked symbolically or to rounding error.
- Comparisons of a lattice walk with a continuum formula are checked to a tolerance stated in the script,
  usually between one part in a hundred and one part in ten thousand. They are not exact.
- A few scripts print numbers or draw a figure without a pass line. `run_all_checks.py` counts them
  separately.
- A passing script shows that the computation it contains is right. Whether that computation is the one
  the text claims is a separate question, and it is the one an audit should ask.

Four scripts in `notes/` check the note: `walk_to_propagator_page_checks.py` (its formulas, in both versions: 25 checks,
the steps on four real counters each against the usual complex form), `note_figures_three_walks_and_lattice_sum.py`
(what its two figures show; with `--write` it redraws them), `walk_lines_against_ord_mann_eq6.py` (its equations against
those of Ord and Mann, 2003) and `real_corners_against_feynmans_i.py` (its real corner weights against Feynman's imaginary one).

## For an automated audit

This repository is meant to be gone through by a model that can run code. A suggested instruction:

> Read the main document and the companion document. For each statement that cites a script, run the
> script and judge whether what the script checks is what the text claims. Report: (1) scripts that fail;
> (2) scripts that pass but do not test the claim made in the text; (3) steps in the text that have no
> check behind them; (4) results that are already known under another name, with the reference.

Errors found are welcome. Please open an issue.

## License

See `LICENSE`: the text is under CC BY 4.0 and the code under the MIT terms given there.

© 2026 kimav80132
