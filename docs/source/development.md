# Development

Notes for contributors on the code layout, dependencies and releases. The working rules for
changes (branches, pull requests, tests, principles) are in `CLAUDE.md` at the repository root.

## Layout

### `prodigy/language` — the language

Parsers, AST, type checker and compiler. The package was called `prodigy/pgcl` until v0.7.0 (#446); the old
name was removed without forwarding.

- `ppy_grammar.py` (the Lark grammar and reserved words), `ppy_parser.py` (the AST from a parse tree, sugar,
  declarations), `ppy_errors.py` (syntax errors with line, column and hints), `ppy_printer.py`: the `.ppy`
  syntax (`language.md`).
- `parser.py`: `parse_program`, the entry point that reads a `.ppy` program (the `.pgcl` syntax and its
  parser, taken over from probably, were removed in v0.6.0, #433; see `prodigy/language/NOTICE`).
- `check/`: the type checker, one handler per node class (`expressions.py`, `instructions.py`); `checks.py`, `operations.py`: further checks and AST
  operations.
- `scope.py`: block scope, lowered to assignments and marginalisation.
- `positions.py`: source positions for messages and the editor.
- `fragments.py`: named fragments of the language (the template calculus, loop-free bodies, programs without
  `observe`) and the first construct of a program part outside one, with its position.

### `prodigy/distribution` — distributions and engines

- `distribution.py`: the `Distribution` interface (representation-neutral) and
  `CommonDistributionsFactory`; `values.py`, `errors.py`, `terms.py` hold its value types and errors.
- `gf/`: the logic on generating functions, the abstract `GeneratingFunction`, in layers (`hooks.py` the engine
  hooks, `base.py`, `filtering.py`, `updating.py`, `weighting.py`, `generating_function.py`): case splits, filters,
  marginals, state-dependent probabilities (`weighted`), the iteration contract; `state_parts.py` (beside
  `distribution.py`) is the case split over the values of program variables;
  `sampling.py` is the table of the distributions of the language (their generating functions and the
  ranges of their parameters), from which the factories and `iid` build them on every engine.
- Engines: SymPy (`gf/sympy/engine.py`, `SympyGF`, the default; beside it `expressions.py`, `terms.py` the
  iteration over terms, `settings.py`), GiNaC via the bindings (`gf/ginac/engine.py`,
  `GinacGF`); each engine class is also its factory and holds only the CAS hooks of `gf/hooks.py`. SymEngine was
  removed in v0.6.0 (#416). The package was called `pgf/` until v0.7.0 (#572); the old package, the old paths
  `fast_generating_function.py`, `equality.py`, … and the old class names (`PGF`, `SympyPGF`, `GinacPGF`, `FPS`,
  `ProdigyPGF`, `GeneratingFunctionSettings`) were removed without forwarding.
- Proof rules on closed forms, in `gf/rules/`: `finite_measure.py`, `product_form.py`, `coefficient_signs.py`,
  `series_transforms.py` (monomial substitution, shift), `dominant_pole.py` (univariate rational
  functions with a unique dominant simple pole, Arb bounds), `convergence.py` (convergence at 1),
  `linear_guards.py` (linear forms and guards), `hadamard.py` (the Hadamard product of rational
  functions), `value_at_one.py`
  (the value of a closed form at 1), `obligations.py` (the proof obligations of the loop rules: `decide_nonneg`,
  `decide_finite_mass`, `leq`, each one chain of the rules below, #552; `leq` is also `<=` on distributions), `positivity/` (the positivity rules on
  rational functions, one of them the candidate filter of the synthesis), `exp_polynomial.py` and `log_polynomial.py`
  (#323), `unit_polydisc.py` (convergence on the open unit polydisc, #276), ….
- `prodigy/distribution` and `prodigy/language` import nothing from `prodigy/analysis`
  (`tests/test_layering.py`).

### `prodigy/analysis` — the forward analysis

- The vocabulary layer imports nothing above it (`architecture.md`): `loops/api.py` (`Bound`, the
  strategy API and registry, `LoopDecision`), `values.py` (values, intervals and coefficient tables
  of a result), `context.py` (`AnalysisContext`, and the `Frame` and `ProgramState` that every handler receives).
- `analyzer.py` dispatches instructions to the `handle` functions of `instructionhandler/`.
- `session.py`: `AnalysisSession`, one decision per loop; it runs an analysis
  (`compute_discrete_distribution`, `AnalysisSession.run`). `decisions.py` holds the decision providers
  (terminal, fixed), `loop_records.py` the loops of the program and what each produced,
  `output_capture.py` the capture of the printed output (also of native code).
- `loop_strategies.py`: the strategy registry for the front ends. The registry is `loops/registry.py`
  (with `strategies_for(goal)`), the vocabulary `loops/api.py` (`LoopStrategy`, `Delivers`, …). The built-in
  strategies are defined in `loops/` (`iteration.py`, `exploration.py`, `invariants/program_equivalence.py`,
  `invariants/exact/strategies.py`, `invariants/bounds/strategies.py`, `ai.py`, `auto.py`), registered by
  `loops/builtin.py` and appear in the CLI menu, `prodigy analyze --loop` and the GUI automatically; the while
  handler only runs the chosen one. A result is exact or a bound only if one of the proof rules in `loops/rules/`
  (`lower_bound_by_iteration`, `lower_bound_by_finite_subinvariant`, `upper_bound_by_superinvariant` with its
  second-order variant, on the operators of `rules/operators.py`) proves it
  (`docs/source/loop-rules.md`). A strategy (`LoopStrategy`) is a candidate generator, a rule, a stopping policy and
  a presentation; the strategy names of v0.6 are unknown names. The strategies report through
  `AnalysisContext.report` and never print.
- `checks.py`: the checks before a run (type check, refuted sampling PGFs).
- `result.py`: the JSON result `prodigy/analysis-result@1`, assembled from what the session recorded.
- `conditioning.py`: when an upper bound stays one if it is conditioned on the observations, with the proof.
- `upper_track.py`: a loop's proven upper bound (the sandwich's occupation superinvariant), carried through
  the rest of the program; it tightens the upper ends of coefficients and queries (#451).
- `equivalence/`: the compare mode of two programs and its three-valued verdict; the second-order check it runs is
  `loops/invariants/second_order.py`.
- `loops/invariants/exact/`: occupation invariants, their synthesis and the pair of rules on a fixed point (the positivity rules and the obligations they
  decide are in `distribution/gf/rules/`).
- `loops/invariants/bounds/`: finite occupation subinvariants and the linear program search
  (`check-finite-occupation-subinvariant`, `linear-program-search`),
  with the semantics of the fragment of the exact template calculus (`fragment.py`).
- `ai_candidates.py`: invariant candidates from a language model (`ask-language-model-for-superinvariant`,
  `ask-language-model-for-subinvariant`).
- `nested_inference/`: `dist` values, `infer`, `sample` (`language-design.md`): sites and their encoding,
  functions, `Pr[d …]`/`Ex[d]`, loops, the values in the result.
- `trace.py`: the step trace (`prodigy analyze --steps`, the GUI's analysis timeline).

### `prodigy/web` — the GUI

A Flask app (`gui.md`). Each analysis runs in its own process (`jobs.py`); analyses and checks
share `--max-jobs`, background jobs (joint grids, suggestions) have `--max-background-jobs`. The
frontend is plain ES modules without a build step. CodeMirror and KaTeX are vendored under
`static/vendor` and rebuilt via `prodigy/web/frontend`. Shared components are in
`static/app/components`: every KaTeX formula goes through `formula-box.js` (bounded size), every
animation through `motion.js`, and states and numbers are written by `format.js`. `static/app/main.js`
only boots the window; the app's modules share `app-state.js` (the state, the editors) and are split by
concern: `checking.js`, `panels.js` (inspector, setup panel, annotations), `compare-mode.js` (the modes
and program B), `result-panel.js` and `run.js` (jobs); no module imports `main.js`, the entry point.
The page loads scripts and styles from `/assets/<token>/…` (`assets.py`): the token changes with the
version and with any file under `static`, so an upgrade or an edit gives every module a new URL. Modules
therefore import each other with relative paths only (`tests/web/test_assets.py`).

### Examples and tests

- `pgfexamples/`: example programs in `.ppy`, also the GUI's library and test inputs; the wheel
  contains them as `prodigy/pgfexamples`. The programs are sorted by family (`geometric/`,
  `random_walk/`, …), and each has a sidecar `<name>.toml` (the example catalog, `examples.md`); tests
  name examples by id through `tests/examples/catalog.py`, never by path. A new example gets a sidecar (`python -m prodigy.examples check` validates it).
- `make golden` compares the results of a change with `main` on the example catalog (in the
  background; `examples.md`). The reference outputs are cached per commit in the main checkout,
  shared by all worktrees, so a second run against the same `main` runs only the tree; the default skips the cases near the limit and lists
  them in the report. Changes that may change results or timing (engines, strategies, proof rules,
  the analysis, a new backend) run `make golden FULL=1`; renames and refactorings that promise no
  change (the v0.7.0 refactoring PRs among them) use the default. The report goes into the PR; a change of the examples themselves runs it with
  `--ref-cases`. The CI runs a sample of about 150 cases with the benchmark set on every PR
  (report only, outputs and times) and the full comparison against the last release every week
  (`examples.md`); the benchmark set and its time regressions are in `testing.md`.
- Tests marked `slow` (over about 10 s on the CI) run on Python 3.14 in every CI run and weekly on
  3.11; `make test-fast` skips them (`testing.md`).

## Dependencies

- Change `pyproject.toml`, run `uv lock`, commit both files.
- The GiNaC engine comes from `prodigy-ppl-ginac` (module `prodigy_ginac`, wheels with GiNaC
  bundled). A marker installs it only where wheels exist, and the extra `ginac` installs it
  everywhere, so the engine is imported lazily (`ForwardAnalysisConfig.factory`). After a new
  release of the bindings, `uv lock --upgrade-package prodigy-ppl-ginac` moves the lock to it
  (raise the minimum version in `pyproject.toml` too if Prodigy needs the release);
  `--refresh-package` only refreshes the index and keeps a locked version that still satisfies
  the bound.
- Dependabot opens monthly PRs in two groups; the group `linters` (pylint, astroid, mypy) usually
  needs code changes and is handled on its own.

## Releases

- A tag `v<version>` runs `.github/workflows/release.yml`: PyPI `prodigy-ppl`, the image
  `ghcr.io/lklinke/prodigy` from `Dockerfile`, and a GitHub release.
- The version comes from the latest tag `v*` (hatch-vcs); there is no version to bump and no
  relock. The Docker builds have no `.git` and get the version as build argument
  `PRODIGY_VERSION`.
- The trusted publisher on PyPI depends on the workflow file name and the environment `release`.
- `Dockerfile.artifact` builds the full environment for artifacts (GiNaC, sources, `load_env.sh`).
- Milestones are releases: a release closes its milestone; open issues move to the next release
  or back to the backlog (no milestone).
