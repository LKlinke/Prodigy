# The example catalog

`pgfexamples/` holds the example programs: the GUI's library, the inputs of many tests, the simulator comparison,
the benchmark set and the golden comparison. The **catalog** says, for every program, what it is and how each of
these uses runs it, in one place: a TOML **sidecar** next to the program. Tests, the GUI and the tools read the
catalog through `prodigy.examples`; none of them names a path into the folder, so a file can move without touching
them (#561).

## Programs, uses and companions

- A **program** `<family>/<id>.ppy` has a sidecar `<id>.toml` next to it. The id is the file name, unique in the
  catalog, so it does not depend on the folder. The families are folders by subject: `geometric`, `random_walk`,
  `dice`, `coins`, `games`, `bayes`, `protocols`, `control_flow` and `hard_distributions` (with its classes
  `algebraic`, `d_finite`, `non_d_finite` below it).
- A **use** is one way to run it: a task (inference, equivalence, …), the loop decisions, the input distribution, the
  second program or the invariants. A program has one table per use under `uses`; the use's id is
  `<program id>/<use name>`, which is also the example id of the GUI (`geometric/equivalence`).
- A **companion** is a `.ppy` that a use refers to, named after a program and its role: `<id>.invariant.ppy` (or
  `<id>.invariant1.ppy`, `<id>.invariant2.ppy`, one per loop, in the order the analysis asks for them),
  `<id>.template.ppy` (an invariant with parameters) or `<id>.other.ppy` (the second program of a loop-free
  equivalence). A companion has no sidecar; one shared by two programs is named after the first.

A program with two uses (an equivalence check and a bound, say) is one file with two use tables, not two copies.
`tests/examples/test_catalog.py` checks that every `.ppy` belongs to the catalog once, that no two files contain the
same program (up to comments, layout and the names of variables; an intended variant is declared with
`variant_of`), that files are named as above, and that the tags computed from the text agree with it. The programs
have no first-line commands: how a program is run is in its sidecar (`python -m prodigy.examples show ID` prints
the command lines).

## The sidecar

```toml
# The catalog entry of the program next to it (docs/source/examples.md).
schema = 1
id = "geometric"
title = "Geometric"
tags = ["loopy"]
golden = true
provenance = [{ source = "epsum", name = "prodigy/geo", relation = "variant", difference = "start x = 1, rest 0" }]

[uses.equivalence]
task = "equivalence"
other = "geometric.invariant.ppy"
invariants = ["geometric.invariant.ppy"]
suites = ["gui"]
```

Program keys:

| key | values | meaning |
|---|---|---|
| `schema` | `1` | the version of this schema |
| `id` | name | unique in the catalog; tests and the GUI refer to it |
| `title`, `summary` | text | shown in the GUI; the title defaults to the file name |
| `tags` | `loopy`, `loop_free`, `conditioning`, `parameters` (computed from the text and checked), `nested`, `hard_distribution`, `algebraic`, `d_finite`, `non_d_finite`, `functions`, `independence`, `lower_bound` | for queries and the docs |
| `licence` | SPDX name | default: the repository's (Apache-2.0) |
| `provenance` | list of `{source, name, relation, difference}` | where the program also appears; `source` is `prodigy`, `epsum`, `diabolo`, `polar`, `psi` or `literature`, `relation` is `original`, `identical`, `renamed` or `variant`. Only names: no program is copied from a source without a licence (#560) |
| `variant_of` | `{program, difference}` | an intended variant of another program of the catalog |
| `golden` | bool | in the loop sets of `make golden`; every program with a loop |
| `simulator` | `{skip, slow, unroll}` | how `tests/simulation/test_examples.py` compares it with the simulator: the reason it is not compared, the seconds if it is slow (only nightly then), a smaller unrolling depth |

Use keys:

| key | values | meaning |
|---|---|---|
| `task` | `inference`, `equivalence`, `parameter_synthesis`, `invariant_synthesis`, `bounds`, `independence` | what is computed; gives the CLI command (`main`, `check_equality`, `invariant_synthesis`, `linear_program_search`) |
| `decisions` | `{"<loop>" = decision}` | the loop decisions, as `AnalysisSession` takes them; `"*"` for every loop |
| `input` | expression | the input distribution |
| `other` | path | the second program (equivalence, parameter synthesis) |
| `invariants` | paths | one invariant per loop, in the order the analysis asks for them |
| `template` | expression | the invariant template of `invariant_synthesis` |
| `engines` | `sympy`, `ginac` | default both |
| `expect` | `{engine = outcome}` | the outcome **recorded on `main`**: `exact`, `lower`, `upper`, `unknown`, `equivalent`, `not_equivalent`, `error`, `timeout`, `needs_decision`, `not_implemented` |
| `known_issue` | text | the use is not run by the tests, with the reason; the GUI marks it |
| `suites` | `gui`, `golden`, `bench` | where the use is listed |
| `gui` | `{category, title}` | the GUI's category and title, if not the derived ones |
| `tags`, `slow`, `time_limit`, `expect_values` | | tags of the use, the `slow` marker, seconds per process, expected query values |

`expect` is a hint, not a proven target: it is what the analysis gave on `main` with that engine (recorded for
every use, from the setup the GUI suggests for it, in the golden set `cases`; `timeout` is the hard limit of that
run). A different
outcome is worth a look, not a refutation; an outcome may get stronger (`unknown` to `exact`), not weaker.
`make golden` lists every unmet expectation.

`python -m prodigy.examples check` reports every unknown key or value and every missing file; the catalog test fails
on any.

## Using the catalog

```sh
python -m prodigy.examples list --task equivalence     # the uses, with their files
python -m prodigy.examples show geometric              # a program, its uses and their command lines
python -m prodigy.examples check                       # schema and references
```

In Python, `Catalog.load(root)` reads a folder: `program(id)`, `use(id)`, `uses(task=, suite=, tag=, engine=)` and
`files()`. Tests use the helpers of `tests/examples/catalog.py`: `example(id)` (the file), `example_source(id)`,
`use(id)`, `uses(…)`, `in_category(…)` (the uses of a GUI category) and `all_files()`. A test that needs a group of
examples selects it by a query or a category, never by a folder.

`prodigy.examples` imports only the standard library and `prodigy.language`; `prodigy.language`,
`prodigy.distribution`, `prodigy.analysis` and the simulator never import it: the examples are data about Prodigy,
not input to its decisions (`tests/test_layering.py`).

### A folder without sidecars

`prodigy web --examples DIR` also takes a folder of one's own without sidecars. It is read by the rules the
examples followed before the catalog: the first line says how a program is run (`# check_equality prog.ppy
invariants/prog_invariant.ppy`, `# main prog.ppy "x"`, `# skip` for a known issue), `invariants/<name>_invariant.ppy`
(`…_invariant1.ppy`, `…2.ppy` per loop) and `<name>2.ppy` (the second program of a loop-free equivalence) are
companions, and the category is the folder (`prodigy.examples.legacy`).

## `make golden`

The golden comparison runs the same cases on a reference commit and on the working tree and compares the outputs
byte for byte after masking times. It is the comparison of #557 and #558 as a tool; rule changes use it to show that
results changed only where intended.

```sh
make golden                       # against origin/main, in the background, without the cases near the limit
make golden FULL=1                # every case (results or timing may change: engine, strategies, proof rules)
make golden GOLDEN=quick          # the suggestions and the library pairs on SymPy, about two minutes
make golden GOLDEN=ci             # the sample of the CI: about 150 cases of every set, both engines
make golden GOLDEN=bench          # the benchmark set, with its times
make golden-status                # progress
make golden-report                # compare what is finished: build/golden/report.md
make golden-rerun                 # every differing case again, alone, twice
make golden REF=7770f62 ARGS="--tree efbfaa4"   # two commits instead of the working tree
```

The sets, on both engines:

| set | cases |
|---|---|
| `auto`, `rational_function_enumeration`, `linear_program_search`, `iterate_threshold`, `explore_occupation_times` | every program with `golden = true` (72) under `auto`, `rational_function_enumeration:time_limit=8`, `linear_program_search`, `iterate:threshold=0.9,iterations=40` and `explore_occupation_times:iterations=12` for every loop; steps recorded, `Pr[true]` watched (the sets were named `evt_synthesis`, `evt_sandwich`, `mass_threshold` and `evt_iterate` before v0.7.0; `benchmarks/renames/572-pr5-cases.json` pairs them for `--ref-cases`) |
| `cases` | `check_occupation_invariant` and `check_finite_occupation_subinvariant` with right and wrong candidates, `iterate` and the exploration mode on a small program, and the setup the GUI suggests for every library example (23 + 131) |
| `compare` | the library pairs of `tests/analysis/equivalence/test_compare.py` through `compare` (30) |
| `leq` | the `<=` corpus (46 pairs of generating functions) and `upper_bound_by_superinvariant` (kind `superinvariant`, `park` before v0.7.0) on a geometric loop with 24 candidates |
| `ai` | the two language-model strategies with a fake provider: the seven scenarios of `tests/analysis/test_ai_candidates.py`, compared on the result, every prompt and every progress record |
| `bench` | the benchmark set (15, `BENCH`; the uses list the suite `bench`): iterated loops, loop-free programs, invariant checks and coefficient tables, run as `prodigy analyze --json` (no steps, no watches); the report adds its times ([testing.md](testing.md)) |

How it runs (`benchmarks/golden.py`, `golden_cases.py`, `golden_runner.py`):

- The case list is computed once, in the working tree, with the program texts, so both sides run the same input and
  only the code under `prodigy/` differs; a moved or renamed example does not show up as a difference.
- `--ref-cases` (`make golden ARGS="--ref-cases --rename FILE"`) is for a change of the examples themselves: the
  reference builds its cases from its own catalog and texts too, and a case whose input differs runs each side's
  own. Cases are paired by set, engine and name, and `--rename` (JSON, old use id or case name → new one) pairs the
  cases of a use that moved to another program or of a renamed case; a file `{"sets": {…}, "names": {…}}` renames
  sets too (`benchmarks/renames/572-pr5-cases.json`). The report lists the cases that ran their own text and the reference cases
  without a partner (a merged copy's loop program, say).
- `--output-rename FILE` (`make golden FULL=1 ARGS="--output-rename benchmarks/renames/572-pr4.json"`) is for a PR
  that renames what the outputs name: rule names in certificates, messages, premise labels. The file is a JSON list
  of `[old, new]` strings, replaced in order in every string and key of the masked reference output before the
  comparison; passing means byte-identical to the renamed reference. The tables live in `benchmarks/renames/`.
- The runner (`golden_runner.py`) is the working tree's on both sides; on a side from before the strategy names of
  v0.7.0 it gives the decisions under their old names (the inverse of `STRATEGY_ALIASES`, #572), so a case runs on
  an older reference (`main` before the rename, the last release) too.
- The reference is unpacked with `git archive` under `build/golden/sides/`. Both sides use the working tree's
  `.venv`, so the run stops if `uv.lock` differs between them.
- Each case runs in its own process per side, with a hard limit (60 s for a loop program, 90 s for a case, 120 s for
  a pair) and `PYTHONHASHSEED=0`. The two sides of a case start at the same time, under the same load; `-j N` pairs
  run at once (default: half the cores minus one), that is `2 N` processes, and a case whose reference output is
  cached takes one of them. Finished outputs are kept, so a stopped run resumes; when the code under `prodigy/` of
  the working tree changed since the last run into the same folder, its tree outputs are dropped and the reference
  outputs kept, and a case whose input changed loses both.
- **The reference cache.** The reference output of a case depends only on the reference commit, the case (its whole
  JSON with the program text, engine, kind and limit, and the content of the invariant files it names),
  `golden_runner.py`, `uv.lock` and the Python. It is stored by a hash of these under `build/golden/cache/` of the
  main checkout (the parent of `git rev-parse --git-common-dir`), so every worktree of the repository uses one
  cache and a later run against the same reference, in any worktree, runs only the tree side (another folder:
  `ARGS="--cache DIR"` or `GOLDEN_CACHE=DIR`). Every file is written to a temporary file and renamed, so two runs
  at the same time never read a half file; a path of the checkout in an output is stored as a placeholder and
  restored for the worktree that reads it. `--no-cache` runs the reference again, and `--fresh` starts over
  without reading the cache; both write it. A cached reference output was measured under the load of an earlier
  run, which matters only for outputs that depend on time (the report says how many came from the cache);
  `make golden-rerun` always runs both sides again, alone.
- **The cases near the limit.** A case whose reference took at least 0.8 of its limit, or hit it, is *near the
  limit*: about 50 of the 1242 cases, which cost almost half of the time and cause most of the load-dependent
  differences. The default run skips them on both sides once the reference time is known (from this run, from the
  cache, or from the last reference of the same case on an earlier commit) and lists them in the report under
  *Skipped near the limit*; a case without a known time runs. `make golden FULL=1` (`--full`) runs every case, with
  the same case list and report as before the cache. A tree that becomes slower on a fast case is still caught (the
  case runs); a tree that turns a case near the limit into a result, or one that times out into another outcome, is
  seen only with `FULL=1`.
- **Which run a PR needs.** `FULL=1` for a change of the engines, proof rules or loop strategies, and for any
  change that may change results or timing: deciders, the analysis, simplification, a new backend (the
  product-form backend of v0.7.0), anything that promises to make cases faster or to decide more. The default for
  a change that promises no change of results: renames, moves, refactorings (the v0.7.0 refactoring PRs of
  `design-measure.md` §7.1), typing, messages; its report names the skipped cases, and the PR says that they were
  skipped.
- The outputs are masked (`timing`, `traceback`, `prodigy_version`, keys named like a time, and the text, step and
  line of a time hint) and compared byte for byte. A differing output is split into its result, certificates,
  messages, `log` (line ends only, order only, or the lines missing and new), steps and the rest.
- `<=` and `superinvariant` are compared on the verdict and the witness state; a case whose reason text differs is counted
  apart (the reasons change with the rules of the decider).
- `rerun` measures each differing case again alone, ref then tree, twice: a *stable difference*, *load-dependent*
  (identical alone, both times), *nondeterministic* (a side gives different outputs alone) or *unstable*. Known
  kinds: the number of templates tried within a time limit and the sampled decay rates of `linear_program_search` depend on
  the load; the order of terms in GiNaC's output can differ from run to run (`yule_simon_coins` under `auto`).
- A partial run (`--sets`, `--only`) into an existing run adds to its cases, so the report still covers the rest.
- Besides the outputs the report compares the times of every analysis (analysis and total time, from the output)
  with the reference's: *Time regressions* lists each case over three times the reference and over one second,
  with reference times from the cache scaled by a calibration workload; for the set `bench` a table of the times
  too ([testing.md](testing.md)).

### In the CI

- **Every pull request** (`golden (sample, report only)` in `.github/workflows/main.yml`): `--sets ci`
  against the merge base with `main`. The sample (`golden_cases.CI_CASES`) is a fixed draw, by the hash of
  `set/name`, of cases that took at most 4 s on both engines in every recorded full run: six programs of
  each loop set (so every strategy runs on both engines), twelve cases of `cases`, six pairs of
  `compare`, eight of `leq` and three of `ai`, and the whole set `bench`: 74 names and 148 cases. With
  about 1.5–2 s per case (the set `bench` up to 10 s), most
  of it the start of the process, the tree side takes about a minute on the runner's four cores and the
  reference as long again on a cache miss, so the job stays well under the tests. It finds what changes
  many results at once (a broken strategy, engine or printer) and errors on common programs; a change of
  one rare case or of a case near the limit is left to the local run. The summary also shows the time
  regressions and the table of the set `bench` (what the job `benchmarks` did before). The reference outputs come from the
  Actions cache (`golden-ref-<commit>`), filled on every push to `main` with `--reference-only`; on a
  miss, or if the pull request changed a case, the job runs the reference too. If `uv.lock` differs from
  the merge base the job does not compare and says so. `golden.py select-ci` draws the sample again from
  the `seconds.jsonl` of full runs (after many new or renamed examples).
- **Every week** (`golden (full, against the last release)` in `.github/workflows/fuzzing.yml`): the full
  comparison of `main` against the last release tag (`git describe --tags --abbrev=0 --match 'v*'`),
  with `--allow-lock-difference` (both sides run in `main`'s environment), then `rerun --budget 2400`.
  It shows everything that changed since the release. The release's reference outputs are cached, so
  after its first run only `main` runs; expected about one hour on a four-core runner, two with the
  reference, within a job limit of five hours.
- **Locally**: `make golden` or `make golden FULL=1` as above, for every pull request that changes results
  or timing; the CI sample does not replace it.

## Inventory

When the catalog was introduced (#561): 166 `.ppy` files in folders by task, 131 programs with one GUI use each, 35
companions. After the move into families and the merge of the copies: 145 files, 114 programs with 131 uses (the GUI
keeps every entry), 31 companions.

### Copies

The copies found then were merged: the copy's use moved to the kept program (its use id changed, its GUI title
stayed), and the copy was removed. Paths are the old ones.

| kept | copy | kind |
|---|---|---|
| `invariant_synthesis/faulty_decrement` | `lower_bounds/exact/faulty_decrement` | identical |
| `invariant_synthesis/modulo_geometric` | `lower_bounds/exact/modulo_geometric` | identical |
| `invariant_synthesis/nontermination` | `lower_bounds/exact/nontermination` | identical |
| `invariant_synthesis/random_walk` | `lower_bounds/exact/random_walk` | identical |
| `invariant_synthesis/random_walk_counter` | `lower_bounds/exact/random_walk_counter` | identical |
| `invariant_synthesis/subdist_enter` | `lower_bounds/exact/subdist_enter` | identical |
| `invariant_synthesis/thirds_geometric` | `lower_bounds/exact/thirds_geometric` | identical |
| `equivalence/loopy/ky_die` | `template_parameter_synthesis/ky_die_parameter` | identical (the companions differ and both stay) |
| `equivalence/loopy/invariants/geometric_observe_invariant` | `template_parameter_synthesis/invariants/geometric_observe_parameter_invariant` | identical companion |
| `equivalence/loopy/invariants/random_walk_invariant` | `template_parameter_synthesis/invariants/random_walk_parameter_invariant` | identical companion |
| `template_parameter_synthesis/invariants/negative_binomial_parameter_invariant` | `…/negative_binomial_reversed_parameter_invariant` | identical companion |
| `equivalence/loopy/n_geometric` | `equivalence/loopy/running_paper_example` | renamed (`n` for `x`), with its invariant |
| `equivalence/loopy/condand` | `invariant_synthesis/cond_and` | up to output statements (`plot`) |
| `inference/loop_free/fuzzy_or` | `independence/fuzzy_or` | up to output statements (`query`) |
| `lower_bounds/exact/fast_dice_roller` | `invariant_synthesis/fast_dice_roller` | up to output statements (`plot`) |
| `lower_bounds/sandwich/escape_counter` | `lower_bounds/exact/escape_counter` | up to output statements (two queries) |
| `lower_bounds/exact/geometric` | `invariant_synthesis/geometric` | the same semantics: `x = 0` for `x = x - 1` under `x == 1` |
| `lower_bounds/exact/geometric_counter` | `invariant_synthesis/geometric_counter` | the same |
| `invariant_synthesis/random_walk_counter` | `inference/loopy/skip_random_walk` | the same semantics: guard `x > 0` for `1 <= x`; its `plot` moved to the kept program |
| `equivalence/loopy/bit_flip_conditioning` | `template_parameter_synthesis/bit_flip_conditioning_parameter` | the same semantics: `b1 == 1 or b2 == 1` for `not (b1 == 0 and b2 == 0)` on `bool` |

The version with the output statements was kept, of semantic copies the one with the most uses; merging a copy
changes results only by the added queries and plots and the renamed variables, never their status (the golden
comparison of the move, with `--ref-cases`). The invariants of `random_walk_steps` and of the second loop of
`sequential_loops` are the same program up to renaming, but each must name the variables of its program, so both
stay.

Declared variants (`variant_of`): `dep_bern_observe` and `trivial_iid_observe` (an `observe` added),
`galton_watson_supercritical` and `yule_simon_rho2_coins` (another member of the class), `dueling_cowboys_concrete`
(concrete probabilities), `geometric_counter` (start `x = 1`), `rw_counter_35` and `rw_counter_1120` (another
down-probability), and the parameter-synthesis programs `geometric_third`, `geometric_observe_p`, `n_geometric_p`,
`random_walk_steps_p` (a coin `p` or `1/3`).

### The Epsum benchmarks

The 50 benchmarks of the Epsum repository (`V-star-ai/Epsum-Exact-Posteriors-via-absolutely-SUMmable-fixed-points`,
`benchmarks/*/*.txt`), translated to `.ppy` and compared like the copies above: 2 identical, 25 variants of a program
of the catalog, 23 missing. The catalog records the relation in the program's `provenance`; no program is copied
(#560). "Start" means that Epsum fixes the initial state, where the equivalence examples are checked for every
input.

| benchmark | pgfexamples | relation | difference |
|---|---|---|---|
| `prodigy/17_die` | `dice/die_even` | variant | start `c = x = temp = 0`; `observe(x % 2 == 0)` replaced by `skip` |
| `prodigy/bit_flip` | `coins/bit_flip` | variant | `nat` for `bool`; start `b1 = b2 = 1`, rest 0; observe → `skip`; guard `not (b1 = 0 and b2 = 0)` |
| `prodigy/brp_param` | `protocols/brp` | variant | start `s ~ geometric(1/2)`, rest 0; observe → `skip`; no query |
| `prodigy/condand` | `coins/condand` | variant | start `n, m ~ geometric(1/2)`; no plots |
| `prodigy/dep_bern` | `coins/dep_bern` | variant | start `c ~ geometric(1/2)`, rest 0 |
| `prodigy/endless` | `geometric/endless_conditioning` | variant | start `x = 1`; `observe(x == 1)` → `skip` |
| `prodigy/geo` | `geometric/geometric` | variant | start `x = 1`, rest 0 (= `geometric/geometric_counter` plus a dead `temp`) |
| `prodigy/geo_2` | `geometric/geometric_observe` | variant | start `y = 1`, rest 0; `observe(x < 3)` → `skip` |
| `prodigy/geo_param` | `geometric/geometric_third` | variant | start `x = 1`, rest 0 |
| `prodigy/geo_shifted` | `geometric/geometric_shifted` | variant | start `x = 1`, rest 0; the unused `param p` dropped |
| `prodigy/ky_die` | `dice/ky_die` | variant (notation) | explicit start `s = die = 0` (Prodigy's default input) |
| `prodigy/ky_die_2` | `dice/ky_die_2` | variant (notation) | explicit start 0 |
| `prodigy/n_geo` | `geometric/n_geometric` | variant | start `n = 2`, rest 0 |
| `prodigy/nonterm` | `control_flow/nontermination` | variant (notation) | `x := 1:1/2 + 2:1/2` for `{x = 1} [1/2] {x = 2}` |
| `prodigy/random_walk` | `random_walk/random_walk` | **identical** | |
| `prodigy/seq_loops` | `control_flow/sequential_loops_walk` | variant (notation) | `x = 0` for `x = x - 1` under `x == 1` |
| `prodigy/skip_geom` | `geometric/geom_dist` | **identical** | |
| `prodigy/trivial_iid` | `coins/trivial_iid` | variant | start `n ~ geometric(1/2)`, rest 0 |
| `diabolo/bit_flip` | `coins/bit_flip` | variant | start `b1…b4 ~ bernoulli(1/2)`; no observe; no `temp`; `nat` |
| `diabolo/cav_ex7` | — | missing | PSI "cav example 7": four stages with 0.8/0.6/0.4/0.2 |
| `diabolo/cav_ex7_prob` | — | missing | variant of `cav_ex7` (assignments for `+1`/`skip`) |
| `diabolo/coupon5` | — | missing | five coupons, uniform draws; our `coupon_collector` has three, counted by distinct coupons |
| `diabolo/coupon5_prob` | — | missing | variant of `coupon5` (flag, runtime) |
| `diabolo/double_geo` | — | missing | `Y += 2` per decrement of a geometric `X` |
| `diabolo/geo` | — | missing | geometric counter by `bernoulli` (no program of ours in this form) |
| `diabolo/geo_pro` | `geometric/geometric` | variant | start `x = 1`, `c ~ geometric(1/2)`; no `temp` |
| `diabolo/geo_pro_prob` | `geometric/geometric` | variant | as `geo_pro`, the choice written `x := bernoulli(1/2); c := c + x` |
| `diabolo/grid` | — | missing | |
| `diabolo/herman` | — | missing | Herman's protocol, three processes |
| `diabolo/herman3` | — | missing | variant of `herman` (PSI form) |
| `diabolo/israeli3` | — | missing | Israeli–Jalfon, three processes |
| `diabolo/israeli3_prob` | — | missing | variant of `israeli3` (choices by `bernoulli` and `if`) |
| `diabolo/israeli4` | — | missing | four processes |
| `diabolo/israeli4_prob` | — | missing | variant of `israeli4` |
| `diabolo/ky_die_prob` | `dice/ky_die` | variant | each choice written `temp := bernoulli(1/2); if (temp = 0)` |
| `diabolo/n_geo` | `geometric/n_geometric` | variant | start `n ~ geometric(1/2)`; no `tmp` |
| `diabolo/simple_loop` | — | missing | |
| `diabolo/sum_geos` | — | missing | |
| `ours/sample_matching` | — | missing | |
| `polar/condand` | `coins/condand` | variant | start `n, m ~ geometric(1/2)`; choice by `bernoulli` and `if` |
| `polar/coupon_collector` | — | missing | two coupons (family of `coupon_collector`) |
| `polar/duelling_cowboys` | `games/dueling_cowboys` | variant | `a = 1/3`, `b = 1/4`, A shoots first; shots by `bernoulli` and `if` |
| `polar/else_transform` | — | missing | |
| `polar/geo` | `geometric/geometric_counter` | variant | choice by `bernoulli` and `if` |
| `polar/geo_power` | — | missing | `x` doubled per round |
| `polar/linear01` | — | missing | |
| `psi/die` | `dice/die_even` | variant | no observe; guard `x != 6` for `x < 6`; start 0 |
| `psi/ex3` | — | missing | |
| `psi/ex4` | — | missing | a rejection loop; the loop-free analogue with `observe` is `twocoins` (roles of 0 and 1 swapped) |
| `psi/fourcards` | — | missing | |
