Command-line interface
======================

Program syntax
--------------

The commands that read programs (``analyze``, ``main``, ``outline``, ``compare``,
``independence``, ``synthesize``) read programs
in the ``.ppy`` syntax (see :doc:`language`), whatever the file extension.

.. note::

   The ``.pgcl`` syntax was **removed in v0.6.0**, together with ``prodigy convert``. A file ending
   in ``.pgcl`` or ``--syntax pgcl`` ends with the error "The .pgcl syntax was removed in v0.6.0;
   programs are written in .ppy. Convert a .pgcl program with Prodigy v0.5.x (`prodigy convert
   program.pgcl`, or Convert to .ppy in its GUI)." ``--syntax`` accepts only ``ppy`` and is kept for
   compatibility.

   The Z3 solver is being rebuilt (#474): ``--solver z3`` ends with the error "the Z3 solver is being
   rebuilt (#474); use sympy". Use ``--solver sympy`` (the default).

   The SymEngine engine was **removed in v0.6.0**: ``--engine symengine`` ends with the error
   "the SymEngine engine was removed in v0.6.0; use sympy or ginac". Use ``--engine sympy`` (the
   reference, the default) or ``--engine ginac`` (the fast one); any other name is an error as well.

An invariant given as program text, with ``--loop ID=check-program-equivalence:invariant=...`` or
``invariant-file=...``, is a loop-free ``.ppy`` program. Generating functions (``--invariant``
of ``synthesize``, the occupation-time strategies,
``--watch``) are ``.ppy`` expressions (powers as ``**`` or ``^``).

Output is ``.ppy``: queries, loop guards and certificates are written as ``x == 1 and y < 3``, in the
summary of ``analyze``, the output of ``main``, messages and the JSON result (whose key ``syntax`` is
always ``ppy``).

Syntax errors in ``.ppy`` programs are reported with line and column, the source line and a hint
for constructs of the old syntax, e.g.:

.. code-block:: text

   Error: dice.ppy: line 2, column 4: Unexpected '=', expected ... (assignments in .ppy are written 'x = e').
       x := 3;
          ^

How results are printed
-----------------------

Every result (``main``, ``analyze``; in the JSON result every exact value) is an expression of the language,
written in ``.ppy`` syntax, the same text on both engines: the engine that computed it brings it into its
canonical form (one fraction, expanded numerator and denominator, common factors cancelled, within a time limit
of 5 seconds and bounds on size and degree), and a normal form without computer algebra fixes the order of the
terms, the numbers and the signs (:mod:`prodigy.distribution.printing`). A value the language cannot write is
printed as ``not representable in the language: <construct>``. ``--use-latex`` prints LaTeX instead. The
analysis itself does not depend on how results are printed.

Loop strategies
---------------

``prodigy strategies`` lists the strategies for while loops by the result that is guaranteed if
they succeed, with the same titles and one-sentence summaries as the interactive menu of
``prodigy main`` and the GUI (see :doc:`gui`, "Choosing a loop strategy"):

- *Automatic*: ``auto`` (a short ``rational-function-enumeration`` whose result is kept only if it is
  exact, otherwise ``iterations`` iterations of the loop), in no group;
- *Upper bound*: ``check-program-equivalence``, ``check-occupation-invariant``,
  ``rational-function-enumeration``, ``ask-language-model-for-superinvariant`` (each exact as well if
  the invariant has finite mass);
- *Lower bound*: ``iterate`` (``iterations`` iterations, or until the probability ``threshold`` has
  left the loop; ``iterations=unlimited`` lets only the threshold stop it),
  ``check-finite-occupation-subinvariant``, ``ask-language-model-for-subinvariant``;
- *Two-sided bound*: ``linear-program-search``;
- *Exploration (not a strategy)*: ``explore-occupation-times``, the iterates H_N of the occupation
  times (in the JSON result under the loop certificate's ``exploration``, with a guessed occupation
  invariant to check with ``check-occupation-invariant``); the loop's result is only a lower bound.

A strategy is chosen per loop with ``--loop ID=STRATEGY[:NAME=VALUE,...]``, e.g.
``--loop '*=auto'`` or ``--loop 0=explore-occupation-times:iterations=20``. A comma separates two
parameters only where a name and ``=`` follow it, so a value may contain commas. The interactive menu
numbers its entries in the order of ``prodigy strategies``: ``auto`` first, then the strategies by the
result they guarantee, the exploration last (``6`` iterates N times, ``7`` until a threshold).

Linear program search
~~~~~~~~~~~~~~~~~~~~~

``linear-program-search`` (``lps``) chooses its templates by exploring the loop; its parameters, all
optional, change the search (``--loop``, ``--decisions`` and the GUI's "Parameters" take the same
names):

==============  ==============================================================================
Parameter       Meaning
==============  ==============================================================================
``size``        budget for the number of template values of the lower bound's certificate
                where the search chooses the shapes (default 1200)
``lower``       template shapes of the finite occupation subinvariant, tried in order
``upper``       template shapes of the occupation superinvariant, or ``none`` to search no
                upper bound
``objective``   what the upper bound's linear program minimises: ``auto`` (default: the exit
                mass plus the moments of the ``?Ex`` queries) or ``mass``
``per-query``   optimise the upper bound again for every ``?Pr`` query: ``auto`` (default: only
                if its exit mass is infinite), ``always`` or ``never``
==============  ==============================================================================

A template shape is written ``rates;periods;tail starts``, each a comma-separated list with one entry
per program variable in declared order (rates are fractions in [0, 1], 0 truncates the variable at
its tail start); several shapes are separated by ``|``. Quote the option for the shell:

.. code-block:: sh

   prodigy analyze rw_counter_23.ppy --loop '0=lps:lower=0,17/20;1,2;16,32,upper=1/2,9/10;2,2;8,16'
   prodigy analyze escape_walk.ppy --loop 0=lps:size=300,upper=none

The certificates (generating functions, rates, periods, tail starts, template sizes, exit masses,
the termination probability and the query bounds) are in the JSON result, under
``loops[].certificates`` (``analyze --json`` or ``--output FILE``). Two things of the removed command
``linear_program_search`` have no counterpart: the text output does not print the certificates'
generating functions (its ``--show-certificates``), and the JSON result has neither the attempts of
the search (shape, size and time of each linear program) nor the explored variable profiles.

.. note::

   The strategies were **renamed in v0.7.0** (#572), without a deprecation period: an old name is an
   unknown strategy, and the error lists the known ones.

   ====================  ===============================================================
   v0.6                  v0.7.0
   ====================  ===============================================================
   ``invariant``         ``check-program-equivalence``
   ``evt_invariant``     ``check-occupation-invariant``
   ``evt_synthesis``     ``rational-function-enumeration``
   ``ai_invariant``      ``ask-language-model-for-superinvariant`` (``form=evt_invariant``,
                         the default) or ``ask-language-model-for-subinvariant``
                         (``form=evt_subinvariant``)
   ``unroll``            ``iterate``
   ``mass_threshold``    ``iterate`` with ``threshold``; ``max_iterations`` is now
                         ``iterations``, and ``iterations=unlimited`` if it was not given
   ``evt_subinvariant``  ``check-finite-occupation-subinvariant``
   ``evt_sandwich``      ``linear-program-search``
   ``evt_iterate``       ``explore-occupation-times``
   ====================  ===============================================================

   The option ``--pos-heuristic`` is ``--positivity-rule``; the old names are unknown. A GUI setup
   saved with an old strategy name uses the default strategy for that loop and says so on the loop's
   card.

   The commands were renamed in v0.7.0 as well (one word each, decision 34 of the design note), again
   without a deprecation period:

   ====================================================  ==================================================
   v0.6 or earlier v0.7.0 development                    v0.7.0
   ====================================================  ==================================================
   ``check_equality``                                    ``compare``
   ``independent_vars``                                  ``independence``
   ``invariant_synthesis``                               ``synthesize``
   ``loop_strategies``                                   ``strategies``
   ``print-strategies``, ``print-template-heuristics``,  ``heuristics`` (one listing, also ``--json``)
   ``print-pos-heuristics``
   ``evt_lower_bound``,                                  ``analyze --loop 0=cfos:subinvariant=…``
   ``check_finite_occupation_subinvariant``
   ``evt_sandwich``, ``linear_program_search``           ``analyze --loop 0=lps`` (its options are
                                                         parameters of the strategy, see the table
                                                         below)
   the global option ``--strategy``                      ``--heuristic`` of ``synthesize``, ``analyze``,
                                                         ``main`` and ``compare`` (with
                                                         ``--template-heuristic`` and
                                                         ``--positivity-rule``, also moved there)
   ====================================================  ==================================================

   The options of the removed command ``linear_program_search`` are parameters of
   ``linear-program-search`` (see "Linear program search" above):

   ===========================================  ====================================================
   ``linear_program_search`` option             ``analyze --loop 0=lps:…`` parameter or option
   ===========================================  ====================================================
   ``--size N``                                 ``size=N``
   ``--lower SHAPE`` (repeatable)               ``lower=SHAPE|SHAPE…``
   ``--upper SHAPE`` (repeatable)               ``upper=SHAPE|SHAPE…``
   ``--no-upper``                               ``upper=none``
   ``--objective auto|mass``                    ``objective=auto`` or ``objective=mass``
   ``--per-query``, ``--no-per-query``          ``per-query=always``, ``per-query=never``
                                                (default ``auto``)
   ``--json FILE``                              ``--output FILE`` (the certificates are under
                                                ``loops[].certificates``)
   ``--show-certificates``                      none in the text output; the generating functions
                                                are in the JSON result
   ===========================================  ====================================================

Short forms
-----------

Every strategy and the exploration mode also has a short form for typing on the command line,
accepted wherever the long name is (``--loop``, ``--decisions``, the GUI's requests):
``prodigy analyze FILE --loop 0=lps`` is ``--loop 0=linear-program-search``. ``prodigy strategies``
(also ``--json``, as ``short_form``) shows them. Results, JSON output, certificates and the GUI always
print the long names. The commands are single words and have no short forms.

A short form is the first letter of each word of the name (words are separated by ``-``); a name of
one word is its own short form. Three forms are exceptions chosen by hand:

================================================  ==============  ======================
Long name                                         Short form      The rule would give
================================================  ==============  ======================
``ask-language-model-for-superinvariant``         ``ai-sup``      ``almfsup``
``ask-language-model-for-subinvariant``           ``ai-sub``      ``almfsub``
``iterate``                                       ``iter``        ``iterate``
================================================  ==============  ======================

The others: ``auto``, ``cpe`` (``check-program-equivalence``), ``coi``
(``check-occupation-invariant``), ``rfe`` (``rational-function-enumeration``), ``cfos``
(``check-finite-occupation-subinvariant``), ``lps`` (``linear-program-search``) and ``eot``
(``explore-occupation-times``). Names are matched exactly, never by prefix; the rule's forms that the
exceptions replace are not accepted. A strategy that an extension registers gets its short form by the
same rule, and a name or short form that clashes with a registered one is refused.

Shell completion
----------------

Prodigy completes its commands, options and, after ``--loop ID=``, the strategy names in bash, zsh and
fish (Click's shell completion). Add the line for your shell to its start-up file:

.. code-block:: sh

   eval "$(_PRODIGY_COMPLETE=bash_source prodigy)"   # ~/.bashrc
   eval "$(_PRODIGY_COMPLETE=zsh_source prodigy)"    # ~/.zshrc
   _PRODIGY_COMPLETE=fish_source prodigy | source    # ~/.config/fish/completions/prodigy.fish

The completion offers the long names; the short forms are accepted but not offered. With
``uv run prodigy``, activate the virtual environment first (``source .venv/bin/activate``) so that the
shell finds ``prodigy``.

Comparing two programs
----------------------

``prodigy compare A B`` checks whether the programs in the files ``A`` and ``B`` are
equivalent, i.e. have the same output distribution for every input (e.g. a loop and a loop-free
invariant program). The loops of both programs are decided interactively, as in ``prodigy main``.
The check runs both programs on a second-order generating function that stands for every input at
once (:mod:`prodigy.analysis.loops.invariants.second_order`). Its verdict is the same as in the
GUI's Compare mode (:mod:`prodigy.analysis.equivalence.verdict`) and never claims more than was
proven:

- **equivalent** (exit code 0): the check proves equality and both analyses are exact.
- **not equivalent** (exit code 3): only with a *witness*, an input and an output state whose
  probabilities provably differ in the two programs (their sound intervals are disjoint). Prodigy
  searches it by analysing both programs again on the input of the check's counterexample (or on the
  input where every variable is 0), with the loop decisions given for the check.
- **undecided** (exit code 4): everything else, with the reason. If a loop was handled by an
  invariant (``upper_bound_by_second_order_superinvariant``), its result is only an upper bound, and proven equality proves one
  direction only: the output reads ``one direction proven: first_below_second`` (the output
  distribution of A lies coefficient-wise below that of B, equal if the loops of A terminate almost
  surely, which Prodigy does not check). Programs that declare different variables, a step that the
  check cannot do ("not implemented") and a difference that the solver cannot decide end here too.

Exit codes 1 and 2 are errors as for every command (e.g. a syntax error or a missing file).

The output names both files, what the check found for the computed distributions with the guarantee
of each analysis (``exact``, ``lower``, ``upper``), the verdict and its reason, the parameter values
under which equality was proven, and the witness with the probability of its state in each program
(an interval for a bound), e.g.:

.. code-block:: text

   Program A: loop.ppy
   Program B: closed.ppy
   Check for every input: the computed distributions differ (analysis of A: lower, of B: exact)
   Verdict: A is not equivalent to B
   Reason: The programs give provably different probabilities to an output state (witness below).
   Witness: on the input every variable 0, the output state x = 0, c = 0 has probability
     in [1/2, 524289/1048576] in program A (lower)
     1/3 in program B (exact)

Stepping through an analysis
----------------------------

``prodigy analyze --steps FILE --loop ...`` records the *step trace* of the analysis
(:mod:`prodigy.analysis.trace`): for every instruction its line and column, the distribution
before and after it with the guarantee that holds there (exact, lower bound with residual mass,
upper bound, no guarantee), its mass, the first coefficients of its marginals, the time it took
and the size of the closed form. The instructions inside the branches of ``if`` and of
probabilistic choices are steps of their own, on the sub-distribution of their branch. A loop is
one step that tells what its strategy did: ``iterate`` keeps its iterates (the part that
has left the loop grows, the mass still inside shrinks; ``--step-iterations`` iterates at most,
spread evenly, plus the last), invariant strategies the checks of their certificate in words,
including why a check failed. Two hints point to the step where the closed form grows most and
the step where most of the time goes.

Without ``--json`` the steps are printed one per instruction; with ``--json`` they are the keys
``steps`` and ``trace`` of the JSON result, for front ends such as the timeline of the GUI's analysis card.
``--watch 'Pr[x == 3]'`` (repeatable, a ``.ppy`` query) evaluates a query after every
top-level step, as if it stood right after that instruction, with the same sound intervals as the
program's queries:

.. code-block:: text

   $ prodigy analyze --steps --watch 'Pr[c == 0]' --loop 0=iterate:iterations=8 coin.ppy
   line 2: x = 1;
       → x
       mass 1 · exact · 0.000138 s
       Pr[c == 0] = 1
   line 4: while (x == 1)
       → c**7/256 + c**6/128 + c**5/64 + c**4/32 + c**3/16 + c**2/8 + c/4 + 1/2
       mass 255/256 · lower bound, residual mass 1/256 · 0.0869 s
       loop 0 (iterate): 9 iterate(s) recorded, 8 iteration(s)
       ...

The interactive ``prodigy main`` prints the same steps while it runs with
``prodigy --intermediate-results main FILE``, and waits for Enter after each step with
``prodigy --stepwise main FILE``.

Commands
--------

.. click:: prodigy.cli:cli
   :prog: prodigy
   :nested: full
