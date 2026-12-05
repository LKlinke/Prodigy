.PHONY: help install lint mypy test test-fast fuzz bench bench-compare golden golden-status golden-report golden-rerun docs clean docker-build docker-run docker-artifact

.DEFAULT: help
help:
	@echo "Available targets: install, lint, mypy, test, test-fast, fuzz, bench, bench-compare, golden, golden-status, golden-report, golden-rerun, docs, clean, format, docker-build, docker-run, docker-artifact"
	@echo "make golden: against origin/main, reference cached per commit, cases near the limit skipped; make golden FULL=1 runs them too (engine, strategies, proof rules: docs/source/examples.md)"

install:
	uv sync

lint:
	uv run pylint prodigy ${ARGS}

mypy:
	uv run mypy prodigy ${ARGS}

# Coverage options; `make test COV=` runs the tests without measuring coverage
COV = --cov=prodigy --cov-report html --cov-report term
# Parallel workers (pytest-xdist), one per CPU core; worksteal balances the few long tests best; `make test XDIST=` runs the tests in one process
XDIST = -n auto --dist worksteal

# The fuzzing and the comparison of the examples with the simulator (marker `fuzz`) run in `make fuzz`
test:
	uv run pytest ${XDIST} ${COV} -m "not fuzz" --junitxml=testreport.xml --durations=20 ${ARGS}

# Without the tests of the marker `slow` (over about 10 s each); the CI job on Python 3.11 runs this, the one on 3.14 runs `make test`
test-fast:
	uv run pytest ${XDIST} ${COV} -m "not fuzz and not slow" --junitxml=testreport.xml --durations=20 ${ARGS}

# Fuzzing and simulation tests (docs/source/testing.md); `PRODIGY_FUZZ=nightly make fuzz` runs many programs
fuzz:
	uv run pytest ${XDIST} -m fuzz tests/fuzzing tests/simulation ${ARGS}

# The benchmark set (benchmarks/suite.json) on every engine against benchmarks/baseline.json (docs/source/testing.md)
bench:
	uv run python benchmarks/run.py ${ARGS}

# Compare two result files of `make bench ARGS="--output FILE"`: make bench-compare BASE=base.json HEAD=head.json
bench-compare:
	uv run python benchmarks/compare.py ${BASE} ${HEAD} ${ARGS}

# The golden comparison against REF (default origin/main) in the background (docs/source/examples.md): the reference
# outputs are cached per commit (build/golden/cache), so a second run against the same REF runs only the tree; the
# default skips the cases near the limit (about 50 whose reference takes at least 0.8 of it), FULL=1 runs them too and
# is needed for changes of results or timing (engine, strategies, proof rules); `make golden GOLDEN=ci` (the CI's
# sample of every PR), `make golden GOLDEN=quick` (two minutes), `make golden REF=7770f62 ARGS="--tree efbfaa4"`;
# then `make golden-status`, `make golden-report`, and `make golden-rerun` for the differing cases alone
REF = origin/main
GOLDEN =
FULL =
golden:
	@mkdir -p build/golden
	nohup uv run python benchmarks/golden.py run --ref ${REF} $(if ${GOLDEN},--sets ${GOLDEN}) $(if ${FULL},--full) ${ARGS} > build/golden/run.log 2>&1 &
	@echo "golden comparison started in the background; make golden-status, then make golden-report"

golden-status:
	@uv run python benchmarks/golden.py status

golden-report:
	uv run python benchmarks/golden.py report

golden-rerun:
	@mkdir -p build/golden
	nohup uv run python benchmarks/golden.py rerun > build/golden/rerun.log 2>&1 &
	@echo "re-measuring the differing cases in the background; make golden-status, then make golden-report"

docs:
	uv run --group docs sphinx-build -M html docs/source docs/build -W --keep-going ${ARGS}

# The version from the Git tags (hatch-vcs); the Docker builds have no .git and get it as a build argument
VERSION = $(shell uvx hatch version 2>/dev/null || echo 0+unknown)

# The released image: command line and web GUI (Dockerfile)
docker-build:
	docker build --build-arg PRODIGY_VERSION=$(VERSION) -t prodigy .

docker-run:
	docker run --rm -p 8080:8080 prodigy

# The full environment for artifacts, with GiNaC and the sources (Dockerfile.artifact)
docker-artifact:
	docker build -f Dockerfile.artifact --build-arg PRODIGY_VERSION=$(VERSION) -t prodigy-artifact .

clean:
	rm -rf docs/build docs/source/_generated

format:
	uv run yapf -r -i prodigy/ tests/
	uv run isort prodigy/ tests/
