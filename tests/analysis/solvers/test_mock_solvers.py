from prodigy.analysis.solver.solver_type import SolverType
from prodigy.distribution import CommonDistributionsFactory


def test_always_true_solver(factory: CommonDistributionsFactory):
    f = factory.one("dummy_var", "another_var").zero()
    g = factory.log("x", "1/2")
    assert SolverType.make(SolverType.TRUE).solve(f, g) == (True, [])


def test_always_false_solver(factory: CommonDistributionsFactory):
    f = factory.one("dummy_var", "another_var").zero()
    g = factory.log("x", "1/2")
    assert SolverType.make(SolverType.FALSE).solve(f, g) == (False, [])


def test_always_none_solver(factory: CommonDistributionsFactory):
    f = factory.one("dummy_var", "another_var").zero()
    g = factory.log("x", "1/2")
    assert SolverType.make(SolverType.NONE).solve(f, g) == (None, [])
