import pytest

from program_files.processing.optimize_model import (
    DEFAULT_SOLVER_OPTIONS, LP_METHODS, build_solver_options)


def test_gurobi_defaults():
    assert build_solver_options("gurobi", 4) == {
        "threads": 4, "method": -1, "crossover": -1}


def test_gurobi_barrier_without_crossover():
    options = build_solver_options(
        "gurobi", 2, {"lp_method": "barrier", "crossover": False})
    assert options == {"threads": 2, "method": 2, "crossover": 0}


def test_missing_options_get_default():
    options = build_solver_options("gurobi", 1, {"crossover": False})
    assert options["method"] == -1
    assert options["crossover"] == 0


def test_every_lp_method_is_supported_by_gurobi():
    for lp_method in LP_METHODS:
        build_solver_options("gurobi", 1, {"lp_method": lp_method})


def test_solver_without_translator_gets_no_options():
    assert build_solver_options("cbc", 1) == {}
    assert build_solver_options("cbc", 1, {"crossover": False}) == {}


def test_unknown_option_raises():
    with pytest.raises(ValueError, match="Unknown solver options"):
        build_solver_options("gurobi", 1, {"crosover": False})


def test_unknown_lp_method_raises():
    with pytest.raises(ValueError, match="Unknown LP method"):
        build_solver_options("gurobi", 1, {"lp_method": "ipm"})


def test_defaults_are_not_changed():
    defaults = dict(DEFAULT_SOLVER_OPTIONS)
    build_solver_options("gurobi", 1, {"crossover": False})
    assert DEFAULT_SOLVER_OPTIONS == defaults
