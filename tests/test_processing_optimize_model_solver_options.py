import pandas
import pytest
from oemof import solph
from pyomo.opt import SolverFactory

from program_files.processing.optimize_model import (
    DEFAULT_SOLVER_OPTIONS, HIGHS_LP_METHODS, LP_METHODS, SOLVER_IO,
    build_solver_options)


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


def test_highs_defaults():
    assert build_solver_options("highs", 4) == {
        "threads": 4, "solver": "choose", "run_crossover": "on"}


def test_highs_barrier_without_crossover():
    options = build_solver_options(
        "highs", 2, {"lp_method": "barrier", "crossover": False})
    assert options == {"threads": 2, "solver": "ipm", "run_crossover": "off"}


def test_highs_simplex_strategies():
    assert build_solver_options(
        "highs", 1, {"lp_method": "primal simplex"})["simplex_strategy"] == 4
    assert build_solver_options(
        "highs", 1, {"lp_method": "dual simplex"})["simplex_strategy"] == 1


@pytest.mark.parametrize("lp_method",
                         [m for m in LP_METHODS if m not in HIGHS_LP_METHODS])
def test_highs_unsupported_lp_method_raises(lp_method):
    with pytest.raises(ValueError, match="not supported by the highs"):
        build_solver_options("highs", 1, {"lp_method": lp_method})


@pytest.mark.skipif(not SolverFactory("highs").available(exception_flag=False),
                    reason="HiGHS (highspy) is not installed")
@pytest.mark.parametrize("lp_method", list(HIGHS_LP_METHODS))
def test_highs_solves_oemof_model(lp_method):
    # small investment model: the demand of 6 has to be covered by a
    # source whose capacity (ep_costs 1) is sized for the peak of 3
    # (4 time points without inferred last interval = 3 time steps)
    timeindex = pandas.date_range("2020-01-01", periods=4, freq="h")
    energy_system = solph.EnergySystem(timeindex=timeindex,
                                       infer_last_interval=False)
    bus = solph.buses.Bus(label="bus")
    energy_system.add(bus)
    energy_system.add(solph.components.Source(
        label="source", outputs={bus: solph.flows.Flow(
            variable_costs=2,
            nominal_value=solph.Investment(ep_costs=1))}))
    energy_system.add(solph.components.Sink(
        label="demand", inputs={bus: solph.flows.Flow(
            fix=[1, 2, 3], nominal_value=1)}))
    om = solph.Model(energy_system)

    om.solve(solver="highs", solver_io=SOLVER_IO["highs"],
             cmdline_options=build_solver_options(
                 "highs", 1, {"lp_method": lp_method, "crossover": False}))

    assert om.objective() == pytest.approx(2 * 6 + 3)
    results = solph.processing.results(om)
    assert results[(om.es.groups["source"], bus)]["scalars"]["invest"]         == pytest.approx(3)
