import pyomo.environ  # noqa: F401  (registriert die Solver-Plugins)
from pyomo.contrib.solver.common.factory import SolverFactory

for name in ["highs", "gurobi_persistent"]:
    opt = SolverFactory(name)
    print(f"{name:18s} {opt.available()!s:15s} "
          f"persistent={opt.is_persistent()}  version={opt.version()}")