import json

import gurobipy as gp
import pytest
from gurobipy import GRB

from eng_quant.generators import mps_to_json
from eng_quant.testers.classical_solve_lin_program import solve_lp_return_x
from eng_quant.testers.classical_solve_quad_program import solve_qcp_return_x


def _normalized_constraint(constraint):
    body = constraint["body"]
    constant = body["constant"]
    return {
        "lower": (
            None if constraint["lower"] is None else constraint["lower"] - constant
        ),
        "upper": (
            None if constraint["upper"] is None else constraint["upper"] - constant
        ),
        "equality": constraint["equality"],
        "linear": sorted(
            (term["var"], term["coef"]) for term in body["linear"]
        ),
        "quadratic": sorted(
            (term["var1"], term["var2"], term["coef"])
            for term in body["quadratic"]
        ),
    }


def test_classical_solver_mps_round_trip(tmp_path, monkeypatch):
    source = {
        "name": "round_trip_test",
        "variables": {
            "x": {
                "domain": "NonNegativeReals",
                "is_binary": False,
                "is_integer": False,
                "is_continuous": True,
                "lower": 0,
                "upper": 5,
                "fixed": False,
                "value": None,
            },
            "y": {
                "domain": "Reals",
                "is_binary": False,
                "is_integer": False,
                "is_continuous": True,
                "lower": -2,
                "upper": 3,
                "fixed": False,
                "value": None,
            },
        },
        "constraints": {
            "upper_row": {
                "lower": None,
                "upper": 8,
                "equality": False,
                "body": {
                    "constant": 2,
                    "linear": [
                        {"var": "x", "coef": 1},
                        {"var": "y", "coef": 2},
                    ],
                    "quadratic": [],
                    "nonlinear": None,
                },
            },
            "lower_row": {
                "lower": 2,
                "upper": None,
                "equality": False,
                "body": {
                    "constant": -1,
                    "linear": [
                        {"var": "x", "coef": 3},
                        {"var": "y", "coef": -1},
                    ],
                    "quadratic": [],
                    "nonlinear": None,
                },
            },
            "equality_row": {
                "lower": 1,
                "upper": 1,
                "equality": True,
                "body": {
                    "constant": 0,
                    "linear": [
                        {"var": "x", "coef": 1},
                        {"var": "y", "coef": 1},
                    ],
                    "quadratic": [],
                    "nonlinear": None,
                },
            },
        },
        "objectives": {
            "obj": {
                "sense": "minimize",
                "expr": {
                    "constant": 4,
                    "linear": [
                        {"var": "x", "coef": 1},
                        {"var": "y", "coef": 2},
                    ],
                    "quadratic": [],
                    "nonlinear": None,
                },
            }
        },
    }
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    objective, _, _ = solve_lp_return_x(str(source_path))
    assert objective == pytest.approx(3)

    mps_to_json()
    result = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))

    assert result["variables"] == source["variables"]
    source_objective = source["objectives"]["obj"]["expr"]
    result_objective = result["objectives"]["obj"]["expr"]
    assert result["objectives"]["obj"]["sense"] == "minimize"
    assert result_objective["constant"] == pytest.approx(source_objective["constant"])
    assert sorted(
        (term["var"], term["coef"]) for term in result_objective["linear"]
    ) == sorted((term["var"], term["coef"]) for term in source_objective["linear"])
    assert {
        name: _normalized_constraint(constraint)
        for name, constraint in result["constraints"].items()
    } == {
        name: _normalized_constraint(constraint)
        for name, constraint in source["constraints"].items()
    }


@pytest.mark.parametrize(
    ("solver", "quadratic"),
    [(solve_lp_return_x, False), (solve_qcp_return_x, True)],
)
def test_classical_solvers_can_write_mps_without_optimizing(
    tmp_path, monkeypatch, solver, quadratic
):
    constraint_body = {
        "constant": 0,
        "linear": [],
        "quadratic": [],
        "nonlinear": None,
    }
    if quadratic:
        constraint_body["quadratic"].append(
            {"var1": "x", "var2": "x", "coef": 1}
        )
        upper_bound = 4
    else:
        constraint_body["linear"].append({"var": "x", "coef": 1})
        upper_bound = 2

    source = {
        "variables": {
            "x": {
                "domain": "NonNegativeReals",
                "is_binary": False,
                "is_integer": False,
                "is_continuous": True,
                "lower": 0,
                "upper": 2,
                "fixed": False,
                "value": None,
            }
        },
        "constraints": {
            "row": {
                "lower": None,
                "upper": upper_bound,
                "equality": False,
                "body": constraint_body,
            }
        },
        "objectives": {
            "obj": {
                "sense": "minimize",
                "expr": {
                    "constant": 0,
                    "linear": [{"var": "x", "coef": 1}],
                    "quadratic": [],
                    "nonlinear": None,
                },
            }
        },
    }
    source_path = tmp_path / "source.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def fail_if_optimized(*_args, **_kwargs):
        pytest.fail("The solver should return before optimizing.")

    monkeypatch.setattr(gp.Model, "optimize", fail_if_optimized)
    assert solver(str(source_path), solve=False) == (None, None, None)
    assert (tmp_path / "model.mps").is_file()


def test_quadratic_mps_round_trip(tmp_path):
    model = gp.Model("quadratic_round_trip")
    model.Params.OutputFlag = 0
    x = model.addVar(lb=-2, ub=2, name="x")
    y = model.addVar(lb=0, ub=3, name="y")
    model.setObjective(4 * x + 5, GRB.MINIMIZE)
    model.addQConstr(x * x + x * y + y <= 7, name="quadratic_row")

    mps_path = tmp_path / "quadratic.mps"
    json_path = tmp_path / "quadratic.json"
    model.write(str(mps_path))
    model.dispose()

    mps_to_json(str(mps_path), str(json_path))
    result = json.loads(json_path.read_text(encoding="utf-8"))
    objective = result["objectives"]["obj"]["expr"]
    constraint = result["constraints"]["quadratic_row"]

    assert objective["constant"] == pytest.approx(5)
    assert sorted(
        (term["var"], term["coef"]) for term in objective["linear"]
    ) == [("x", 4.0)]
    assert objective["quadratic"] == []
    assert constraint["lower"] is None
    assert constraint["upper"] == pytest.approx(7)
    assert _normalized_constraint(constraint)["linear"] == [("y", 1.0)]
    assert _normalized_constraint(constraint)["quadratic"] == [
        ("x", "x", 1.0),
        ("x", "y", 1.0),
    ]


def test_quadratic_objective_is_rejected(tmp_path):
    model = gp.Model("quadratic_objective")
    model.Params.OutputFlag = 0
    x = model.addVar(name="x")
    model.setObjective(x * x + x, GRB.MINIMIZE)

    mps_path = tmp_path / "quadratic_objective.mps"
    model.write(str(mps_path))
    model.dispose()

    with pytest.raises(ValueError, match="quadratic objectives are not supported"):
        mps_to_json(str(mps_path), str(tmp_path / "quadratic_objective.json"))


def test_mps_variable_types_bounds_and_objective_sense(tmp_path):
    model = gp.Model("variable_types_round_trip")
    model.Params.OutputFlag = 0
    binary = model.addVar(vtype=GRB.BINARY, name="binary")
    integer = model.addVar(lb=-3, ub=7, vtype=GRB.INTEGER, name="integer")
    free = model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name="free")
    fixed = model.addVar(lb=2, ub=2, name="fixed")
    model.setObjective(binary + 2 * integer + free, GRB.MAXIMIZE)
    model.addConstr(fixed + free <= 6, name="bounds_row")

    mps_path = tmp_path / "variable_types.mps"
    json_path = tmp_path / "variable_types.json"
    model.write(str(mps_path))
    model.dispose()

    mps_to_json(str(mps_path), str(json_path))
    result = json.loads(json_path.read_text(encoding="utf-8"))
    variables = result["variables"]

    assert variables["binary"]["domain"] == "Binary"
    assert variables["binary"]["is_binary"] is True
    assert variables["integer"]["domain"] == "Integers"
    assert variables["integer"]["lower"] == pytest.approx(-3)
    assert variables["integer"]["upper"] == pytest.approx(7)
    assert variables["free"]["lower"] is None
    assert variables["free"]["upper"] is None
    assert variables["fixed"]["fixed"] is True
    assert variables["fixed"]["value"] == pytest.approx(2)
    assert result["objectives"]["obj"]["sense"] == "maximize"
