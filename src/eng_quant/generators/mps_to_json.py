import json
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB


def _linear_terms(expression: gp.LinExpr | gp.QuadExpr) -> list[dict]:
    linear_expression = (
        expression.getLinExpr()
        if isinstance(expression, gp.QuadExpr)
        else expression
    )
    return [
        {
            "var": linear_expression.getVar(index).VarName,
            "coef": float(linear_expression.getCoeff(index)),
        }
        for index in range(linear_expression.size())
        if linear_expression.getCoeff(index) != 0
    ]


def _quadratic_terms(expression: gp.LinExpr | gp.QuadExpr) -> list[dict]:
    if not isinstance(expression, gp.QuadExpr):
        return []
    return [
        {
            "var1": expression.getVar1(index).VarName,
            "var2": expression.getVar2(index).VarName,
            "coef": float(expression.getCoeff(index)),
        }
        for index in range(expression.size())
        if expression.getCoeff(index) != 0
    ]


def _constraint_bounds(
    sense: str,
    rhs: float,
) -> tuple[float | None, float | None, bool]:
    if sense == "=":
        return rhs, rhs, True
    if sense == "<":
        return None, rhs, False
    if sense == ">":
        return rhs, None, False
    raise ValueError(f"Unsupported constraint sense: {sense!r}")


def mps_to_json(f_in: str = "model.mps", f_out: str | None = None) -> None:
    """Convert a linear or quadratic MPS model to ENG-QUANT JSON.

    If ``f_out`` is omitted, the JSON file is written beside ``f_in`` with a
    ``.json`` extension. Quadratic objectives, multiple objectives,
    general/SOS constraints, and variable types unsupported by the JSON
    schema are rejected.
    """
    mps_path = Path(f_in)
    json_path = Path(f_out) if f_out is not None else mps_path.with_suffix(".json")
    model = gp.read(str(mps_path))
    model.Params.OutputFlag = 0
    if model.NumObj != 1:
        raise ValueError("MPS models must have exactly one objective")
    if model.NumGenConstrs or model.NumSOS:
        raise ValueError(
            "MPS models with general or SOS constraints are not supported"
        )

    objective = model.getObjective()
    quadratic_objective = _quadratic_terms(objective)
    if quadratic_objective:
        model.dispose()
        raise ValueError("MPS models with quadratic objectives are not supported")

    variables = {}
    for variable in model.getVars():
        if variable.VType not in (GRB.CONTINUOUS, GRB.BINARY, GRB.INTEGER):
            raise ValueError(
                f"Variable {variable.VarName!r} has unsupported type {variable.VType!r}"
            )
        if variable.VarName in variables:
            raise ValueError(f"Duplicate variable name: {variable.VarName!r}")

        lower = None if variable.LB <= -GRB.INFINITY else float(variable.LB)
        upper = None if variable.UB >= GRB.INFINITY else float(variable.UB)
        is_binary = variable.VType == GRB.BINARY
        is_integer = variable.VType == GRB.INTEGER
        is_fixed = lower is not None and lower == upper

        if is_binary:
            domain = "Binary"
        elif is_integer:
            domain = "Integers"
        elif lower is not None and lower >= 0:
            domain = "NonNegativeReals"
        else:
            domain = "Reals"

        variables[variable.VarName] = {
            "domain": domain,
            "is_binary": is_binary,
            "is_integer": is_integer,
            "is_continuous": not is_binary and not is_integer,
            "lower": lower,
            "upper": upper,
            "fixed": is_fixed,
            "value": lower if is_fixed else None,
        }

    constraints = {}
    for constraint in model.getConstrs():
        name = constraint.ConstrName
        if name in constraints:
            raise ValueError(f"Duplicate constraint name: {name!r}")

        row = model.getRow(constraint)
        rhs = float(constraint.RHS)
        lower, upper, equality = _constraint_bounds(constraint.Sense, rhs)

        constraints[name] = {
            "lower": lower,
            "upper": upper,
            "equality": equality,
            "body": {
                "constant": 0.0,
                "linear": _linear_terms(row),
                "quadratic": [],
                "nonlinear": None,
            },
        }

    for constraint in model.getQConstrs():
        name = constraint.QCName
        if name in constraints:
            raise ValueError(f"Duplicate constraint name: {name!r}")

        row = model.getQCRow(constraint)
        lower, upper, equality = _constraint_bounds(
            constraint.QCSense, float(constraint.QCRHS)
        )
        constraints[name] = {
            "lower": lower,
            "upper": upper,
            "equality": equality,
            "body": {
                "constant": 0.0,
                "linear": _linear_terms(row),
                "quadratic": _quadratic_terms(row),
                "nonlinear": None,
            },
        }

    sense = "minimize" if model.ModelSense == GRB.MINIMIZE else "maximize"
    data = {
        "name": model.ModelName or mps_path.stem,
        "variables": variables,
        "constraints": constraints,
        "objectives": {
            "obj": {
                "sense": sense,
                "expr": {
                    "constant": float(model.ObjCon),
                    "linear": _linear_terms(objective),
                    "quadratic": quadratic_objective,
                    "nonlinear": None,
                },
            }
        },
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
    model.dispose()
