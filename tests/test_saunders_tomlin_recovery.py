import contextlib
import inspect
import io
import json

import numpy as np
import pytest
import scipy.sparse.linalg

from eng_quant.ipm import (
    ipm_solve,
    ipm_solve_fo,
    ipm_solve_no_split,
    ipm_solve_no_split_fo,
    ipm_solve_no_split_so,
    ipm_solve_so,
)


def _write_small_lp(tmp_path):
    model = {
        "name": "small-regularization-test",
        "variables": {
            "x": {"lower": 0.0, "upper": 10.0},
            "y": {"lower": 0.0, "upper": 10.0},
        },
        "constraints": {
            "demand": {
                "lower": 4.0,
                "upper": None,
                "equality": False,
                "body": {
                    "constant": 0.0,
                    "linear": [
                        {"var": "x", "coef": 1.0},
                        {"var": "y", "coef": 1.0},
                    ],
                    "quadratic": [],
                },
            },
            "balance": {
                "lower": 6.0,
                "upper": 6.0,
                "equality": True,
                "body": {
                    "constant": 0.0,
                    "linear": [
                        {"var": "x", "coef": 1.0},
                        {"var": "y", "coef": 2.0},
                    ],
                    "quadratic": [],
                },
            },
        },
        "objectives": {
            "obj": {
                "sense": "minimize",
                "expr": {
                    "constant": 0.0,
                    "linear": [
                        {"var": "x", "coef": 2.0},
                        {"var": "y", "coef": 1.0},
                    ],
                    "quadratic": [],
                },
            }
        },
    }
    model_path = tmp_path / "small-lp.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    return model_path


@pytest.mark.parametrize(
    "solver",
    (
        ipm_solve_no_split,
        ipm_solve_no_split_fo,
        ipm_solve_no_split_so,
    ),
)
@pytest.mark.parametrize("sparse", (False, True))
def test_saunders_tomlin_regularization_preserves_accuracy(tmp_path, solver, sparse):
    model_path = _write_small_lp(tmp_path)
    common = {
        "f_name": str(model_path),
        "sparse": sparse,
        "verbose": False,
        "epsilon": 1e-8,
        "omega": 100.0,
    }
    if "qsim" in inspect.signature(solver).parameters:
        common["qsim"] = False

    results = []
    for saund_tom in (False, True):
        options = {
            **common,
            "saund_tom": saund_tom,
            "saund_tom_factor": 1e-6 if saund_tom else 0.0,
        }
        with contextlib.redirect_stdout(io.StringIO()):
            results.append(solver(**options))

    for objective, _, solution, gap in results:
        assert objective == pytest.approx(6.0, abs=2e-6)
        np.testing.assert_allclose(solution, [2.0, 2.0], atol=2e-6)
        assert gap < 1e-7


@pytest.mark.parametrize("solver", (ipm_solve, ipm_solve_fo, ipm_solve_so))
def test_split_solver_signatures_exclude_saunders_tomlin(solver):
    parameters = inspect.signature(solver).parameters
    assert "saund_tom" not in parameters
    assert "saund_tom_factor" not in parameters


@pytest.mark.parametrize(
    "solver",
    (
        ipm_solve,
        ipm_solve_fo,
        ipm_solve_so,
        ipm_solve_no_split,
        ipm_solve_no_split_fo,
        ipm_solve_no_split_so,
    ),
)
def test_solvers_fail_fast_on_non_finite_linear_solve(tmp_path, monkeypatch, solver):
    model_path = _write_small_lp(tmp_path)

    def non_finite_solve(_matrix, rhs):
        return np.full(np.shape(rhs), np.nan)

    def non_finite_factorized(_matrix):
        return lambda rhs: np.full(np.shape(rhs), np.nan)

    monkeypatch.setattr(scipy.sparse.linalg, "spsolve", non_finite_solve)
    monkeypatch.setattr(
        scipy.sparse.linalg, "factorized", non_finite_factorized
    )
    options = {
        "f_name": str(model_path),
        "sparse": True,
        "verbose": False,
    }
    if "qsim" in inspect.signature(solver).parameters:
        options["qsim"] = False

    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(
        FloatingPointError, match="non-finite values"
    ):
        solver(**options)
