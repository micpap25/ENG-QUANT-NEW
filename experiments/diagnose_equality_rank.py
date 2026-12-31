# diagnose_equality_rank.py
#
# Reads the three JSON files directly and diagnoses whether the linear
# equality matrix G has dependent rows.
#
# Lower-bound remapping is unnecessary here because shifting variable bounds
# changes constants and RHS values, but not the equality coefficient matrix G.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.sparse


FILENAMES = [
    "GasLib-11_baseline_reform.json",
    "GasLib-24_reform.json",
    "GasLib-40_reform.json",
    "GasLib-134_reform.json",
    "GasLib-135_reform.json",
    "GasLib-582_reform.json",
]

MAXIMUM_DROPPED_ROWS_TO_PRINT = 100
SMALLEST_SINGULAR_VALUES_TO_PRINT = 20


def constraint_family(name: str) -> str:
    if name.startswith("mass_balance["):
        return "mass_balance"
    if name.startswith("short_pipe_pressure["):
        return "short_pipe_pressure"
    if name.startswith("control_valve_pressure["):
        return "control_valve_pressure"
    if name.startswith("compressor_active_pressure_ratio["):
        return "compressor_pressure_ratio"
    if name.startswith("fixed_pressure["):
        return "fixed_pressure"
    return "other"


def load_linear_equality_matrix(
    filename: str,
) -> tuple[scipy.sparse.csr_matrix, np.ndarray, list[str], list[str]]:
    """
    Construct the equality matrix G and RHS h directly from the JSON.

    Each equality has the form

        constant + sum_j coefficient_j * x_j = bound,

    which is converted to

        G x = h,

    where

        h = bound - constant.

    Quadratic inequalities are ignored because they are not rows of G.
    """
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Could not find file: {path.resolve()}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    variables = data.get("variables", {})
    constraints = data.get("constraints", {})

    variable_names = list(variables)
    variable_index = {
        variable_name: column
        for column, variable_name in enumerate(variable_names)
    }

    equality_names: list[str] = []
    rhs_values: list[float] = []

    row_indices: list[int] = []
    column_indices: list[int] = []
    coefficient_values: list[float] = []

    for constraint_name, constraint in constraints.items():
        if not constraint.get("equality", False):
            continue

        body = constraint.get("body", {})

        quadratic_terms = body.get("quadratic") or []
        nonlinear_term = body.get("nonlinear")

        if quadratic_terms:
            raise ValueError(
                f"Equality {constraint_name!r} contains quadratic terms. "
                "This diagnostic only constructs the linear equality matrix."
            )

        if nonlinear_term is not None:
            raise ValueError(
                f"Equality {constraint_name!r} contains a nonlinear term. "
                "This diagnostic only constructs the linear equality matrix."
            )

        lower = constraint.get("lower")
        upper = constraint.get("upper")

        if lower is None and upper is None:
            raise ValueError(
                f"Equality {constraint_name!r} has neither a lower nor an "
                "upper bound."
            )

        if lower is not None and upper is not None:
            if not np.isclose(
                float(lower),
                float(upper),
                rtol=1e-12,
                atol=1e-12,
            ):
                raise ValueError(
                    f"Constraint {constraint_name!r} is marked as an equality "
                    f"but lower={lower} and upper={upper} differ."
                )

        bound = lower if lower is not None else upper
        constant = float(body.get("constant", 0.0) or 0.0)

        row = len(equality_names)
        equality_names.append(constraint_name)
        rhs_values.append(float(bound) - constant)

        # Accumulate coefficients in case a variable appears multiple times
        # within one equality.
        row_coefficients: dict[int, float] = {}

        for term in body.get("linear") or []:
            variable_name = term["var"]

            if variable_name not in variable_index:
                raise KeyError(
                    f"Equality {constraint_name!r} references unknown "
                    f"variable {variable_name!r}."
                )

            column = variable_index[variable_name]
            coefficient = float(term["coef"])

            row_coefficients[column] = (
                row_coefficients.get(column, 0.0) + coefficient
            )

        for column, coefficient in row_coefficients.items():
            if coefficient != 0.0:
                row_indices.append(row)
                column_indices.append(column)
                coefficient_values.append(coefficient)

    G = scipy.sparse.coo_matrix(
        (
            np.asarray(coefficient_values, dtype=np.float64),
            (
                np.asarray(row_indices, dtype=np.int64),
                np.asarray(column_indices, dtype=np.int64),
            ),
        ),
        shape=(len(equality_names), len(variable_names)),
        dtype=np.float64,
    ).tocsr()

    h = np.asarray(rhs_values, dtype=np.float64)

    return G, h, equality_names, variable_names


def calculate_rank(
    singular_values: np.ndarray,
    shape: tuple[int, int],
) -> tuple[int, float]:
    if singular_values.size == 0:
        return 0, 0.0

    tolerance = (
        max(shape)
        * np.finfo(np.float64).eps
        * float(singular_values[0])
    )

    rank = int(np.count_nonzero(singular_values > tolerance))
    return rank, tolerance


def print_zero_rows(
    G: scipy.sparse.csr_matrix,
    equality_names: list[str],
) -> None:
    nonzeros_per_row = np.diff(G.indptr)
    zero_rows = np.flatnonzero(nonzeros_per_row == 0)

    print("\nStructurally zero equality rows")
    print("-" * 79)

    if zero_rows.size == 0:
        print("None")
        return

    for row in zero_rows:
        print(f"row {row:5d}: {equality_names[row]}")


def print_smallest_singular_values(
    singular_values: np.ndarray,
    rank: int,
) -> None:
    print("\nSmallest singular values of G")
    print("-" * 79)

    count = min(
        SMALLEST_SINGULAR_VALUES_TO_PRINT,
        singular_values.size,
    )

    start = singular_values.size - count

    for index in range(start, singular_values.size):
        status = "retained" if index < rank else "discarded"

        print(
            f"s[{index:5d}] = {singular_values[index]:.16e} "
            f"({status})"
        )


def print_family_rank_report(
    G_dense: np.ndarray,
    equality_names: list[str],
) -> None:
    families: dict[str, list[int]] = {}

    for row, name in enumerate(equality_names):
        family = constraint_family(name)
        families.setdefault(family, []).append(row)

    print("\nRank by equality-constraint family")
    print("-" * 79)
    print(
        f"{'Family':34s}"
        f"{'Rows':>10s}"
        f"{'Rank':>10s}"
        f"{'Deficiency':>14s}"
    )

    for family, rows in sorted(families.items()):
        block = G_dense[rows, :]

        singular_values = scipy.linalg.svdvals(
            block,
            check_finite=False,
        )

        block_rank, _ = calculate_rank(
            singular_values,
            block.shape,
        )

        print(
            f"{family:34s}"
            f"{len(rows):10d}"
            f"{block_rank:10d}"
            f"{len(rows) - block_rank:14d}"
        )


def print_rank_revealing_qr_rows(
    G_dense: np.ndarray,
    rank: int,
    equality_names: list[str],
) -> None:
    """
    Pivoted QR of G.T selects an independent subset of rows of G.

    Rows not selected are one possible set that can be removed to make G
    full row rank.
    """
    _, _, pivots = scipy.linalg.qr(
        G_dense.T,
        mode="economic",
        pivoting=True,
        check_finite=False,
    )

    pivots = np.asarray(pivots, dtype=np.int64)
    dropped_rows = np.sort(pivots[rank:])

    print("\nRows not selected by rank-revealing QR")
    print("-" * 79)

    if dropped_rows.size == 0:
        print("None. G has full numerical row rank.")
        return

    print(
        "This is one possible dependent-row set. A listed row is not "
        "necessarily redundant by itself; the dependency can involve a "
        "combination of many rows."
    )
    print()

    rows_to_print = dropped_rows[
        :MAXIMUM_DROPPED_ROWS_TO_PRINT
    ]

    for row in rows_to_print:
        print(f"row {row:5d}: {equality_names[row]}")

    if dropped_rows.size > MAXIMUM_DROPPED_ROWS_TO_PRINT:
        omitted = (
            dropped_rows.size
            - MAXIMUM_DROPPED_ROWS_TO_PRINT
        )
        print(f"... {omitted} additional rows omitted")


def check_equality_consistency(
    G_dense: np.ndarray,
    h: np.ndarray,
    rank_G: int,
) -> None:
    """
    Compare rank(G) with rank([G | h]).

    If rank([G | h]) is larger, the dependent equality equations are
    inconsistent with their right-hand sides.
    """
    augmented = np.column_stack((G_dense, h))

    augmented_singular_values = scipy.linalg.svdvals(
        augmented,
        check_finite=False,
    )

    rank_augmented, augmented_tolerance = calculate_rank(
        augmented_singular_values,
        augmented.shape,
    )

    least_squares_solution, _, _, _ = scipy.linalg.lstsq(
        G_dense,
        h,
        cond=None,
        check_finite=False,
        lapack_driver="gelsd",
    )

    residual = G_dense @ least_squares_solution - h

    absolute_residual = float(np.linalg.norm(residual))
    relative_residual = absolute_residual / max(
        1.0,
        float(np.linalg.norm(h)),
    )

    print("\nEquality consistency")
    print("-" * 79)
    print(f"rank(G):                         {rank_G}")
    print(f"rank([G | h]):                   {rank_augmented}")
    print(
        f"Augmented rank tolerance:        "
        f"{augmented_tolerance:.16e}"
    )
    print(
        f"Least-squares absolute residual: "
        f"{absolute_residual:.16e}"
    )
    print(
        f"Least-squares relative residual: "
        f"{relative_residual:.16e}"
    )

    if rank_augmented > rank_G:
        print("RESULT: The equality system appears inconsistent.")
    else:
        print(
            "RESULT: The detected dependent equalities are consistent "
            "with h."
        )


def diagnose_file(filename: str) -> None:
    print("\n" + "=" * 79)
    print(filename)
    print("=" * 79)

    G, h, equality_names, variable_names = (
        load_linear_equality_matrix(filename)
    )

    print(f"Variables:         {len(variable_names)}")
    print(f"Equality rows:     {G.shape[0]}")
    print(f"Equality columns:  {G.shape[1]}")
    print(f"Nonzero entries:   {G.nnz}")

    print_zero_rows(G, equality_names)

    # These instances are small enough for a direct dense rank diagnostic.
    G_dense = G.toarray()

    print("\nComputing singular values...")

    singular_values = scipy.linalg.svdvals(
        G_dense,
        check_finite=False,
    )

    rank, tolerance = calculate_rank(
        singular_values,
        G_dense.shape,
    )

    deficiency = G_dense.shape[0] - rank

    print("\nOverall equality rank")
    print("-" * 79)
    print(f"shape(G):                   {G_dense.shape}")
    print(f"rank(G):                    {rank}")
    print(f"row-rank deficiency:        {deficiency}")
    print(f"rank tolerance:             {tolerance:.16e}")

    if singular_values.size:
        print(
            f"largest singular value:      "
            f"{singular_values[0]:.16e}"
        )

        if rank > 0:
            smallest_retained = singular_values[rank - 1]

            print(
                f"smallest retained value:     "
                f"{smallest_retained:.16e}"
            )

            print(
                f"row-space condition number:  "
                f"{singular_values[0] / smallest_retained:.16e}"
            )

        if rank < singular_values.size:
            print(
                f"largest discarded value:     "
                f"{singular_values[rank]:.16e}"
            )

    print_smallest_singular_values(
        singular_values,
        rank,
    )

    print_family_rank_report(
        G_dense,
        equality_names,
    )

    print_rank_revealing_qr_rows(
        G_dense,
        rank,
        equality_names,
    )

    check_equality_consistency(
        G_dense,
        h,
        rank,
    )

    print("\nDiagnosis")
    print("-" * 79)

    if deficiency > 0:
        print(
            f"G is row-rank deficient by {deficiency}."
        )
        print()
        print(
            "At the first IPM iteration, your primal block is"
        )
        print()
        print("    M = A.T @ A + 2 I,")
        print()
        print(
            "so M is positive definite. Therefore, the unregularized "
            "KKT matrix"
        )
        print()
        print("    K = [[M, G.T],")
        print("         [G,   0 ]]")
        print()
        print(
            "is singular. If v is a nonzero vector satisfying "
            "G.T @ v = 0, then [0; v] is a null vector of K."
        )
    else:
        print(
            "G has full numerical row rank. Exact dependency among the "
            "linear equality rows does not explain the factorization failure."
        )


def main() -> None:
    for filename in FILENAMES:
        try:
            diagnose_file(filename)
        except Exception as error:
            print("\n" + "=" * 79)
            print(f"FAILED TO DIAGNOSE {filename}")
            print("=" * 79)
            print(f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()