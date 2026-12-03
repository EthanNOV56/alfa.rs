#!/usr/bin/env python3
"""Same-author reproduction for the operator-expansion fixtures.

The Rust tests in ``tests/cr202_operator_expansion.rs`` and the in-module
kernel tests assert exact binary64 bits. This script recomputes the labelled
fixtures with ``fractions.Fraction`` and prints the IEEE-754 bit pattern so a
reviewer can reproduce the constants. It is **internal regression evidence,
not independent verification**: it was written in the same change as the Rust
kernels, it is not executed by cargo, and it carries no market data or claim
about financial validity.

Run from the repository root:

    python3 tests/oracles/operator_expansion_reference.py
"""
import struct
from fractions import Fraction as F


def bits(value):
    return "0x" + struct.pack(">d", float(value)).hex()


def solve(y, xs):
    """Exact least squares with intercept, via rational Gauss-Jordan."""
    n, k = len(y), len(xs)
    m = k + 1
    a = [[F(0) for _ in range(m)] for _ in range(m)]
    b = [F(0) for _ in range(m)]
    for row in range(n):
        design = [F(1)] + [F(xs[column][row]) for column in range(k)]
        for left in range(m):
            b[left] += design[left] * F(y[row])
            for right in range(m):
                a[left][right] += design[left] * design[right]
    reduce_system(a, b)
    return b


def solve_weighted(y, xs, weights):
    n, k = len(y), len(xs)
    m = k + 1
    a = [[F(0) for _ in range(m)] for _ in range(m)]
    b = [F(0) for _ in range(m)]
    for row in range(n):
        design = [F(1)] + [F(xs[column][row]) for column in range(k)]
        w = F(weights[row])
        for left in range(m):
            b[left] += w * design[left] * F(y[row])
            for right in range(m):
                a[left][right] += w * design[left] * design[right]
    reduce_system(a, b)
    return b


def solve_origin(y, xs):
    """Exact through-origin least squares (no intercept)."""
    n, k = len(y), len(xs)
    a = [[F(0) for _ in range(k)] for _ in range(k)]
    b = [F(0) for _ in range(k)]
    for row in range(n):
        for left in range(k):
            b[left] += F(xs[left][row]) * F(y[row])
            for right in range(k):
                a[left][right] += F(xs[left][row]) * F(xs[right][row])
    reduce_system(a, b)
    return b


def reduce_system(a, b):
    m = len(b)
    for column in range(m):
        pivot = next(row for row in range(column, m) if a[row][column] != 0)
        a[column], a[pivot] = a[pivot], a[column]
        b[column], b[pivot] = b[pivot], b[column]
        value = a[column][column]
        a[column] = [entry / value for entry in a[column]]
        b[column] = b[column] / value
        for row in range(m):
            if row != column and a[row][column] != 0:
                factor = a[row][column]
                a[row] = [a[row][i] - factor * a[column][i] for i in range(m)]
                b[row] -= factor * b[column]


def residual(y, xs, coefficients, row):
    return F(y[row]) - coefficients[0] - sum(
        coefficients[index + 1] * F(xs[index][row]) for index in range(len(xs))
    )


def residual_origin(y, xs, coefficients, row):
    return F(y[row]) - sum(
        coefficients[index] * F(xs[index][row]) for index in range(len(xs))
    )


def emit(label, value):
    print(f"{label}: {value} -> {bits(value)}")


def rolling():
    print("# L1 rolling regression")
    y = [1, 2, 3, 4, 10]
    x = [2, 1, 4, 3, 5]
    coefficients = solve(y, [x])
    emit("F1 slope", coefficients[1])
    emit("F1 intercept", coefficients[0])
    emit("F1 residual[4]", residual(y, [x], coefficients, 4))

    y = [1, 2, 4, 7, 11, 16]
    x1 = [1, 2, 3, 5, 8, 13]
    x2 = [2, 1, 4, 3, 5, 9]
    coefficients = solve(y, [x1, x2])
    emit("F2 beta_x2", coefficients[2])
    emit("F2 residual[5]", residual(y, [x1, x2], coefficients, 5))
    short = solve(y[2:], [x1[2:], x2[2:]])
    emit("F2b w=4 residual[5]", residual(y[2:], [x1[2:], x2[2:]], short, 3))

    y = [3, 1, 4, 1, 5, 9, 2, 6]
    x1 = [1, 2, 3, 4, 5, 6, 7, 8]
    x2 = [2, 1, 3, 1, 4, 2, 5, 3]
    x3 = [1, 3, 2, 5, 4, 7, 6, 8]
    coefficients = solve(y, [x1, x2, x3])
    emit("F3 beta_x3", coefficients[3])
    emit("F3 residual[7]", residual(y, [x1, x2, x3], coefficients, 7))

    y = [1, 2, None, 4, 10]
    x = [2, 1, 4, 3, 5]
    rows = [0, 1, 3, 4]
    coefficients = solve([y[r] for r in rows], [[x[r] for r in rows]])
    emit("F6 residual[4]", F(y[4]) - coefficients[0] - coefficients[1] * F(x[4]))
    emit("F6 beta", coefficients[1])


def cross_section():
    print("# L4 cross-sectional regression")
    y = [1, 3, 2, 5]
    x = [1, 2, 3, 4]
    weights = [1, 1, 1, 1]
    coefficients = solve_weighted(y, [x], weights)
    for row in range(4):
        emit(f"F7 residual[{row}]", residual(y, [x], coefficients, row))
    weights = [1, 2, 3, 4]
    coefficients = solve_weighted(y, [x], weights)
    for row in range(4):
        emit(f"F10 residual[{row}]", residual(y, [x], coefficients, row))

    y = [2, 1, 4, 3, 6, 5]
    x1 = [1, 2, 3, 4, 5, 6]
    x2 = [2, 3, 1, 5, 4, 6]
    coefficients = solve(y, [x1, x2])
    for row in range(6):
        emit(f"F8 residual[{row}]", residual(y, [x1, x2], coefficients, row))

    y = [2, 1, 4, 3, 6, 5, 7, 3]
    x1 = [1, 2, 3, 4, 5, 6, 7, 8]
    x2 = [2, 3, 1, 5, 4, 6, 3, 2]
    for group, rows in enumerate(([0, 1, 2, 3], [4, 5, 6, 7])):
        coefficients = solve(
            [y[row] for row in rows],
            [[x1[row] for row in rows], [x2[row] for row in rows]],
        )
        for row in rows:
            emit(f"F9 group{group} residual[{row}]", residual(y, [x1, x2], coefficients, row))

    y = [3, 1, 4, 1, 5, 9, 2]
    x1 = [1, 2, 3, 4, 5, 6, 7]
    x2 = [2, 1, 3, 1, 4, 2, 5]
    x3 = [1, 3, 2, 5, 4, 7, 6]
    x4 = [2, 2, 1, 3, 1, 2, 4]
    coefficients = solve(y, [x1, x2, x3, x4])
    emit("F17 residual[6]", residual(y, [x1, x2, x3, x4], coefficients, 6))

    y = [2, 5, 4, 8]
    x1 = [1, 2, 1, 2]
    x2 = [2, 1, 3, 1]
    x3 = [1, 1, 2, 2]
    coefficients = solve_origin(y, [x1, x2, x3])
    for index in range(3):
        emit(f"F11 coef{index}", coefficients[index])
    permuted = solve_origin(y, [x2, x1, x3])
    emit("F13 permuted coef0", permuted[0])
    emit("F13 permuted coef1", permuted[1])

    y = [2, 5, 4, 8, 3, None, 7, 1]
    x1 = [1, 2, 1, 2, 3, 4, 2, 1]
    x2 = [2, 1, 3, 1, 2, 1, 3, 2]
    x3 = [1, 1, 2, 2, 1, 3, 2, 3]
    for group, cell in enumerate(([0, 1, 2, 3], [4, 6, 7])):
        coefficients = solve_origin(
            [y[row] for row in cell],
            [[x1[row] for row in cell], [x2[row] for row in cell], [x3[row] for row in cell]],
        )
        for index in range(3):
            emit(f"F14 group{group} coef{index}", coefficients[index])


def grouped_statistics():
    print("# L2 group statistics")
    emit("G1 zscore[-1]", F(-1))
    emit("G1 zscore[0]", F(0))
    emit("G1 zscore[1]", F(1))
    # sqrt(1/2) at 60 decimal digits, then one correct float rounding.
    from decimal import Decimal, getcontext

    getcontext().prec = 60
    half = Decimal(1) / Decimal(2)
    emit("G1 zscore 1/sqrt2", half.sqrt())
    emit("G1 zscore -1/sqrt2", -half.sqrt())
    emit("G2 pct blocked", F(1, 4))
    emit("G2 pct top", F(1))
    emit("G2 pct pair", F(1, 2))
    emit("G3 median even", F(5, 2))
    emit("G3 median pair", F(11, 2))


if __name__ == "__main__":
    rolling()
    cross_section()
    grouped_statistics()
