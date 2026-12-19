"""Exact finite-support check of the class-balanced ridge margin expansion."""

import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np


ATOMS = np.array([[[1., 0.], [2., 1.]], [[0., 1.], [1., 2.]],
                  [[0., -.5], [2., -1.]]])
PROBABILITY = np.array([.35, .55, .40])
CONTRAST = np.array([1., -1., 0.])
QUERY = np.array([1., .3])


def binomial_mass(n, p):
    return np.array([comb(n, k) * p**k * (1-p)**(n-k) for k in range(n+1)])


def solve_margin(counts, ridge):
    counts = np.array(counts)
    P = np.column_stack((1-PROBABILITY, PROBABILITY))
    grams = ATOMS[..., :, None] * ATOMS[..., None, :]
    means = np.einsum("ca,cad->cd", P, ATOMS)
    A_c = np.einsum("ca,cade->cde", P, grams)
    A = A_c.sum(axis=0)
    b = means.T @ CONTRAST
    M = A + ridge * np.eye(len(b))
    w = np.linalg.solve(M, b)
    a = np.linalg.solve(M, QUERY)
    influence = (CONTRAST[:, None, None] * (ATOMS-means[:, None, :])
                 - (grams-A_c[:, None, :, :]) @ w)
    variance_by_class = np.einsum("ca,ca->c", P, (influence @ a)**2)

    grids = np.meshgrid(*(np.arange(n+1) for n in counts), indexing="ij")
    outcomes = np.column_stack([k.ravel() for k in grids])
    mass = np.prod(np.column_stack([binomial_mass(n, p)[k]
                   for n, p, k in zip(counts, PROBABILITY, outcomes.T)]), axis=1)
    assert np.isclose(mass.sum(), 1)
    freq = outcomes / counts
    deviations = freq - PROBABILITY
    delta_A = np.einsum("qc,cde->qde", deviations, grams[:, 1]-grams[:, 0])
    delta_b = (deviations * CONTRAST) @ (ATOMS[:, 1]-ATOMS[:, 0])
    T = delta_b - delta_A @ w
    M_sample = M + delta_A
    weights = np.linalg.solve(M_sample, (b+delta_b)[..., None])[..., 0]
    shifts = weights @ QUERY - w @ QUERY
    linear = T @ a
    remainder = shifts - linear
    explicit_remainder = -np.linalg.solve(M_sample, (delta_A @ np.linalg.solve(M, T.T).T[..., None]))[..., 0] @ QUERY
    ceiling = np.linalg.norm(QUERY) * np.linalg.norm(delta_A, 2, axis=(1, 2)) * np.linalg.norm(T, axis=1) / ridge**2
    assert np.allclose(remainder, explicit_remainder, atol=2e-13, rtol=1e-11)
    assert np.all(np.abs(remainder) <= ceiling + 2e-13)
    predicted = variance_by_class / counts
    assert abs(mass @ linear) < 2e-13
    assert np.isclose(mass @ (linear**2), predicted.sum(), atol=2e-13, rtol=2e-12)
    regularization_bias = (w - np.linalg.solve(A, b)) @ QUERY
    sampled_bias = mass @ shifts
    return {
        "ridge": ridge,
        "support_a": int(counts[0]),
        "support_b": int(counts[1]),
        "support_other": int(counts[2]),
        "first_order_variance": float(predicted.sum()),
        "other_class_contribution": float(predicted[2]),
        "exact_margin_variance": float(mass @ ((shifts-sampled_bias)**2)),
        "population_ridge_bias": float(regularization_bias),
        "additional_sampling_bias": float(sampled_bias),
        "max_absolute_remainder": float(np.max(np.abs(remainder))),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    rows = [solve_margin((24, 24, n), ridge) for ridge in (.75, 3.) for n in (4, 8, 16, 32, 64)]
    assert all(row["other_class_contribution"] > 0 for row in rows)
    output = cli.parse_args().output
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
