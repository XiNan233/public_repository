"""Ordinary-target terminal decision diagnostics from public replay outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


def read_terminal(folder):
    with (folder / "model.npz").open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
        state = {name: archive[name] for name in archive.files}
    with (folder / "episodes.jsonl").open(encoding="utf-8") as stream:
        final = None
        for line in stream:
            if line.strip():
                final = line
    if final is None:
        raise ValueError("A terminal episode record is required")
    return state, json.loads(final)


def prepare_operands(exact, rfd):
    for key in ("projection", "normalizer_mean", "normalizer_scale", "known_classes"):
        if not np.array_equal(exact[key], rfd[key]):
            raise ValueError(f"Readouts must share {key}")
    width = exact["projection"].shape[0]
    classes = exact["known_classes"]
    full_gram = np.zeros((width, width))
    reduced_gram = np.zeros_like(full_gram)
    cross = np.empty((width, len(classes)))
    correction = 0.0
    slots = {int(label): i for i, label in enumerate(rfd["head_labels"]) if label >= 0}
    if set(slots) != set(classes):
        raise ValueError("RFD slots must coincide with the active class labels")
    for column, label in enumerate(classes):
        slot = slots[label]
        replay_rows = exact["statistics_phi"][exact["statistics_y"] == label]
        count = len(replay_rows)
        if count == 0 or count != rfd["head_counts"][slot]:
            raise ValueError("Readouts must share positive class supports")
        sketch = rfd["statistics_B"][slot]
        full_gram += (replay_rows.T @ replay_rows) / count
        reduced_gram += (sketch.T @ sketch) / count
        cross[:, column] = replay_rows.sum(axis=0) / count
        np.testing.assert_allclose(cross[:, column], rfd["head_sums"][slot] / count, rtol=1e-10, atol=1e-11)
        correction += float(rfd["statistics_alpha"][slot]) / count
    weights = [state["weight"][:, :len(classes)] for state in (exact, rfd)]
    return full_gram, reduced_gram, cross, correction, *weights


def prepare_queries(exact, episodes, validation, clip):
    first, second = (episode["readouts"]["heldout"] for episode in episodes)
    if episodes[0]["episode"] != episodes[1]["episode"] or first["ids"] != second["ids"] or first["truth"] != second["truth"]:
        raise ValueError("Terminal held-out query positions differ")
    closed = [np.asarray(readout["closed_prediction"]) for readout in (first, second)]
    accepted = np.asarray(first["open_prediction"]) != -1
    for readout, prediction in zip((first, second), closed):
        np.testing.assert_array_equal(readout["open_prediction"], np.where(accepted, prediction, -1))
    samples = validation[np.asarray(first["ids"])]
    q = np.clip((samples.astype(np.float32) - exact["normalizer_mean"]) / exact["normalizer_scale"], -clip, clip)
    projection = exact["projection"]
    width = len(projection)
    converted = q.astype(np.float64)
    phi = np.empty((len(q), width))
    for offset in range(0, width, 32):
        stop = min(offset+32, width)
        phi[:, offset:stop] = np.maximum(converted @ projection[offset:stop].T, 0)
    phi *= np.sqrt(32 / width)
    return phi, np.asarray(first["truth"]), accepted, closed


def ratio(numerator, denominator, tolerance):
    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan),
                     where=denominator > tolerance)


def distribution(values):
    defined = values[np.isfinite(values)]
    return {"positions": len(defined), "p10": None, "median": None, "p90": None} | (
        dict(zip(("p10", "median", "p90"), np.quantile(defined, [.1, .5, .9]))) if len(defined) else {}
    )


def calculate(operands, queries, classes, base_ridge, *, export_positions=False):
    moment, sketch, cross, correction, exact, rfd = operands
    phi, truth, accepted, recorded = queries
    eye = np.eye(moment.shape[0])
    system = sketch + (base_ridge + correction)*eye
    np.testing.assert_allclose((moment + base_ridge*eye) @ exact, cross, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(system @ rfd, cross, rtol=1e-9, atol=1e-10)
    error = moment - sketch
    eigenvalues, vectors = np.linalg.eigh((error + error.T)/2)
    shifted = eigenvalues - correction
    tol = 1e-10 * max(1, float(np.abs(eigenvalues).max()))
    groups = np.r_[0, np.flatnonzero(np.diff(eigenvalues) > tol)+1]
    leading = eigenvalues >= .9*eigenvalues[-1]
    bound = np.linalg.norm(phi, axis=1)*float(np.abs(shifted).max())*np.linalg.norm(cross, 2) / (
        base_ridge*(base_ridge+correction)
    )
    scores, corrected_scores = phi @ exact, phi @ rfd
    raw_change = corrected_scores - scores
    max_change = np.abs(raw_change).max(axis=1)
    winner, changed_winner = scores.argmax(axis=1), corrected_scores.argmax(axis=1)
    np.testing.assert_array_equal(classes[winner], recorded[0])
    np.testing.assert_array_equal(classes[changed_winner], recorded[1])
    rows = np.arange(len(phi))
    scores_without_winner = scores.copy()
    scores_without_winner[rows, winner] = -np.inf
    runner = scores_without_winner.argmax(axis=1)
    margin = scores[rows,winner] - scores[rows,runner]
    flips = winner != changed_winner
    adjoint = np.linalg.solve(system, phi.T).T @ vectors
    raw = phi @ vectors

    def energy(matrix):
        return ratio(np.square(matrix[:,leading]).sum(axis=1), np.square(matrix).sum(axis=1), 1e-28)

    def directional_gap(indices, competitor):
        picked = (exact[:,winner[indices]] - exact[:,competitor[indices]]).T @ vectors
        terms = adjoint[indices] * picked * shifted
        selected = rows[indices]
        first, second = winner[indices], competitor[indices]
        exact_gap = scores[selected, first] - scores[selected, second]
        observed = (corrected_scores[selected, first] - corrected_scores[selected, second]) - exact_gap
        np.testing.assert_allclose(terms.sum(axis=1), observed, rtol=1e-9, atol=1e-10)
        grouped = np.add.reduceat(terms, groups, axis=1)
        directional_mass = np.abs(grouped).sum(axis=1)
        grouped_net = grouped.sum(axis=1)
        metrics = {
            "exact_gap": exact_gap,
            "absolute_net_gap_change": np.abs(observed),
            "signed_gap_change": observed,
            "absolute_directional_mass": directional_mass,
            "cancellation_fraction": ratio(np.abs(grouped_net), directional_mass, 1e-14),
        }
        return metrics, grouped_net

    top_two, runner_net = directional_gap(slice(None), runner)
    against_new_winner, challenger_net = directional_gap(flips, changed_winner)
    gap_diagnostics = {
        "all_exact_top2": top_two,
        "agree_exact_top2": {k: v[~flips] for k, v in top_two.items()},
        "flip_exact_top2": {k: v[flips] for k, v in top_two.items()},
        "flip_exact_vs_rfd_winner": against_new_winner,
    }

    before = accepted & (classes[winner] == truth)
    after = accepted & (classes[changed_winner] == truth)
    if export_positions:
        raw_energy, adjoint_energy = energy(raw), energy(adjoint)
        rank = int(leading.sum())
        records = []
        flip_index = 0
        for i in rows:
            challenger = "agreement"
            if flips[i]:
                challenger = "exact_runner_up" if runner[i] == changed_winner[i] else "other"
            row = dict(
                position=int(i) + 1, rfd_challenger=challenger, accepted=int(accepted[i]),
                correct_acceptance_change=int(after[i]) - int(before[i]),
                moment_score_bound=float(bound[i]), max_score_change=float(max_change[i]),
                dominant_subspace_dimension=rank,
                query_energy_top=float(raw_energy[i]) if np.isfinite(raw_energy[i]) else None,
                adjoint_energy_top=float(adjoint_energy[i]) if np.isfinite(adjoint_energy[i]) else None,
            )
            for prefix, metrics, net, j in (
                ("runner", top_two, runner_net, i),
                ("challenger", against_new_winner, challenger_net, flip_index if flips[i] else None),
            ):
                for key in ("exact_gap", "signed_gap_change", "absolute_directional_mass"):
                    row[f"{prefix}_{key}"] = float(metrics[key][j]) if j is not None else None
                row[f"{prefix}_grouped_signed_change"] = float(net[j]) if j is not None else None
            records.append(row)
            flip_index += int(flips[i])
        return records

    return {
        "positions": len(phi),
        "accepted_positions": int(accepted.sum()),
        "closed_disagreements": int(flips.sum()),
        "accepted_disagreements": int((flips & accepted).sum()),
        "gained_correct_acceptances": int((~before & after).sum()),
        "lost_correct_acceptances": int((before & ~after).sum()),
        "moment_bound_certified": int((margin > 2*bound).sum()),
        "observed_score_certified": int((margin > 2*max_change).sum()),
        "bound_to_shift_ratio": distribution(ratio(bound, max_change, 1e-14)),
        "winner_runner_up_cancellation": distribution(top_two["cancellation_fraction"]),
        "changed_winner_cancellation": distribution(against_new_winner["cancellation_fraction"]),
        "rfd_winner_was_exact_runner_up": int((runner[flips] == changed_winner[flips]).sum()),
        "gap_diagnostics": {
            subset: {key: distribution(value) for key, value in data.items()}
            for subset, data in gap_diagnostics.items()
        },
        "dominant_subspace_dimension": int(leading.sum()),
        "query_energy_top": distribution(energy(raw)),
        "adjoint_query_energy_top": distribution(energy(adjoint)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exact", type=Path, help="Exact replay output directory for one condition")
    parser.add_argument("rfd", type=Path, help="RFD output directory for the same condition")
    parser.add_argument("validation_features", type=Path)
    parser.add_argument("--base-ridge", type=float, default=100)
    parser.add_argument("--clip", type=float, default=6)
    args = parser.parse_args()
    exact, e = read_terminal(args.exact)
    sketch, r = read_terminal(args.rfd)
    features = np.load(args.validation_features, allow_pickle=False)
    with threadpool_limits(limits=1):
        result = calculate(prepare_operands(exact, sketch), prepare_queries(exact, (e, r), features, args.clip),
                           exact["known_classes"], args.base_ridge)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
