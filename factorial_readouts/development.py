"""Complete development grid and two fixed cached-prefix Exact dynamics."""
from collections import Counter
from dataclasses import fields
from fractions import Fraction
import importlib.metadata
from pathlib import Path
import platform
import time
import numpy as np
from threadpoolctl import threadpool_limits
from . import VERSION
from .numerics import require
from .protocol import make_schedule, metrics
from .runtime import initialize, BudgetObserver, Writer, _encode, novelty_scores, array_payload_bytes
from .engine import fit_readouts, fit_dynamic_exact, model_key, trajectory_scalars
from .development_analysis import (aggregate_model, all_edge_diagnostics, primary_cells,
    factorial_rows, select_development, baseline_rows, summarize_factorial, subject_observations,
    baseline_references, practical_summaries)
from .data import load_development, public_error
from .configuration import development_config

def protocol_config(design):
    return dict(episodes=design["episodes"],
        arrival_episodes=design["arrival_episodes"], warm_train_per_class=design["warm_train_per_class"],
        warm_calibration_per_class=design["warm_calibration_per_class"],
        stream_rows_per_class=design["stream_rows_per_class"],
        queries_per_episode=design["queries_per_episode"],
        evaluation_rows_per_class=design["evaluation_rows_per_class"])


def episode(state, X, y, V, v, validation_subjects, plan, design, seed, delay, e, observer, cache, snap):
    observer.check()
    points, labels, ids, receipts = [], [], [], []
    for j in np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == e)):
        i = int(state.pending_ids[j]); label = None if y[i] in plan.permanent else int(y[i])
        channel = "calibration" if state.pending_calibration[j] else "train"
        receipts.append(dict(id=i, label=label, channel=channel, due=e, delivered_at=e))
        if label is not None and channel == "calibration":
            state.add_calibration(state.pending_X[j:j+1], [label], [i])
        elif label is not None:
            points.append(state.pending_X[j].copy()); labels.append(label); ids.append(i)
        state.pending_X[j].fill(0); state.pending_ids[j] = state.pending_due[j] = -1
        state.pending_calibration[j] = 0
    if e == 0:
        ids = plan.warm_train.tolist(); tx, ty = state.transform(X[ids]), y[ids]
    else:
        tx = np.asarray(points, np.float32).reshape(-1, X.shape[1]); ty = np.asarray(labels, np.int64)
    state.moments.update(tx, ty)
    known = state.known
    # Include the retained per-class exact Grams and shared multi-head cache,
    # which are larger than a single canonical head.  This is a conservative
    # known numerical-work estimate, not process RSS or physical input residency.
    p, D, K = design["projection_width"], X.shape[1], len(known)
    nq = max(len(tx), len(plan.evaluations[e]), len(plan.streams[e]))
    cached = 0 if cache is None else sum(m["W"].nbytes for m in cache.values())
    observer.visible(array_payload_bytes(state)+cached+12*1024**2
        +8*nq*(D+3*p)+8*32*K*D*5+8*p*p*24,
        "shared_factorial_statistics_solves_density_projection_work")
    if len(ty):
        with observer.timed("shared_features_and_statistics"):
            phi, _ = state.head.features(tx, observer, design["projection_width"])
            state.head.update_phi(phi, ty, known, observer)
            new_snap = state.head.snapshot(known, observer, design["geometry_scaled_tolerance"])
            new_snap["warm_K"] = len(known) if snap is None else snap["warm_K"]
            new_snap["warm_trace_A"] = new_snap["trace_A"] if snap is None else snap["warm_trace_A"]
            require(new_snap["warm_trace_A"] > 0, "Positive warm trace required for fixed dynamic policy; no fallback")
            snap = new_snap
        with observer.timed("factorial_head_solves"):
            cache = fit_readouts(snap, design["ridge_grid"], observer)
        observer.add("shared_statistic_updates")
    require(cache is not None and np.array_equal(snap["known"], known), "Shared cached models match the accessible prefix")
    density_counts = {int(c): int(n) for c, n in zip(state.moments.labels, state.moments.counts) if n > 0}
    require(density_counts == dict(zip(map(int, known), snap["counts"])), "Shared head/density receipt support")
    eligible = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known)
    require(eligible.any(), "Original positive CAL required")
    calibration_scores = novelty_scores(state, state.calibration_X[eligible])
    threshold = float(np.quantile(calibration_scores, design["known_rejection_quantile"]))
    model_keys = list(cache)
    row = dict(seed=seed, delay=delay, episode=e, known=known.tolist(), train_ids=ids,
        received_labels=receipts, calibration_ids=state.calibration_ids[eligible].tolist(),
        threshold=threshold, model_order=model_keys, models={key: {} for key in model_keys},
        mechanism=trajectory_scalars(snap, design["ridge_grid"]), diagnostics=[], baseline_disagreements=[])
    packet = dict(known=known.copy(), model_order=np.asarray(model_keys, dtype="U40"),
        A=snap["A"], low=snap["low"], B=snap["B"], beta=np.asarray(snap["beta"]),
        counts=np.asarray(snap["counts"], np.int64), trace_A=np.asarray(snap["trace_A"]),
        warm_K=np.asarray(snap["warm_K"], np.int64), warm_trace_A=np.asarray(snap["warm_trace_A"]),
        threshold=np.asarray(threshold))
    for scope, features, truth, idx in (("heldout", V, v, plan.evaluations[e]),
                                        ("stream", X, y, plan.streams[e])):
        transformed = state.transform(features[idx]); true = truth[idx]
        novelty = novelty_scores(state, transformed); accepted = novelty <= threshold
        projected, _ = state.head.features(transformed, observer, design["projection_width"])
        scores, predictions = {}, {}
        for key, model in cache.items():
            score = projected @ model["W"]
            require(np.isfinite(score).all(), "Finite actual model score matrix")
            closed = known[score.argmax(1)]
            measured, opened = metrics(true, closed, novelty, threshold, known, plan, e)
            row["models"][key][scope] = measured
            if scope == "heldout":
                row["models"][key]["primary_cells"] = primary_cells(true, opened, plan, e, design["primary_ages"])
                row["models"][key]["subjects"] = subject_observations(true, closed, opened, idx,
                    validation_subjects[idx], plan, e, design)
            scores[key], predictions[key] = score, closed
            observer.add("actual_score_matrix_products")
        edges = all_edge_diagnostics(scores, projected, snap, design["ridge_grid"], true,
                                     accepted, design["diagnostic_tolerance"])
        observer.add("diagnostic_query_scope_rows", len(true))
        observer.add("pairwise_score_diagnostic_rows", len(true)*4*len(design["ridge_grid"]))
        row["diagnostics"].extend(dict(scope=scope, **item) for item in edges)
        for key in model_keys:
            for reference in (model_key("exact", design["fixed_ridge_baseline"]), "mean"):
                changed = predictions[key] != predictions[reference]
                row["baseline_disagreements"].append(dict(scope=scope, model=key, reference=reference,
                    n=len(true), disagreement_n=int(changed.sum()),
                    accepted_disagreement_n=int(np.sum(changed & accepted))))
        packet.update({scope+"_scores": np.stack([scores[key] for key in model_keys]),
                       scope+"_ids": idx.copy(), scope+"_truth": true.copy(),
                       scope+"_accepted": accepted, scope+"_novelty": novelty,
                       scope+"_phi_norms": np.linalg.norm(projected, axis=1),
                       scope+"_phi": projected})
        if scope == "heldout": packet["heldout_subjects"] = validation_subjects[idx].copy()
    offers = plan.queries[e]; free = np.flatnonzero(state.pending_ids < 0)[:len(offers)]
    require(len(free) == len(offers), "Original delayed queue capacity")
    state.pending_X[free] = state.transform(X[offers])
    state.pending_ids[free], state.pending_due[free] = offers, e+delay
    state.pending_calibration[free] = np.isin(offers, plan.calibration_queries[e])
    row.update(queries=offers.tolist(), pending=int(np.sum(state.pending_ids >= 0)),
        shared_state_array_bytes=array_payload_bytes(state),
        cached_coefficient_array_bytes=sum(m["W"].nbytes for m in cache.values()),
        resource_scope="Shared factorial research implementation; not independent per-method deployment cost")
    return row, packet, cache, snap


def dynamic_postprocess(writer, plans, design, anchor, observer):
    """Two fixed exact policies on cached prefixes, with per-person net events."""
    summary, events, unique = [], {}, {}
    references = baseline_references(design, anchor)
    for seed in design["seeds"]:
        plan = plans[seed]
        for delay in design["delays"]:
            rows = []
            for e in range(design["episodes"]):
                observer.check()
                stem = f"seed_{seed}/delay_{delay}/episode_{e:02d}"
                path = writer.folder/(stem+"_scores.npz")
                # This is retained output from this same run, never a fresh
                # feature/TRAIN/model input or a replay/statistic update.
                with np.load(path, allow_pickle=False) as stored:
                    data = {key: stored[key] for key in stored.files}
                observer.add("retained_prefix_packet_loads")
                observer.work_bytes["retained_prefix_compressed_bytes_read"] += path.stat().st_size
                observer.work_bytes["retained_prefix_member_bytes_decoded"] += sum(v.nbytes for v in data.values())
                known = data["known"]; threshold = float(data["threshold"])
                policies = fit_dynamic_exact(data["A"], data["B"], anchor, len(known),
                    int(data["warm_K"]), float(data["trace_A"]), float(data["warm_trace_A"]), observer)
                row = dict(seed=seed, delay=delay, episode=e, anchor=anchor,
                    models={key: {} for key in policies},
                    dynamic_rules={key: dict(anchor=model["anchor"], effective_ridge=model["effective_ridge"],
                        scale=model["scale"], solve=model["solve"]) for key, model in policies.items()},
                    no_TRAIN_reread_or_statistics_update=True)
                packet = dict(known=known, model_order=np.asarray(list(policies), dtype="U40"))
                for scope in ("heldout", "stream"):
                    true, novelty = data[scope+"_truth"], data[scope+"_novelty"]
                    ids, phi = data[scope+"_ids"], data[scope+"_phi"]
                    accepted = data[scope+"_accepted"]
                    all_predictions = {str(key): known[score.argmax(1)] for key, score in
                        zip(data["model_order"], data[scope+"_scores"])}
                    scores = []
                    for key, model in policies.items():
                        score = phi @ model["W"]; closed = known[score.argmax(1)]
                        require(np.isfinite(score).all(), "Finite dynamic exact cached-prefix scores")
                        measured, opened = metrics(true, closed, novelty, threshold, known, plan, e)
                        row["models"][key][scope] = measured
                        if scope == "heldout":
                            row["models"][key]["primary_cells"] = primary_cells(true, opened, plan, e, design["primary_ages"])
                            row["models"][key]["subjects"] = subject_observations(true, closed, opened, ids,
                                data["heldout_subjects"], plan, e, design)
                        all_predictions[key] = closed; scores.append(score)
                        observer.add("dynamic_exact_score_matrix_products")
                    packet[scope+"_scores"] = np.stack(scores)
                    packet[scope+"_ids"] = ids
                    if scope == "heldout":
                        subjects = data["heldout_subjects"]
                        primary = np.array([int(c) in set(map(int, plan.arriving))
                            and 0 <= e-plan.arrivals[int(c)] < design["primary_ages"] for c in true])
                        for subject in design["development_validation_subjects"]:
                            qp = primary & (subjects == subject)
                            qo = np.isin(true, plan.old) & (subjects == subject)
                            for key, closed in all_predictions.items():
                                for ref in references:
                                    other = all_predictions[ref]
                                    index = (seed, delay, subject, key, ref)
                                    count = events.setdefault(index, Counter())
                                    source = unique.setdefault(index, {"primary": set(), "old": set()})
                                    ca, cb = (closed == true) & accepted, (other == true) & accepted
                                    oa, ob = closed == true, other == true
                                    count["primary_event_opportunities"] += int(qp.sum())
                                    count["primary_event_wins"] += int(np.sum(qp & ca & ~cb))
                                    count["primary_event_losses"] += int(np.sum(qp & ~ca & cb))
                                    count["old_closed_event_opportunities"] += int(qo.sum())
                                    count["old_closed_event_wins"] += int(np.sum(qo & oa & ~ob))
                                    count["old_closed_event_losses"] += int(np.sum(qo & ~oa & ob))
                                    source["primary"].update(map(int, ids[qp])); source["old"].update(map(int, ids[qo]))
                writer.scores(stem+"_dynamic_scores.npz", packet)
                writer.json(stem+"_dynamic.json", row)
                rows.append(row)
            for key in ("dynamic_classes", "dynamic_trace"):
                summary.append(dict(seed=seed, delay=delay, anchor=anchor,
                                    **aggregate_model(rows, key, plan, design)))
    paired = []
    for index, counts in sorted(events.items()):
        seed, delay, subject, model, reference = index
        paired.append(dict(seed=seed, delay=delay, subject=subject, model=model, reference=reference,
            **dict(counts), primary_net_events=counts["primary_event_wins"]-counts["primary_event_losses"],
            old_closed_net_events=counts["old_closed_event_wins"]-counts["old_closed_event_losses"],
            primary_unique_segments=len(unique[index]["primary"]), old_unique_segments=len(unique[index]["old"]),
            n_persons=2, unit="person", protocol_seed_and_delay_are_repeated_conditions=True,
            event_counts_are_repeated_prediction_opportunities_not_independent_subjects=True))
    return summary, paired

def develop(data_path, output, max_seconds=None):
    design = development_config()
    seconds = design["max_seconds"] if max_seconds is None else max_seconds
    require(0 < seconds <= design["max_seconds"], "Positive wall ceiling within the study defaults")
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    writer = Writer(output, design); observer = BudgetObserver(seconds, design)
    start, cpu_start = time.perf_counter(), time.process_time()
    summary, plans = [], {}
    try:
        writer.json("design.json", design)
        writer.json("environment.json", dict(version=VERSION, python=platform.python_version(),
            dependencies={key: importlib.metadata.version(key) for key in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
            threads=1, GPU=0, input_scope="train and development feature/label/subject arrays"))
        with observer.timed("development_input_load"):
            X, y, V, v, validation_subjects, identity = load_development(data_path, design, observer)
        writer.json("data_schema.json", identity)
        cfg = protocol_config(design)
        with threadpool_limits(limits=1):
            for seed in design["seeds"]:
                plan = make_schedule(y, v, cfg, seed); plans[seed] = plan
                writer.json(f"seed_{seed}/schedule.json", {f.name: getattr(plan, f.name) for f in fields(plan)})
                for delay in design["delays"]:
                    state = initialize(X, y, plan, design, seed, delay)
                    observer.add("shared_statistic_initializations")
                    observer.add("random_projection_draws")
                    rows, cache, snap = [], None, None
                    for e in range(design["episodes"]):
                        with observer.timed("whole_protocol_episode"):
                            row, packet, cache, snap = episode(state, X, y, V, v, validation_subjects, plan, design,
                                seed, delay, e, observer, cache, snap)
                        folder = f"seed_{seed}/delay_{delay}/episode_{e:02d}"
                        with observer.timed("score_packet_encoding_write"):
                            writer.scores(folder+"_scores.npz", packet)
                        writer.json(folder+".json", row)
                        rows.append(row); observer.add("protocol_episodes")
                        observer.check()
                    for key in cache:
                        summary.append(dict(seed=seed, delay=delay, **aggregate_model(rows, key, plan, design)))
                    writer.json(f"seed_{seed}/delay_{delay}/state_accounting.json", dict(
                        maximum_shared_array_bytes=max(r["shared_state_array_bytes"]+r["cached_coefficient_array_bytes"] for r in rows),
                        mean_shared_array_bytes=sum(r["shared_state_array_bytes"]+r["cached_coefficient_array_bytes"] for r in rows)/len(rows),
                        scope="Shared retained array backing at 20 episode-end observations only; not whole-state restored/serialized charge or process RAM"))
                    del state, rows, cache, snap
        del X, y, V, v, validation_subjects
        require(len(summary) == 198, "Complete four-arm grid plus Mean before selecting the dynamic anchor")
        selection = select_development(summary, design)
        writer.json("development_selection.json", selection)
        # These two rules consume only the already recorded prefix packets.
        # They never reread TRAIN, update statistics, or select their own anchors.
        with threadpool_limits(limits=1), observer.timed("two_fixed_dynamic_exact_cached_prefix_postprocess"):
            dynamic, subject_pairs = dynamic_postprocess(writer, plans, design,
                selection["dynamic_exact_anchor"], observer)
        summary.extend(dynamic)
        subject_lookup = {(r["seed"], r["delay"], r["model"], s["subject"]): s
                          for r in summary for s in r["subjects"]}
        for pair in subject_pairs:
            a = subject_lookup[pair["seed"], pair["delay"], pair["model"], pair["subject"]]
            b = subject_lookup[pair["seed"], pair["delay"], pair["reference"], pair["subject"]]
            pair["primary_macro_difference"] = None if a["primary"] is None or b["primary"] is None else float(
                Fraction(int(a["primary_n"]), int(a["primary_d"]))-Fraction(int(b["primary_n"]), int(b["primary_d"])))
            pair["old_closed_accuracy_difference"] = None if a["old_accuracy"] is None or b["old_accuracy"] is None else a["old_accuracy"]-b["old_accuracy"]
            pair["additional_missing_support"] = bool(a["missing_class_ages"] or b["missing_class_ages"])
        writer.csv("all_ridge_endpoints.csv", summary)
        factorial = factorial_rows(summary, design)
        writer.csv("factorial_paths_and_interactions.csv", factorial)
        writer.csv("factorial_complete_summaries.csv", summarize_factorial(factorial, design))
        baselines = baseline_rows(summary, design, selection["dynamic_exact_anchor"])
        writer.csv("fixed_ridge_mean_selected_and_dynamic_baselines.csv", baselines)
        writer.csv("development_practical_tradeoffs.csv", practical_summaries(baselines, design))
        writer.csv("subject_paired_event_counts.csv", subject_pairs)
        writer.csv("subject_endpoints.csv", [dict(seed=r["seed"], delay=r["delay"], model=r["model"], **s)
            for r in summary for s in r["subjects"]])
        require(len(summary) == 210 and observer.counts["protocol_episodes"] == 120,
                "Complete predeclared development grid required; no failed-cell dropping")
        observer.check()
        writer.json("completion.json", dict(status="complete_development_only", version=VERSION,
            estimator_trajectories=len(summary), shared_statistic_trajectories=6,
            operation_counts=dict(observer.counts), stage_wall_seconds=dict(observer.seconds),
            logical_work_bytes=dict(observer.work_bytes), output_file_bytes_before_receipt=writer.file_bytes,
            known_numerical_workspace_bound_bytes=observer.workspace_bound_bytes,
            uncompressed_score_member_payload_bytes=writer.score_member_bytes,
            observed_wall_seconds=time.perf_counter()-start, process_CPU_seconds=time.process_time()-cpu_start,
            confirmation_performed=False, physical_IO_energy_process_peak_measured=False,
            interpretation="Factorial development evidence; no unique attribution, new algorithm, or universal superiority claim"))
    except Exception as exc:
        # Preserve every partial file and cost.  There is no resume/retry branch.
        text = _encode(dict(status="incomplete", error=type(exc).__name__, message=public_error(exc, data_path, output),
            operation_counts=dict(observer.counts), stage_wall_seconds=dict(observer.seconds),
            logical_work_bytes=dict(observer.work_bytes), completed_endpoint_rows=len(summary),
            output_file_bytes=writer.file_bytes, uncompressed_score_payload_bytes=writer.score_member_bytes,
            wall_seconds=time.perf_counter()-start, CPU_seconds=time.process_time()-cpu_start,
            partial_outputs_preserved=True, retry_permitted_by_code=False))
        with (output/"failure.json").open("x", encoding="utf-8") as stream: stream.write(text)
        raise
    return output

