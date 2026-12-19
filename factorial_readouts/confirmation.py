"""One full confirmation prediction, fixed eligible/full reductions."""
from collections import Counter
from dataclasses import fields
import importlib.metadata
from pathlib import Path
import platform
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .numerics import require
from .protocol import make_schedule, metrics
from .runtime import initialize, BudgetObserver, Writer, _encode, novelty_scores, array_payload_bytes
from .engine import fit_readouts, fit_dynamic_exact, trajectory_scalars, model_key, EDGES
from .development_analysis import score_edge
from .reductions import prediction_populations, aggregate, comparison_rows, condition_means, factorial_rows
from .data import load_confirmation, public_error
from .policy import load_protocol

def diagnostics(scores, norms, snap, policy, known, truth, accept, tolerance):
    rows = []
    for base in policy["bases"]:
        for name, ref, cand in EDGES:
            if name.startswith("compression"):
                penalty = base+(snap["beta"] if ref == "exact_plus_beta" else 0.)
                bound = snap["eps"]*snap["B_operator"]/penalty**2
            else: bound = snap["beta"]*snap["B_operator"]/(base*(base+snap["beta"]))
            rows.append(dict(edge=name, base=base, reference=model_key(ref, base), candidate=model_key(cand, base),
                coefficient_bound=bound, **score_edge(scores[model_key(ref, base)], scores[model_key(cand, base)],
                    norms, truth, known, accept, bound, tolerance)))
    fd_key = policy["principal_candidate"]
    gamma = policy["corrected_fd_base"]+snap["beta"]
    refs = (("selected_pipeline", policy["principal_reference"], policy["ordinary_exact_anchor"]),
            ("selected_fd_vs_dynamic_classes", "dynamic_classes", snap["dynamic_classes_ridge"]),
            ("selected_fd_vs_dynamic_trace", "dynamic_trace", snap["dynamic_trace_ridge"]))
    for name, reference, penalty in refs:
        shift = penalty-gamma
        zeta = max(abs(snap["E_min"]+shift), abs(snap["E_max"]+shift))
        bound = zeta*snap["B_operator"]/(penalty*gamma)
        rows.append(dict(edge=name, base=None, reference=reference, candidate=fd_key,
            coefficient_bound=bound, reference_ridge=penalty, candidate_effective_ridge=gamma,
            **score_edge(scores[reference], scores[fd_key], norms, truth, known, accept, bound, tolerance)))
    return rows


def update_events(events, ids_seen, raw, predictions, plan, e, seed, delay, policy):
    truth, accept, subjects, ids, eligible = [raw[k] for k in ("truth", "accept", "subjects", "ids", "eligible")]
    primary = np.array([int(c) in set(map(int, plan.arriving))
        and 0 <= e-plan.arrivals[int(c)] < 12 for c in truth])
    candidate = predictions[policy["principal_candidate"]]
    for population in ("full", "eligible"):
        population_keep = np.ones(len(truth), bool) if population == "full" else eligible
        for subject in (7, 8):
            member = population_keep & (subjects == subject)
            qp, qo = member & primary, member & np.isin(truth, plan.old)
            for reference in (policy["principal_reference"], "mean", "dynamic_classes", "dynamic_trace"):
                key = (seed, delay, population, subject, reference)
                count = events.setdefault(key, Counter()); unique = ids_seen.setdefault(key, {"primary": set(), "old": set()})
                other = predictions[reference]
                ca, cb = (candidate == truth) & accept, (other == truth) & accept
                oa, ob = candidate == truth, other == truth
                count["primary_opportunities"] += int(qp.sum())
                count["primary_wins"] += int(np.sum(qp & ca & ~cb)); count["primary_losses"] += int(np.sum(qp & ~ca & cb))
                count["old_opportunities"] += int(qo.sum())
                count["old_wins"] += int(np.sum(qo & oa & ~ob)); count["old_losses"] += int(np.sum(qo & ~oa & ob))
                unique["primary"].update(map(int, ids[qp])); unique["old"].update(map(int, ids[qo]))


def episode(state, X, y, V, v, subjects, eligible, plan, config, policy, seed, delay,
            e, observer, cache, snap, events, ids_seen):
    observer.check(); points, labels, ids, receipts = [], [], [], []
    for j in np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == e)):
        i = int(state.pending_ids[j]); label = None if y[i] in plan.permanent else int(y[i])
        channel = "calibration" if state.pending_calibration[j] else "train"
        receipts.append(dict(id=i, label=label, channel=channel, due=e, delivered_at=e))
        if label is not None and channel == "calibration": state.add_calibration(state.pending_X[j:j+1], [label], [i])
        elif label is not None: points.append(state.pending_X[j].copy()); labels.append(label); ids.append(i)
        state.pending_X[j].fill(0); state.pending_ids[j] = state.pending_due[j] = -1; state.pending_calibration[j] = 0
    if e == 0: ids = plan.warm_train.tolist(); tx, ty = state.transform(X[ids]), y[ids]
    else: tx = np.asarray(points, np.float32).reshape(-1, 135); ty = np.asarray(labels, np.int64)
    state.moments.update(tx, ty); known = state.known
    nq = max(len(plan.evaluations[e]), len(plan.streams[e]), len(tx))
    observer.visible(array_payload_bytes(state)+12*1024**2+8*nq*(135+3*128)
        +8*32*len(known)*135*5+8*128**2*24+8*nq*len(known)*15*2,
        "Full-panel confirmation known numerical work; not process RSS")
    if len(ty):
        phi, _ = state.head.features(tx, observer, 128); state.head.update_phi(phi, ty, known, observer)
        fresh = state.head.snapshot(known, observer, config["geometry_scaled_tolerance"])
        fresh["warm_K"] = len(known) if snap is None else snap["warm_K"]
        fresh["warm_trace_A"] = fresh["trace_A"] if snap is None else snap["warm_trace_A"]
        snap = fresh
        cache = fit_readouts(snap, policy["bases"], observer)
        dynamic = fit_dynamic_exact(snap["A"], snap["B"], policy["ordinary_exact_anchor"], len(known),
                                   snap["warm_K"], snap["trace_A"], snap["warm_trace_A"], observer)
        cache.update(dynamic)
        snap["dynamic_classes_ridge"] = dynamic["dynamic_classes"]["effective_ridge"]
        snap["dynamic_trace_ridge"] = dynamic["dynamic_trace"]["effective_ridge"]
        observer.add("shared_statistic_updates")
    require(cache is not None and list(cache) == policy["model_order"]
            and np.array_equal(known, snap["known"]), "Only frozen policies on the same received prefix")
    legal = {int(c): int(n) for c, n in zip(state.moments.labels, state.moments.counts) if n > 0}
    require(legal == dict(zip(map(int, known), snap["counts"])), "Common density/readout received support")
    cal = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known)
    require(cal.any(), "Eligible original TRAIN-side CAL required")
    cal_scores = novelty_scores(state, state.calibration_X[cal])
    threshold = float(np.quantile(cal_scores, .9))
    row = dict(seed=seed, delay=delay, episode=e, known=known.tolist(), train_ids=ids, receipts=receipts,
        threshold=threshold, models={key: {} for key in cache}, diagnostics=[],
        mechanism=trajectory_scalars(snap, policy["bases"]),
        dynamic_ridges={key: cache[key]["effective_ridge"] for key in ("dynamic_classes", "dynamic_trace")})
    packet = dict(known=known.copy(), model_order=np.asarray(list(cache), dtype="U40"),
        A=snap["A"], low=snap["low"], B=snap["B"], beta=np.asarray(snap["beta"]),
        threshold=np.asarray(threshold))
    for scope, features, truth, index in (("heldout", V, v, plan.evaluations[e]), ("stream", X, y, plan.streams[e])):
        transformed = state.transform(features[index]); true = truth[index]
        novelty = novelty_scores(state, transformed); accept = novelty <= threshold
        phi, _ = state.head.features(transformed, observer, 128); norms = np.linalg.norm(phi, axis=1)
        scores, predictions = {}, {}
        for key, model in cache.items():
            score = phi @ model["W"]; require(np.isfinite(score).all(), "Finite full-panel scores")
            closed = known[score.argmax(1)]; opened = np.where(accept, closed, -1)
            scores[key], predictions[key] = score, closed
            if scope == "heldout":
                row["models"][key].update(prediction_populations(true, closed, opened, novelty,
                    index, subjects[index], eligible[index], known, plan, e, config))
            else: row["models"][key]["stream"] = metrics(true, closed, novelty, threshold, known, plan, e)[0]
            observer.add("actual_score_matrix_products")
        if scope == "heldout":
            cohorts = [("full", None, np.ones(len(true), bool)), ("eligible", None, eligible[index])]
            cohorts += [(pop, subject, (subjects[index] == subject) & (np.ones(len(true), bool) if pop == "full" else eligible[index]))
                        for pop in ("full", "eligible") for subject in (7, 8)]
            for pop, subject, use in cohorts:
                rows = diagnostics({key: value[use] for key, value in scores.items()}, norms[use], snap,
                    policy, known, true[use], accept[use], config["diagnostic_tolerance"])
                row["diagnostics"].extend(dict(scope="heldout", population=pop, subject=subject, **r) for r in rows)
            update_events(events, ids_seen, dict(truth=true, accept=accept, subjects=subjects[index],
                ids=index, eligible=eligible[index]), predictions, plan, e, seed, delay, policy)
            packet["heldout_subjects"] = subjects[index].copy(); packet["heldout_eligible"] = eligible[index].copy()
        else:
            row["diagnostics"].extend(dict(scope="stream", population="same_original_stream", subject=None, **r)
                for r in diagnostics(scores, norms, snap, policy, known, true, accept, config["diagnostic_tolerance"]))
        packet.update({scope+"_scores": np.stack([scores[key] for key in cache]), scope+"_ids": index.copy(),
            scope+"_truth": true.copy(), scope+"_accept": accept, scope+"_novelty": novelty, scope+"_phi_norms": norms})
    offered = plan.queries[e]; free = np.flatnonzero(state.pending_ids < 0)[:len(offered)]
    require(len(free) == len(offered), "Fixed due-first queue capacity")
    state.pending_X[free] = state.transform(X[offered]); state.pending_ids[free], state.pending_due[free] = offered, e+delay
    state.pending_calibration[free] = np.isin(offered, plan.calibration_queries[e])
    row["queries"] = offered.tolist()
    row["retained_array_bytes"] = array_payload_bytes(state)+sum(m["W"].nbytes for m in cache.values())
    return row, packet, cache, snap

def confirm(data_path, output, protocol_path=None, max_seconds=None):
    policy = load_protocol(protocol_path); config = policy["confirmation_parameters"]
    seconds = config["max_seconds"] if max_seconds is None else max_seconds
    require(0 < seconds <= config["max_seconds"], "Only pre-run wall tightening")
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    writer, observer = Writer(output, config), BudgetObserver(seconds, config)
    start, cpu = time.perf_counter(), time.process_time(); summaries, people, age_rows = [], [], []
    events, ids_seen = {}, {}
    try:
        writer.json("study_protocol.json", policy)
        writer.json("environment.json", dict(python=platform.python_version(),
            dependencies={n: importlib.metadata.version(n) for n in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
            numeric_workers=1, threads=1, GPU=0))
        X, y, V, v, subjects, eligible, support, schema = load_confirmation(data_path, config, observer)
        writer.json("data_schema.json", schema); writer.csv("person_activity_support_38_groups.csv", support)
        with threadpool_limits(limits=1):
            for seed in config["seeds"]:
                plan = make_schedule(y, v, config, seed)
                writer.json(f"seed_{seed}/schedule.json", {f.name: getattr(plan, f.name) for f in fields(plan)})
                for delay in config["delays"]:
                    state = initialize(X, y, plan, config, seed, delay); cache = snap = None; rows = []
                    observer.add("shared_statistic_initializations"); observer.add("random_projection_draws")
                    for e in range(20):
                        with observer.timed("full_prediction_and_both_fixed_reductions"):
                            row, packet, cache, snap = episode(state, X, y, V, v, subjects, eligible, plan,
                                config, policy, seed, delay, e, observer, cache, snap, events, ids_seen)
                        stem = f"seed_{seed}/delay_{delay}/episode_{e:02d}"
                        writer.scores(stem+"_scores.npz", packet); writer.json(stem+".json", row)
                        for model in policy["model_order"]:
                            for population in ("eligible", "full"):
                                for subject in (7, 8):
                                    for cell in row["models"][model][population]["persons"][str(subject)]["primary_cells"]:
                                        age_rows.append(dict(seed=seed, delay=delay, population=population,
                                            subject=subject, model=model, **cell))
                        rows.append(row); observer.add("protocol_episodes"); observer.check()
                    for model in policy["model_order"]:
                        a, b = aggregate(rows, model, plan, config, dict(seed=seed, delay=delay))
                        summaries.extend(a); people.extend(b)
                    del state, rows, cache, snap
        writer.csv("all_frozen_policy_endpoints.csv", summaries); writer.csv("person_endpoints.csv", people)
        writer.csv("shared_opportunity_age_partitions.csv", age_rows)
        comparisons = comparison_rows(summaries, people, policy, config)
        writer.csv("principal_and_baseline_tradeoffs.csv", comparisons)
        writer.csv("person_condition_averaged_tradeoffs.csv", condition_means(comparisons, policy, config))
        writer.csv("same_base_factorial_paths_and_interactions.csv", factorial_rows(summaries, people, policy, config))
        event_rows = []
        for key, counts in sorted(events.items()):
            seed, delay, population, subject, reference = key
            event_rows.append(dict(seed=seed, delay=delay, population=population, subject=subject,
                candidate=policy["principal_candidate"], reference=reference, **{name: int(counts[name]) for name in
                    ("primary_opportunities", "primary_wins", "primary_losses", "old_opportunities", "old_wins", "old_losses")},
                primary_net_events=counts["primary_wins"]-counts["primary_losses"],
                old_net_events=counts["old_wins"]-counts["old_losses"],
                primary_unique_segments=len(ids_seen[key]["primary"]), old_unique_segments=len(ids_seen[key]["old"]),
                unit="person", seed_delay_age_segment_are_not_extra_persons=True))
        writer.csv("person_paired_net_events.csv", event_rows)
        totals = []
        for population in ("eligible", "full"):
            for subject in (7, 8):
                for reference in (policy["principal_reference"], "mean", "dynamic_classes", "dynamic_trace"):
                    keys = [(seed, delay, population, subject, reference) for seed in config["seeds"] for delay in config["delays"]]
                    require(all(key in events for key in keys), "All person event conditions retained")
                    count = sum((events[key] for key in keys), Counter())
                    totals.append(dict(population=population, subject=subject, candidate=policy["principal_candidate"],
                        reference=reference, **{name: int(count[name]) for name in
                            ("primary_opportunities", "primary_wins", "primary_losses", "old_opportunities", "old_wins", "old_losses")},
                        primary_net_events=count["primary_wins"]-count["primary_losses"],
                        old_net_events=count["old_wins"]-count["old_losses"],
                        primary_unique_segments=len(set().union(*(ids_seen[key]["primary"] for key in keys))),
                        old_unique_segments=len(set().union(*(ids_seen[key]["old"] for key in keys))),
                        protocol_conditions=6, persons=1, repeated_events_are_not_independent_persons=True))
        writer.csv("person_condition_event_totals.csv", totals)
        require(len(summaries) == 12*policy["models_per_prefix"] and len(people) == 24*policy["models_per_prefix"]
                and observer.counts["protocol_episodes"] == 120, "Complete frozen confirmation only; no support/cell dropping")
        observer.check()
        writer.json("completion.json", dict(status="complete_frozen_confirmation", input_role="confirmation_only",
            policies_per_prefix=policy["models_per_prefix"], estimator_trajectories=6*policy["models_per_prefix"],
            shared_statistic_trajectories=6, independent_person_groups=2, heldout_selection=False,
            primary_population="eligible", full_population="fixed_prediction_sensitivity",
            operation_counts=dict(observer.counts), stage_wall_seconds=dict(observer.seconds),
            logical_work_bytes=dict(observer.work_bytes), file_bytes_before_receipt=writer.file_bytes,
            uncompressed_packet_bytes=writer.score_member_bytes, wall_seconds=time.perf_counter()-start,
            worker_CPU_seconds=time.process_time()-cpu, physical_IO_energy_full_process_peak_measured=False))
    except Exception as exc:
        with (output/"failure.json").open("x", encoding="utf-8") as stream:
            stream.write(_encode(dict(status="incomplete", error=type(exc).__name__, message=public_error(exc, data_path, output),
                operation_counts=dict(observer.counts), stage_wall_seconds=dict(observer.seconds),
                logical_work_bytes=dict(observer.work_bytes), output_bytes=writer.file_bytes,
                wall_seconds=time.perf_counter()-start, CPU_seconds=time.process_time()-cpu,
                partial_outputs_preserved=True, no_retry_or_rescue=True)))
        raise
    return output

