"""Prespecified class arrivals, label offers and evaluation populations."""
from dataclasses import dataclass
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

@dataclass(slots=True)
class Schedule:
    old: np.ndarray
    arriving: np.ndarray
    permanent: np.ndarray
    arrivals: dict
    warm_train: np.ndarray
    warm_calibration: np.ndarray
    streams: list
    evaluations: list
    queries: list
    calibration_queries: list


def schedule(train_y, validation_y, settings, dataset, seed):
    labels = np.unique(train_y)
    if len(labels) < 10 or len(labels) % 5 or (not np.array_equal(labels, np.unique(validation_y))):
        raise ValueError('Class-rich closure needs the declared complete class vocabulary')
    roles = np.random.default_rng(seed).permutation(labels)
    n = len(labels) // 5
    old, arriving, permanent = (roles[:n], roles[n:4 * n], roles[4 * n:])
    arrivals = {int(c): 0 for c in np.concatenate((old, permanent))}
    for group, e in zip(np.array_split(arriving, 3), settings['arrival_episodes']):
        arrivals.update({int(c): int(e) for c in group})
    warm, cal, streams, evaluations, queries, channels = ([], [], [], [], [], [])
    pools, panels = ({}, {})
    for c in labels:
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(c), 58011]))
        pool = rng.permutation(np.flatnonzero(train_y == c))
        start = 0
        if c in old:
            a, b = (settings['warm_train_per_class'], settings['warm_calibration_per_class'])
            warm += pool[:a].tolist()
            cal += pool[a:a + b].tolist()
            start = a + b
        used = (settings['episodes'] - arrivals[int(c)]) * settings['stream_rows_per_class'][dataset]
        if start + used > len(pool):
            raise ValueError(f'Insufficient TRAIN rows for class {c}: {start + used} > {len(pool)}')
        pools[int(c)] = pool[start:start + used]
        evaluation = rng.permutation(np.flatnonzero(validation_y == c))
        if len(evaluation) < settings['evaluation_rows_per_class']:
            raise ValueError('Insufficient validation panel')
        panels[int(c)] = evaluation[:settings['evaluation_rows_per_class']]
    for e in range(settings['episodes']):
        stream, panel = ([], [])
        for c in labels:
            start = arrivals[int(c)]
            if e >= start:
                m = settings['stream_rows_per_class'][dataset]
                stream += pools[int(c)][(e - start) * m:(e - start + 1) * m].tolist()
                panel += panels[int(c)].tolist()
        rng = np.random.default_rng(np.random.SeedSequence([seed, e, 58012]))
        stream = rng.permutation(np.asarray(stream, np.int64))
        q = settings['queries_per_episode'][dataset]
        offers = rng.choice(stream, q, replace=False)
        streams.append(stream)
        evaluations.append(np.asarray(panel, np.int64))
        queries.append(offers)
        channels.append(offers[:q // 4].copy())
    result = Schedule(old, arriving, permanent, arrivals, np.asarray(warm, np.int64), np.asarray(cal, np.int64), streams, evaluations, queries, channels)
    seen = np.concatenate([result.warm_train, result.warm_calibration, *streams])
    if len(np.unique(seen)) != len(seen):
        raise AssertionError('A stream/warm feature was repeated')
    return result


def metrics(truth, closed, score, threshold, known, plan, episode):
    truth, closed, score = (np.asarray(truth), np.asarray(closed), np.asarray(score))
    opened = np.where(score > threshold, -1, closed)
    unknown = ~np.isin(truth, known)
    target = np.where(unknown, -1, truth)
    arriving = [int(c) for c in plan.arriving if episode >= plan.arrivals[int(c)]]
    active_new = np.isin(truth, plan.arriving) & np.isin(truth, known)
    permanent = np.isin(truth, plan.permanent)
    old = np.isin(truth, plan.old)

    def f1(labels):
        return float(f1_score(truth, opened, labels=labels, average='macro', zero_division=0)) if len(labels) else None
    return (dict(open_world_f1=float(f1_score(target, opened, labels=np.unique(target), average='macro', zero_division=0)), old_class_f1=f1(plan.old), arriving_class_f1=f1(arriving), old_accuracy=float((closed[old] == truth[old]).mean()), new_accuracy=float((closed[active_new] == truth[active_new]).mean()) if active_new.any() else None, permanent_unknown_false_accept_rate=float((opened[permanent] != -1).mean()), unknown_auroc=float(roc_auc_score(unknown, score)) if unknown.any() and (~unknown).any() else None), opened)
