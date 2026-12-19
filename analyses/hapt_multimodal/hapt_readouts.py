"""Independent delayed learners with inspectable retained-state accounting."""
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    source = Path(__file__).resolve().parents[2]
    if source.is_dir():
        sys.path.insert(0, str(source))
from factorial_readouts.density import Moments
from factorial_readouts.numerics import ProjectionHead, new_projection, require, rfd_push, solve_system
from factorial_readouts.runtime import Observer, State, novelty_scores


FOUR = ("exact", "exact_plus_beta", "fd", "fd_plus_beta")
HYBRID = "switch_exact_beta_to_fd"
RANK = 4
MODALITY = {"acc": [0, 1, 2, 6, 7, 8, 12, 13, 14],
            "gyro": [3, 4, 5, 9, 10, 11, 15, 16, 17]}


@dataclass
class FDClass:
    label: int
    count: int
    rows: np.ndarray
    feature_sum: np.ndarray
    alpha: float

    @classmethod
    def empty(cls, label, p):
        return cls(label, 0, np.empty((0, p), np.float64), np.zeros(p), 0.0)

    def add(self, z, observer, kind):
        width = self.feature_sum.size
        if self.count < RANK:
            self.rows = np.concatenate((self.rows, z[None, :]), axis=0)
        else:
            # Reuse the pinned rank-four, working-five shrinkage recurrence.
            alpha = np.asarray([self.alpha])
            rfd_push(self.rows.reshape(1, RANK, width), alpha, 0, z, self.count, observer, kind)
            self.alpha = float(alpha[0])
        self.feature_sum += z
        self.count += 1


def add_fd(table, phi, y, observer, kind, keep_alpha=True):
    slots = {item.label: item for item in table}
    for z, c in zip(phi, y):
        observer.check()
        c = int(c)
        if c not in slots:
            slots[c] = FDClass.empty(c, len(z))
            table.append(slots[c])
        slots[c].add(z, observer, kind)
        if not keep_alpha:
            slots[c].alpha = 0.0


@dataclass
class IndependentHead(ProjectionHead):
    projection: np.ndarray
    weight: np.ndarray
    mode: str
    ridge: float
    replay_phi: np.ndarray
    replay_y: np.ndarray
    fd: list
    beta: float = 0.0
    switched_at: int = -1
    switch_attempted: int = 0

    @classmethod
    def create(cls, arm, seed, p, D, K, ridge):
        return cls(new_projection(seed, p, D), np.zeros((p, K)), arm, ridge,
                   np.empty((0, p)), np.empty(0, np.uint8), [])

    def ingest(self, X, y, observer):
        if not len(y):
            return
        phi, _ = self.features(X, observer)
        if self.is_sketch():
            add_fd(self.fd, phi, y, observer, "incremental", self.mode != "fd")
        else:
            self.replay_phi = np.concatenate((self.replay_phi, phi), axis=0)
            self.replay_y = np.concatenate((self.replay_y, y.astype(np.uint8)))

    def is_sketch(self):
        return self.mode in ("fd", "fd_plus_beta", "transition") or self.switched_at >= 0

    def counts(self, known):
        if self.is_sketch():
            found = {item.label: item.count for item in self.fd}
            return [found[int(c)] for c in known]
        return [int((self.replay_y == c).sum()) for c in known]

    def can_switch(self, known):
        p = self.projection.shape[0]
        counts = self.counts(known)
        actual_replay_payload = (8*p + 1)*sum(counts)
        projected_occupied_payload = sum(8*p*(1 + min(RANK, n)) + 24 for n in counts)
        return actual_replay_payload > projected_occupied_payload

    def fit(self, known, observer):
        p = self.projection.shape[0]
        matrix, rhs = np.zeros((p, p)), np.zeros((p, len(known)))
        self.beta = 0.0
        if self.is_sketch():
            by_class = {slot.label: slot for slot in self.fd}
            for j, c in enumerate(known):
                slot = by_class[int(c)]
                matrix += slot.rows.T @ slot.rows / slot.count
                rhs[:, j] = slot.feature_sum / slot.count
                if self.mode != "fd":
                    self.beta += slot.alpha / slot.count
        else:
            for j, c in enumerate(known):
                part = self.replay_phi[self.replay_y == c]
                require(len(part) > 0, "Known replay class has no receipt")
                matrix += part.T @ part / len(part)
                rhs[:, j] = part.mean(axis=0)
            if self.mode in ("exact_plus_beta", HYBRID):
                # For this standalone implementation shadow work is rebuilt in
                # receipt order, then released before the persistent checkpoint.
                scratch = []
                add_fd(scratch, self.replay_phi, self.replay_y, observer, "shadow")
                self.beta = sum(slot.alpha / slot.count for slot in scratch)
        solve_system(self, matrix + (self.ridge+self.beta)*np.eye(p), rhs, observer)


@dataclass
class Learner:
    state: State
    delay: int
    next_episode: int = 0


STATE_TYPE = {x.__name__: x for x in (Learner, State, Moments, IndependentHead, FDClass)}


def snapshot(learner):
    arrays = {}
    def pack(obj):
        if isinstance(obj, np.ndarray):
            require(obj.flags.owndata and obj.flags.c_contiguous, "Deep owned C-contiguous persistent arrays")
            key = f"a{len(arrays)}"
            arrays[key] = obj
            return {"array": key}
        if is_dataclass(obj):
            return {"type": type(obj).__name__, "values": [pack(getattr(obj, f.name)) for f in fields(obj)]}
        if type(obj) is list:
            return [pack(item) for item in obj]
        require(type(obj) in (float, int, str), "Stable persistent scalar")
        return obj

    payload = json.dumps(pack(learner), separators=(",", ":"), allow_nan=False).encode()
    stream = BytesIO()
    np.savez(stream, descriptor=np.frombuffer(payload, np.uint8), **arrays)
    return arrays, payload, stream.getvalue()


def restore(packet):
    with np.load(BytesIO(packet), allow_pickle=False) as archive:
        def unpack(value):
            if type(value) is list:
                return [unpack(item) for item in value]
            if type(value) is dict:
                if "array" in value:
                    return archive[value["array"]]
                return STATE_TYPE[value["type"]](*[unpack(item) for item in value["values"]])
            return value
        return unpack(json.loads(archive["descriptor"].tobytes()))


def resident_graph(obj):
    """CPython object census, including owned array data and unique scalars."""
    seen = set()
    def size(value):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        local = sys.getsizeof(value)
        if is_dataclass(value):
            # dataclasses here use either slots or a retained attribute map.
            if hasattr(value, "__dict__"):
                local += sys.getsizeof(value.__dict__)
            return local + sum(size(getattr(value, f.name)) for f in fields(value))
        if type(value) is list:
            return local + sum(size(item) for item in value)
        return local
    return size(obj)


def account(learner, phase, episode):
    arrays, meta, packet = snapshot(learner)
    other = restore(packet)
    restored, restored_meta, _ = snapshot(other)
    require(meta == restored_meta and arrays.keys() == restored.keys()
            and all(a.dtype == restored[k].dtype and a.shape == restored[k].shape
                    and a.tobytes() == restored[k].tobytes() for k, a in arrays.items()),
            "Checkpoint restoration changed learner state")
    original_array_bytes = sum(a.nbytes for a in arrays.values())
    restored_array_bytes = sum(a.nbytes for a in restored.values())
    amounts = dict(logical=original_array_bytes+len(meta), resident=resident_graph(learner),
                   restored_logical=restored_array_bytes+len(restored_meta),
                   restored_resident=resident_graph(other), serialized=len(packet))
    return dict(phase=phase, episode=episode, projected_arrays=original_array_bytes,
                charged=max(amounts.values())+4096, **amounts)


def schedule(train, validation, people, design, seed):
    labels = np.arange(design["classes"], dtype=np.int64)
    require(np.array_equal(np.unique(train), labels) and np.array_equal(np.unique(validation), labels),
            "Canonical support for every class in both role sets")
    roles = np.random.default_rng(seed).permutation(labels)
    old = roles[:design["old"]]
    new = roles[len(old):len(old)+design["arriving"]]
    permanent = roles[len(old)+len(new):]
    arrival = {int(c):0 for c in labels}
    for group, start in zip(np.array_split(new, len(design["arrivals"])), design["arrivals"]):
        arrival.update((int(c), start) for c in group)
    warm, cal, pool, panels = [], [], {}, {}
    rows = design["rows_per_class"]
    for c in labels:
        key = int(c)
        rng = np.random.default_rng(np.random.SeedSequence([seed, key, 58011]))
        perm = rng.permutation(np.flatnonzero(train == c))
        skip = 0
        if c in old:
            a, b = design["warm_fit"], design["warm_cal"]
            warm.extend(perm[:a]); cal.extend(perm[a:a+b]); skip = a+b
        used = (design["episodes"] - arrival[key])*rows
        require(len(perm) >= skip + used, "Insufficient fixed stream support")
        pool[key] = perm[skip:skip+used]
        participants = []
        for subject in sorted(set(people.tolist())):
            seq = rng.permutation(np.flatnonzero((validation == c) & (people == subject)))
            n = design["panel_per_subject_class"]
            require(len(seq) >= n, "Insufficient prespecified participant × class support")
            participants.extend(seq[:n])
        panels[key] = np.asarray(participants, np.int64)
    offers, evaluations = [], []
    for e in range(design["episodes"]):
        available = [int(c) for c in labels if e >= arrival[int(c)]]
        stream = np.concatenate([pool[c][(e-arrival[c])*rows:(e-arrival[c]+1)*rows] for c in available])
        rng = np.random.default_rng(np.random.SeedSequence([seed, e, 58012]))
        q = min(len(stream), design["queries_cap"])
        require(q >= 4, "At least one fixed calibration request is required per episode")
        offers.append(rng.choice(stream, q, replace=False))
        evaluations.append(np.concatenate([panels[c] for c in available]))
    consumed = np.concatenate([np.asarray(warm, np.int64), np.asarray(cal, np.int64), *offers])
    require(len(np.unique(consumed)) == len(consumed), "Repeated raw fitting or stream identity")
    return np.asarray(warm,np.int64), np.asarray(cal,np.int64), offers, evaluations, old, new, permanent, arrival


def run_condition(train, train_y, validation, validation_y, people, plan, design, seed, delay,
                  arm, ridge, observer, within_episode=None):
    warm, warm_cal, offers, eval_ids, old, new, permanent, arrival = plan
    p, D = design["width"], train.shape[1]
    K = len(old)+len(new)
    area = train[warm]
    mean, scale = area.mean(0).astype(np.float32), area.std(0).astype(np.float32)
    scale[scale < 1e-6] = 1
    head = IndependentHead.create(arm, seed, p, D, K, float(ridge))
    moments = Moments.empty(D, .1, 1e-6, class_capacity=K)
    slots, cap = design["queries_cap"]*delay, design["calibration_capacity"]
    state = State(mean, scale, 6.0, moments, head, np.zeros((slots,D),np.float32),
        np.full(slots,-1,np.int64), np.full(slots,-1,np.int64), np.zeros(slots,np.uint8),
        np.zeros((cap,D),np.float32), np.full(cap,-1,np.int64), np.full(cap,-1,np.int64))
    state.add_calibration(state.transform(train[warm_cal]), train_y[warm_cal], warm_cal)
    learner = Learner(state, delay)
    history = []

    def measure(phase, e):
        observer.check()
        row = account(learner, phase, e)
        row["over_cap"] = row["charged"] > design["state_cap"]
        return row

    initial = measure("initial", -1)
    for e in range(design["episodes"]):
        if e == 0:
            fit_ids, X = warm, state.transform(train[warm])
        else:
            due = np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == e))
            ids = state.pending_ids[due]
            positive = ~np.isin(train_y[ids], permanent)
            cal = (state.pending_calibration[due] != 0) & positive
            fit = (state.pending_calibration[due] == 0) & positive
            state.add_calibration(state.pending_X[due[cal]], train_y[ids[cal]], ids[cal])
            fit_ids, X = ids[fit], state.pending_X[due[fit]]
            state.pending_X[due] = 0
            state.pending_ids[due] = state.pending_due[due] = -1
            state.pending_calibration[due] = 0
        labels = train_y[fit_ids]
        state.moments.update(X, labels)
        known = state.known
        head.ingest(X, labels, observer)
        stage = []
        if arm == HYBRID and not head.switch_attempted and e <= design["switch_max_episode"] and head.can_switch(known):
            head.switch_attempted = 1
            add_fd(head.fd, head.replay_phi, head.replay_y, observer, "shadow")
            head.mode = "transition"
            overlap = measure("conversion_overlap", e)
            stage.append(overlap)
            head.mode = HYBRID
            if not overlap["over_cap"]:
                head.switched_at = e
                head.replay_phi = np.empty((0,p))
                head.replay_y = np.empty(0,np.uint8)
            else:
                head.fd.clear()
        require(head.counts(known) == [int(state.moments.counts[np.flatnonzero(state.moments.labels==c)[0]]) for c in known],
                "Standalone head and shared gate disagree on received support")
        if len(labels) or head.switched_at == e:
            head.fit(known, observer)
        stage.append(measure("pre_score", e))
        eligible = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known)
        require(eligible.any(), "Missing class-admitted calibration support")
        cutoff = float(np.quantile(novelty_scores(state, state.calibration_X[eligible]), .9))
        ids = eval_ids[e]
        panel = state.transform(validation[ids])
        accepted = novelty_scores(state, panel) <= cutoff
        closed = head.predict(panel, known, observer)
        truth, participants = validation_y[ids], people[ids]
        correct = closed == truth
        primary = np.array([c in new and 0 <= e-arrival[int(c)] < design["ages"] for c in truth])
        summary = []
        for person in sorted(set(participants.tolist())):
            inside = participants == person
            base = inside & primary
            past = inside & np.isin(truth, old)
            admitted = inside & np.isin(truth,known)
            unknown = inside & np.isin(truth,permanent)
            summary.append(dict(subject=person, q_n=int(base.sum()), q_hit=int((base&correct&accepted).sum()),
                old_n=int(past.sum()), old_hit=int((past&correct).sum()), known_n=int(admitted.sum()),
                known_accepted=int((admitted&accepted).sum()), unknown_n=int(unknown.sum()),
                unknown_accepted=int((unknown&accepted).sum())))
        queue = offers[e]
        free = np.flatnonzero(state.pending_ids < 0)[:len(queue)]
        require(len(free) == len(queue), "Due-first delayed queue exceeded reserved capacity")
        state.pending_X[free] = state.transform(train[queue])
        state.pending_ids[free], state.pending_due[free] = queue, e+delay
        state.pending_calibration[free] = 0
        state.pending_calibration[free[:len(queue)//4]] = 1
        learner.next_episode += 1
        stage.append(measure("after_offer", e))
        stage.append(measure("checkpoint", e))
        digest = sha256(ids.tobytes()+known.tobytes()+fit_ids.tobytes()+accepted.tobytes()
                        +np.float64(cutoff).tobytes()).hexdigest()
        predictions = sha256(closed.tobytes()+accepted.tobytes()).hexdigest()
        row = dict(episode=e, counts=head.counts(known), gate_digest=digest, prediction_digest=predictions,
                   accounts=stage, by_subject=summary, beta=head.beta, cutoff=cutoff,
                   mode="fd" if head.is_sketch() else "replay")
        history.append(row)
        if within_episode is not None:
            within_episode(row)

    final = measure("final", design["episodes"]-1)
    return dict(arm=arm, seed=seed, delay=delay, ridge=ridge, switch_episode=head.switched_at,
                initial=initial, final=final, history=history)


MAX_FILE_BYTES = 2*1024**2
MAX_INPUT_BYTES = 12*MAX_FILE_BYTES
MAX_OUTPUT_BYTES = 32*1024**2
MAX_WORKING_STATE = 64*1024**2


class BoundedObserver(Observer):
    def __init__(self, design):
        super().__init__(design["max_seconds"])
        self.max_solves = design["max_solves"]
        self.max_svds = design["max_svds"]

    def add(self, name, amount=1, limit=None):
        caps = {"head_solve_attempts": self.max_solves,
                "RFD_incremental_SVD_attempts": self.max_svds,
                "RFD_shadow_SVD_attempts": self.max_svds}
        super().add(name, amount, caps.get(name, limit))
        require(self.counts["RFD_incremental_SVD_attempts"]+
                self.counts["RFD_shadow_SVD_attempts"] <= self.max_svds,
                "Total rank-four SVD budget reached")


def validate_design(d):
    fields = ("classes", "old", "arriving", "width", "episodes", "ages", "rows_per_class",
              "warm_fit", "warm_cal", "panel_per_subject_class", "queries_cap", "calibration_capacity",
              "state_cap", "max_seconds", "max_solves", "max_svds")
    require(all(type(d[name]) is int and d[name] > 0 for name in fields), "Positive frozen protocol fields")
    require(4 <= d["classes"] <= 256 and d["old"] >= 2
            and d["old"]+d["arriving"] < d["classes"], "Complete role vocabulary with permanently withheld classes")
    require(d["width"] in (32,64,96,128) and 4 <= d["queries_cap"] <= 64
            and d["max_seconds"] <= 120 and d["calibration_capacity"] <= 128
            and d["episodes"] <= 48 and d["rows_per_class"] <= 12, "Declared work ceilings")
    require(d["state_cap"] <= MAX_WORKING_STATE and d["max_solves"] <= 10000
            and d["max_svds"] <= 750000, "Declared persistent state/solve ceilings")
    for key, low, high in (("arrivals",1,d["episodes"]-d["ages"]),
                           ("seeds",0,2**32-1), ("delays",1,16)):
        values = d[key]
        require(0 < len(values) <= 8 and len(set(values)) == len(values)
                and all(type(x) is int and low <= x <= high for x in values),
                "Fixed complete schedule: " + key)
    require(d["arrivals"] == sorted(d["arrivals"]) and len(d["arrivals"]) <= d["arriving"],
            "Unique ordered arrival episodes")
    require(0 < len(d["bases"]) <= 8 and len(set(d["bases"])) == len(d["bases"])
            and all(np.isfinite(b) and b > 0 for b in d["bases"]), "Fixed positive bases")
    require(d["monitored_modality"] in ("all","acc","gyro"), "Frozen feature modality")
    switch = d.get("switch_base")
    if switch is not None:
        require(switch in d["bases"] and 0 <= d["switch_max_episode"] < d["episodes"]-1,
                "Fixed base and identifiable after-switch window")


def hapt_contract(design):
    """Locked estimands, caps and support for the new HAPT study."""
    validate_design(design)
    fixed = dict(classes=6,old=2,arriving=3,width=128,episodes=20,ages=12,rows_per_class=6,
        warm_fit=2,warm_cal=2,panel_per_subject_class=12,queries_cap=24,calibration_capacity=64,
        arrivals=[2,5,8],seeds=[81241,81247,81257],delays=[4,8],bases=[.001,10.0],
        switch_base=10.0,switch_max_episode=12,state_cap=2359296)
    require(all(design[k] == v for k,v in fixed.items()), "Fixed HAPT design changed")
    require(design["monitored_modality"] in ("acc","gyro"), "Prespecified paired sensor modality")


def subject_summary(history):
    counts = {}
    for e in history:
        for row in e["by_subject"]:
            counter = counts.setdefault(row["subject"], Counter())
            counter.update({k:v for k,v in row.items() if k != "subject"})
    return [dict(subject=s, **counter, Q=counter["q_hit"]/counter["q_n"] if counter["q_n"] else None)
            for s,counter in sorted(counts.items())]


def publish_summary(data, cohorts, d):
    frame = [data["initial"],*[point for e in data["history"] for point in e["accounts"]],data["final"]]
    e_last = max(d["arrivals"])+d["ages"]-1
    result = {k:v for k,v in data.items() if k != "history"}
    result.update(peak_charge=max(p["charged"] for p in frame),
        quality_window_peak_charge=max(p["charged"] for p in frame if p["episode"] <= e_last),
        state_violations=sum(p["over_cap"] for p in frame),
        scheduled_mean_charge=sum(p["charged"] for p in frame if p["phase"] != "conversion_overlap")
                              /sum(p["phase"] != "conversion_overlap" for p in frame),
        subjects=subject_summary(data["history"]))
    if data["arm"] != HYBRID:
        return result
    switch = data["switch_episode"]
    result["switch_feasibility"] = "switched" if switch >= 0 else "no_feasible_switch"
    if switch < 0:
        return result
    # Give each comparison the switcher's identical cutoff and primary visits.
    comparators = {**cohorts, HYBRID:data["history"]}
    result["same_clock_q_by_subject"] = {
        arm:{"before_switch":subject_summary(h for h in history if h["episode"] < switch),
             "after_switch":subject_summary(h for h in history if h["episode"] >= switch)}
        for arm,history in comparators.items()}
    result["same_clock_scheduled_state"] = {}
    for arm, history in comparators.items():
        periods = {}
        for period, keep in (("before_switch", lambda e:e<switch),("after_switch", lambda e:e>=switch)):
            values = [stage["charged"] for row in history if keep(row["episode"]) for stage in row["accounts"]
                      if stage["phase"] != "conversion_overlap"]
            periods[period] = dict(n=len(values), peak=max(values) if values else None,
                                   mean=sum(values)/len(values) if values else None)
        result["same_clock_scheduled_state"][arm] = periods
    result["late_wave_after_switch"] = any(e > switch for e in d["arrivals"])
    return result


def confirmation_summary(path, design):
    """Participant-first inference over the fixed, balanced class-age panels."""
    arm_results = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["arm"] in FOUR:
            arm_results[(row["seed"],row["delay"],row["ridge"],row["arm"])] = {
                person["subject"]: person for person in row["subjects"]}
    subjects = list(sorted(next(iter(arm_results.values()))))
    require(len(subjects) == 15 and all(set(results) == set(subjects) for results in arm_results.values()),
            "Expected 15 independent units shared by all factorial pairs")
    target = design["arriving"]*design["ages"]*design["panel_per_subject_class"]
    require(all(person["q_n"] == target for row in arm_results.values() for person in row.values()),
            "Incomplete confirmation class-age coverage")
    per_subject = []
    conditions = [(s,d) for s in design["seeds"] for d in design["delays"]]
    for subject in subjects:
        result = {"subject":subject}
        for ridge in (.001,10.0):
            interaction, selected = [], []
            for s,d in conditions:
                q = {arm:arm_results[(s,d,ridge,arm)][subject]["q_hit"]/target for arm in FOUR}
                interaction.append((q["fd_plus_beta"]-q["fd"])-(q["exact_plus_beta"]-q["exact"]))
                selected.append(q["fd_plus_beta"]-q["exact"])
            result[f"interaction_{ridge:g}"] = sum(interaction)/len(conditions)
            result[f"matched_base_fd_minus_exact_{ridge:g}"] = sum(selected)/len(conditions)
        result["interaction_weak_minus_strong"] = result["interaction_0.001"]-result["interaction_10"]
        per_subject.append(result)
    rng = np.random.default_rng(81263)
    values = np.array([row["interaction_weak_minus_strong"] for row in per_subject])
    draws = values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
    limits = np.quantile(draws,[.025,.975])
    return dict(primary="mean participant interaction at .001 minus interaction at 10",
                primary_rate_difference=float(values.mean()), participant_bootstrap_95=limits.tolist(),
                participant_count=len(per_subject), modality=design["monitored_modality"],
                conditions_per_participant=len(conditions), inference="conditional on fixed fitting cohort",
                bootstrap_seed=81263, bootstrap_draws=10000, subjects=per_subject)


def run(data, d, output, *, phase="development"):
    start, cpu = time.perf_counter(), time.process_time()
    validate_design(d)
    train, train_y, _, validation, validation_y, subjects = data
    require(train.shape[1] == validation.shape[1], "Matching modality widths")
    use = d["monitored_modality"]
    if use in MODALITY:
        require(train.shape[1] == 18, "HAPT axis-slice contract requires eighteen feature columns")
        train, validation = train[:,MODALITY[use]], validation[:,MODALITY[use]]
    def exact_keys(features):
        return {np.where(row == 0, np.float32(0), row).tobytes() for row in features}
    require(not exact_keys(train) & exact_keys(validation), "Exact fitting/evaluation feature overlap after modality choice")
    observer = BoundedObserver(d)
    output.mkdir(parents=True, exist_ok=False)
    file_bytes = 0
    status = "failed"
    require(phase in ("development","confirmation"), "Unknown trial phase")

    def emit(destination, content):
        nonlocal file_bytes
        buf = (json.dumps(content, allow_nan=False, separators=(",",":"))+"\n").encode()
        file_bytes += len(buf)
        require(file_bytes <= MAX_OUTPUT_BYTES, "Output bytes exceeded")
        destination.write(buf)

    try:
        with threadpool_limits(limits=1), (output/"conditions.jsonl").open("xb") as f:
            for seed in d["seeds"]:
                plan = schedule(train_y,validation_y,subjects,d,seed)
                for delay in d["delays"]:
                    for ridge in d["bases"]:
                        arms = FOUR+(HYBRID,) if ridge == d.get("switch_base") else FOUR
                        histories = {}
                        common = None
                        for arm in arms:
                            condition = run_condition(train,train_y,validation,validation_y,subjects,
                                                      plan,d,seed,delay,arm,ridge,observer)
                            history = condition["history"]
                            same = [e["gate_digest"] for e in history]
                            require(common is None or same == common, "Shared time, admission, gate and feedback parity")
                            common = same
                            if arm == HYBRID and condition["switch_episode"] >= 0:
                                switch = condition["switch_episode"]
                                exact, sketch = histories["exact_plus_beta"], histories["fd_plus_beta"]
                                require(all(a["prediction_digest"] == b["prediction_digest"]
                                            for a,b in zip(history[:switch],exact[:switch]))
                                        and all(a["prediction_digest"] == b["prediction_digest"]
                                                for a,b in zip(history[switch:],sketch[switch:])),
                                        "Replay-to-FD switch failed pre/post comparator parity")
                            records = [{k:v for k,v in episode.items() if not k.endswith("_digest")} for episode in history]
                            emit(f,{**publish_summary(condition,histories,d),"history":records})
                            if arm in ("exact_plus_beta","fd_plus_beta"):
                                histories[arm] = history
        if phase == "confirmation":
            result = confirmation_summary(output/"conditions.jsonl",d)
            with (output/"participant_summary.json").open("xb") as f:
                emit(f,result)
        status = "completed"
    finally:
        (output/"receipt.json").write_text(json.dumps(dict(status=status, phase=phase,
            modality=use,
            wall_seconds=time.perf_counter()-start, process_cpu_seconds=time.process_time()-cpu,
            work_counts={key:value for key,value in observer.counts.items() if key != "positive_TRAIN_callbacks"}, output_bytes=file_bytes,
            independent_layout_passes=True, confirmation_opened=phase=="confirmation"),
            indent=2)+"\n",encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--phase", choices=("development","confirmation"), required=True)
    ap.add_argument("--modality", choices=("acc","gyro"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    protocol=json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
    d=dict(protocol["design"],monitored_modality=args.modality)
    hapt_contract(d)
    arrays=[]
    for scope in ("train",args.phase):
        loaded=[np.load(args.data/scope/name,allow_pickle=False)
                for name in ("features.npy","labels.npy","subject_ids.npy")]
        features,labels,subjects=loaded
        require(features.ndim==2 and features.shape[1]==18 and features.dtype==np.float32
                and np.isfinite(features).all(), "Expected the aligned eighteen-column HAPT arrays")
        require(labels.shape==subjects.shape==(len(features),) and labels.dtype==subjects.dtype==np.int64
                and set(subjects.tolist())==set(protocol["participants"][scope]),
                "Activity or subject arrays disagree with the declared partition")
        arrays.extend(loaded)
    run(tuple(arrays),d,args.output,phase=args.phase)

if __name__=="__main__":
    main()
