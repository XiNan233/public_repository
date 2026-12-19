"""Rebuild resource windows from the two clean scalar CSV tables (stdlib only).

Usage: python reducer.py run --cases cases.csv --points points.csv --output new_dir
The output directory must not exist. Optional --max-seconds, --max-input-bytes,
--max-output-bytes, --max-cases and --max-points only tighten the default bounds.

Inputs are the declared cases/points schemas below. Empty or NULL numeric cells
mean unrecorded, never zero. Initial observations enter full/quality; final
observations enter full and their anchor's window. Untimed extra observations
enter only the separately named full observed series. No outcome, feature,
model, checkpoint, configuration search, or additional input is read.

Outputs: windows.csv, peak_ties.csv (all ties, independently per component),
missing_points.csv and costs.json; on failure, retain partial files and failure.json.
These are sampled persistent-state statistics, not continuous physical peaks,
time-weighted occupancy, or a causal comparison of different estimator targets.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import re
import time


COMPONENTS = ('contract_bytes', 'resident_bytes', 'restored_contract_bytes',
              'restored_resident_bytes', 'serialized_bytes')
IDENTITY = ('case_id', 'study', 'domain', 'seed', 'delay', 'base_ridge', 'arm', 'layout')
CASE_FIELDS = (*IDENTITY, 'episodes', 'last_quality_episode', 'cap_bytes',
               'full_planned', 'quality_planned', 'later_planned',
               'full_episode_planned', 'quality_episode_planned', 'later_episode_planned')
POINT_FIELDS = (*IDENTITY, 'point_id', 'episode', 'anchor_episode', 'phase',
                'observation_kind', 'scheduled', 'timed', 'missing', *COMPONENTS,
                'charged_bytes', 'cap_bytes', 'head_mode', 'mode_before', 'mode_after',
                'switch_episode', 'transitioned', 'candidate_ridge', 'recorded_base_ridge',
                'owned_base_ridge', 'update_base_ridge', 'recorded_effective_ridge',
                'update_effective_ridge', 'isotropic_shift')
WINDOW_FIELDS = ('case_id', 'window', 'status', 'first_episode', 'last_episode',
    'planned_count', 'observed_count', 'missing_count', 'episode_only_planned_count',
    'mean_n', 'mean_d', 'mean_value', 'episode_only_mean_n', 'episode_only_mean_d',
    'episode_only_mean_value', 'strict_peak_bytes', 'observed_scheduled_peak_bytes',
    'covered_timed_peak_bytes', 'cap_bytes', 'strict_peak_margin_bytes')
TIE_FIELDS = ('case_id', 'window', 'peak_kind', 'component', 'value_bytes',
              'point_id', 'episode', 'anchor_episode', 'phase', 'observation_kind')
MISSING_FIELDS = ('case_id', 'window', 'point_id', 'episode', 'phase')
SCHEDULED_PHASES = ('before_prediction', 'after_query_enqueue', 'before_checkpoint')
KINDS = ('initial', 'final', 'scheduled', 'resource_probe', 'after_transition', 'restoration_check')
LIMITS = dict(max_cases=192, max_points=25000, max_input_bytes=67108864,
              max_output_bytes=67108864, max_seconds=120)
FAILURE_RESERVE = 32768
MAX_LINE = 1048576


def require(condition, message):
    if not condition:
        raise ValueError(message)


def null(value):
    return value is None or value == '' or value == 'NULL'


def uint(value, field, nullable=False):
    if null(value) and nullable:
        return None
    require(isinstance(value, str) and value.isascii() and value.isdigit(),
            'Expected nonnegative integer: ' + field)
    return int(value)


def bit(value, field):
    require(value in ('0', '1'), 'Expected 0/1: ' + field)
    return value == '1'


def decimal(value, field):
    require(not null(value), 'Missing decimal: ' + field)
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise ValueError('Invalid finite decimal: ' + field) from None
    return result


def rational(value):
    return None if value is None else dict(n=value.numerator, d=value.denominator,
                                           value=float(value))


class Accounting:
    def __init__(self, limits):
        self.limits = limits
        self.wall_start, self.cpu_start = time.perf_counter(), time.process_time()
        self.counts = defaultdict(int)
        self.inputs = {}
        self.last_case = None

    def check(self):
        if time.perf_counter() - self.wall_start > self.limits['max_seconds']:
            raise TimeoutError('Elapsed-time bound exceeded; no retry')

    def receipt(self):
        return dict(wall_seconds=time.perf_counter() - self.wall_start,
                    process_cpu_seconds=time.process_time() - self.cpu_start,
                    counts=dict(self.counts), inputs=dict(self.inputs),
                    physical_IO_bytes=None, process_peak_RAM_bytes=None,
                    feature_decodes=0, model_loads=0, fits=0, GPU_work=0,
                    quality_endpoint_reductions=0, policy_selections=0, retries=0)


def input_rows(path, role, expected_fields, accounting):
    """Only these two explicit CSV roles can enter the reduction."""
    require(Path(path).suffix.lower() == '.csv', 'Input role must be CSV: ' + role)
    accounting.counts['input_open_attempts'] += 1
    try:
        stream = Path(path).open('rb')
    except OSError:
        raise OSError('Cannot open clean CSV role: ' + role) from None
    accounting.counts['input_file_opens'] += 1
    size, rows = 0, 0
    accounting.inputs[role] = dict(bytes_read=0, rows=0)
    with stream:
        before = os.fstat(stream.fileno())
        accounting.counts['input_fstat_calls'] += 1
        require(before.st_size <= accounting.limits['max_input_bytes'], 'Input file byte bound: ' + role)
        def lines():
            nonlocal size
            first = True
            while True:
                raw = stream.readline(MAX_LINE + 1)
                accounting.counts['input_read_calls'] += 1
                accounting.counts['input_bytes'] += len(raw)
                size += len(raw)
                accounting.inputs[role]['bytes_read'] = size
                require(accounting.counts['input_bytes'] <= accounting.limits['max_input_bytes'],
                        'Combined input byte bound')
                require(len(raw) <= MAX_LINE, 'CSV physical-line byte bound')
                accounting.check()
                if not raw:
                    break
                yield raw.decode('utf-8-sig' if first else 'utf-8')
                first = False
        reader = csv.DictReader(lines())
        require(reader.fieldnames is not None
                and len(reader.fieldnames) == len(expected_fields)
                and set(reader.fieldnames) == set(expected_fields), 'Clean CSV schema mismatch: ' + role)
        for row in reader:
            require(None not in row and all(value is not None for value in row.values()),
                    'Ragged CSV row: ' + role)
            rows += 1
            accounting.inputs[role]['rows'] = rows
            accounting.counts['input_rows'] += 1
            require(rows <= accounting.limits['max_' + role], 'Input row bound: ' + role)
            yield row
        after = os.fstat(stream.fileno())
        accounting.counts['input_fstat_calls'] += 1
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
                and size == before.st_size, 'Clean input changed or was short-read: ' + role)


def read_cases(path, accounting):
    cases = {}
    for row in input_rows(path, 'cases', CASE_FIELDS, accounting):
        cid = row['case_id']
        require(re.fullmatch(r'R[0-9]{3}', cid) and int(cid[1:]) > 0 and cid not in cases,
                'Unique generic case identifier required')
        case = dict(row)
        for field in ('seed', 'delay', 'episodes', 'last_quality_episode', 'cap_bytes',
                      'full_planned', 'quality_planned', 'later_planned',
                      'full_episode_planned', 'quality_episode_planned', 'later_episode_planned'):
            case[field] = uint(row[field], field)
        case['_base'] = decimal(row['base_ridge'], 'base_ridge')
        require(case['episodes'] in (20, 40) and case['last_quality_episode'] == 19
                and case['cap_bytes'] > 0 and case['delay'] > 0 and case['_base'] > 0,
                'Declared positive cap/ridge/delay and fixed horizons required')
        require(case['_base'] > 0 and case['delay'] > 0 and case['cap_bytes'] == 2359296,
                'Positive ridge/delay and unchanged persistent-state cap required')
        T, last = case['episodes'], case['last_quality_episode']
        require(case['domain'] in ('Image', 'Audio', 'Text') and T == (40 if case['domain'] == 'Image' else 20)
                and last == 19, 'Fixed domain horizon and last-quality boundary')
        require(all(row[field] for field in ('study', 'arm', 'layout')), 'Scientific case labels required')
        expected = dict(full_episode_planned=3 * T, quality_episode_planned=60,
                        later_episode_planned=3 * (T - 20), full_planned=3 * T + 2,
                        quality_planned=61 + int(T == 20),
                        later_planned=3 * (T - 20) + int(T > 20))
        require(all(case[key] == value for key, value in expected.items()),
                'Declared planned denominators disagree with window membership')
        cases[cid] = case
    require(cases and sum(case['episodes'] for case in cases.values()) <= 10000,
            'Nonempty cases and total planned-episode bound')
    return cases


def read_points(path, cases, accounting):
    groups, ids, slots = defaultdict(list), set(), defaultdict(set)
    for row in input_rows(path, 'points', POINT_FIELDS, accounting):
        cid, pid = row['case_id'], row['point_id']
        require(cid in cases, 'Point refers to an undeclared case')
        case = cases[cid]
        require(re.fullmatch(r'P[0-9]{6}', pid) and int(pid[1:]) > 0 and pid not in ids,
                'Globally unique generic point identifier required')
        ids.add(pid)
        for field in ('study', 'domain', 'arm', 'layout'):
            require(row[field] == case[field], 'Point/case scientific identity mismatch: ' + field)
        require(uint(row['seed'], 'seed') == case['seed']
                and uint(row['delay'], 'delay') == case['delay']
                and decimal(row['base_ridge'], 'base_ridge') == case['_base']
                and uint(row['cap_bytes'], 'cap_bytes') == case['cap_bytes'],
                'Point/case scalar identity mismatch')
        point = dict(row)
        for field in ('episode', 'anchor_episode', *COMPONENTS, 'charged_bytes'):
            point[field] = uint(row[field], field, nullable=True)
        # -1 is an observed not-switched sentinel, not an episode or byte size.
        point['switch_episode'] = (-1 if row['switch_episode'] == '-1'
                                   else uint(row['switch_episode'], 'switch_episode', nullable=True))
        for field in ('scheduled', 'timed', 'missing'):
            point[field] = bit(row[field], field)
        require(point['missing'] == (point['charged_bytes'] is None),
                'Missing flag must match absent charged bytes')
        kind, episode, anchor = point['observation_kind'], point['episode'], point['anchor_episode']
        require(kind in KINDS, 'Unrecognized observation category; profiles are not admitted')
        T = case['episodes']
        require(episode is None or 0 <= episode < T, 'Episode outside declared horizon')
        require(anchor is None or 0 <= anchor < T, 'Anchor outside declared horizon')
        scheduled = kind in ('initial', 'final', 'scheduled')
        require(point['scheduled'] == scheduled, 'Scheduled flag/category mismatch')
        if kind == 'initial':
            require(episode is None and anchor is None and point['timed']
                    and point['phase'] == 'before_episode_0', 'Initial boundary metadata')
            slot = ('initial',)
        elif kind == 'final':
            require(episode is None and anchor == T - 1 and point['timed']
                    and point['phase'] == 'after_episode_' + str(T - 1), 'Final boundary metadata')
            slot = ('final',)
        elif kind == 'scheduled':
            require(episode is not None and anchor == episode and point['timed']
                    and point['phase'] in SCHEDULED_PHASES, 'Scheduled phase metadata')
            slot = (episode, point['phase'])
        else:
            require((point['timed'] and episode is not None and anchor in (None, episode))
                    or (not point['timed'] and episode is None and anchor is None),
                    'Extra observations require a real episode or explicit untimed status')
            slot = None
        if slot is not None:
            require(slot not in slots[cid], 'Duplicate scheduled observation slot')
            slots[cid].add(slot)
        if all(point[key] is not None for key in (*COMPONENTS, 'charged_bytes')):
            require(point['charged_bytes'] == max(point[key] for key in COMPONENTS) + 4096,
                    'Observation charged/max-plus-allowance mismatch')
        point['_missing_components'] = [key for key in COMPONENTS if point[key] is None]
        windows = ['full']
        if kind == 'initial':
            windows.append('quality')
        elif point['timed']:
            at = anchor if kind == 'final' else episode
            windows.append('quality' if at <= case['last_quality_episode'] else 'later')
        point['_windows'] = windows
        groups[cid].append(point)
    return groups


class Output:
    def __init__(self, directory, accounting):
        self.directory, self.accounting = directory, accounting

    def write(self, stream, raw, failure=False):
        if not failure:
            self.accounting.check()
        limit = self.accounting.limits['max_output_bytes'] - (0 if failure else FAILURE_RESERVE)
        require(self.accounting.counts['output_bytes'] + len(raw) <= limit, 'Combined output byte bound')
        count = stream.write(raw)
        self.accounting.counts['output_write_calls'] += 1
        self.accounting.counts['output_bytes'] += count
        require(count == len(raw), 'Short scalar output write')

    def csv_row(self, stream, fields, row=None):
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction='raise')
        if row is None:
            writer.writeheader()
        else:
            writer.writerow({key: 'NULL' if row.get(key) is None else row[key] for key in fields})
        self.write(stream, buffer.getvalue().encode('utf-8'))

    def json(self, role, value, failure=False):
        raw = (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')
        with (self.directory / role).open('xb') as stream:
            self.write(stream, raw, failure)
            self.sync(stream)

    def sync(self, stream):
        stream.flush()
        os.fsync(stream.fileno())
        self.accounting.counts['output_fsync_calls'] += 1


def peak(points, component):
    present = [point for point in points if point[component] is not None]
    if not present:
        return None, []
    value = max(point[component] for point in present)
    return value, [point for point in present if point[component] == value]


def planned_mean(points, planned):
    present = [point['charged_bytes'] for point in points if point['charged_bytes'] is not None]
    if planned == 0 or len(points) != planned or len(present) != planned:
        return None
    return Fraction(sum(present), planned)


def reduce_window(case, points, window, emit_tie):
    T, q = case['episodes'], case['last_quality_episode']
    episode_range = (range(T) if window == 'full' else range(q + 1)
                     if window == 'quality' else range(q + 1, T))
    first = episode_range.start if len(episode_range) else None
    last = episode_range.stop - 1 if len(episode_range) else None
    planned = case[window + '_planned']
    episode_planned = case[window + '_episode_planned']
    chosen = [point for point in points if window in point['_windows']]
    scheduled = [point for point in chosen if point['scheduled']]
    episode_only = [point for point in scheduled if point['observation_kind'] == 'scheduled']
    timed = [point for point in chosen if point['timed']]
    extras = [point for point in chosen if not point['scheduled']]
    untimed = [point for point in extras if not point['timed']]
    require(len(scheduled) <= planned and len(episode_only) <= episode_planned,
            'Too many observations for a planned window')
    observed = sum(point['charged_bytes'] is not None for point in scheduled)
    missing = planned - observed
    complete = planned > 0 and len(scheduled) == planned and missing == 0
    mean = planned_mean(scheduled, planned)
    episode_mean = planned_mean(episode_only, episode_planned)
    observed_scheduled, scheduled_ties = peak(scheduled, 'charged_bytes')
    covered_timed, timed_ties = peak(timed, 'charged_bytes')
    full_observed, all_ties = peak(chosen, 'charged_bytes')
    strict_peak = observed_scheduled if complete else None

    def emit(kind, component, members):
        for point in members:
            emit_tie(dict(case_id=case['case_id'], window=window, peak_kind=kind,
                component=component, value_bytes=point[component], point_id=point['point_id'],
                episode=point['episode'], anchor_episode=point['anchor_episode'],
                phase=point['phase'], observation_kind=point['observation_kind']))

    emit('scheduled_observed_lower_bound', 'charged_bytes', scheduled_ties)
    emit('covered_timed_observed', 'charged_bytes', timed_ties)
    if window == 'full':
        emit('full_observed_including_untimed', 'charged_bytes', all_ties)
    components = {}
    for component in COMPONENTS:
        value, members = peak(timed, component)
        component_scheduled, _ = peak(scheduled, component)
        component_missing = planned - sum(point[component] is not None for point in scheduled)
        components[component] = dict(observed_timed_peak_bytes=value, ties=len(members),
            strict_scheduled_peak_bytes=(component_scheduled
                if planned > 0 and component_missing == 0 and len(scheduled) == planned else None),
            missing_scheduled_components=component_missing)
        emit('component_observed_timed', component, members)
    row = dict(case_id=case['case_id'], window=window,
        status='empty_window' if not len(episode_range) else 'missing_scheduled' if not complete else 'observed',
        first_episode=first, last_episode=last, planned_count=planned,
        observed_count=observed, missing_count=missing,
        episode_only_planned_count=episode_planned,
        mean_n=None if mean is None else mean.numerator,
        mean_d=None if mean is None else mean.denominator,
        mean_value=None if mean is None else float(mean),
        episode_only_mean_n=None if episode_mean is None else episode_mean.numerator,
        episode_only_mean_d=None if episode_mean is None else episode_mean.denominator,
        episode_only_mean_value=None if episode_mean is None else float(episode_mean),
        strict_peak_bytes=strict_peak, observed_scheduled_peak_bytes=observed_scheduled,
        covered_timed_peak_bytes=covered_timed, cap_bytes=case['cap_bytes'],
        strict_peak_margin_bytes=None if strict_peak is None else case['cap_bytes'] - strict_peak)
    details = dict(row, mean=rational(mean), episode_only_mean=rational(episode_mean),
        observed_scheduled_peak_ties=len(scheduled_ties), covered_timed_peak_ties=len(timed_ties),
        covered_timed_peak_is_observed_lower_bound=not complete,
        timed_extra_count=len(extras) - len(untimed), untimed_extra_count=len(untimed),
        untimed_extra_point_ids=[point['point_id'] for point in untimed],
        missing_scheduled_point_ids=[point['point_id'] for point in scheduled if point['missing']],
        absent_scheduled_slots=planned - len(scheduled), components=components,
        full_observed_including_untimed_peak_bytes=(full_observed if window == 'full' else None),
        strict_peak_utilization=(None if strict_peak is None else
                                rational(Fraction(strict_peak, case['cap_bytes']))),
        strict_mean_cap_margin=(None if mean is None else rational(case['cap_bytes'] - mean)),
        strict_mean_cap_utilization=(None if mean is None else rational(mean / case['cap_bytes'])),
        continuous_physical_peak_bytes=None,
        mean_definition='arithmetic planned observations, not duration-weighted occupancy')
    return row, details


def missing_rows(case, points, window):
    """Report only missing planned measurements, without inventing point IDs."""
    T, q = case['episodes'], case['last_quality_episode']
    episodes = (range(T) if window == 'full' else range(q + 1)
                if window == 'quality' else range(q + 1, T))
    required = {}
    if window in ('full', 'quality'):
        required[('initial',)] = dict(episode=None, anchor_episode=None,
            phase='before_episode_0', kind='initial')
    for episode in episodes:
        for phase in SCHEDULED_PHASES:
            required[(episode, phase)] = dict(episode=episode, anchor_episode=episode,
                                              phase=phase, kind='scheduled')
    if window == 'full' or (window == 'quality' and T == 20) or (window == 'later' and T > 20):
        required[('final',)] = dict(episode=None, anchor_episode=T - 1,
            phase='after_episode_' + str(T - 1), kind='final')
    require(len(required) == case[window + '_planned'], 'Planned slot inventory mismatch')
    present = set()
    for point in points:
        if window not in point['_windows']:
            continue
        kind = point['observation_kind']
        if point['scheduled']:
            present.add((point['episode'], point['phase']) if kind == 'scheduled' else (kind,))
        if point['scheduled'] and point['missing']:
            yield dict(case_id=case['case_id'], window=window, point_id=point['point_id'],
                       episode=point['episode'], phase=point['phase'])
    require(present <= set(required), 'Unexpected scheduled slot in window')
    for slot, metadata in required.items():
        if slot not in present:
            yield dict(case_id=case['case_id'], window=window, point_id=None,
                       episode=metadata['episode'], phase=metadata['phase'])


def run(cases_path, points_path, output_path, limits=None):
    """Explicit scalar replay. Its only scientific input reads are the two CSVs."""
    chosen_limits = dict(LIMITS)
    if limits:
        for key, value in limits.items():
            require(key in LIMITS and type(value) in (int, float)
                    and 0 < value <= LIMITS[key], 'Limits may only be tightened')
            if key != 'max_seconds':
                require(type(value) is int, 'Integer byte/count limits required')
            chosen_limits[key] = value
    require(chosen_limits['max_output_bytes'] > FAILURE_RESERVE, 'Failure receipt reserve required')
    accounting = Accounting(chosen_limits)
    directory = Path(output_path)
    require(not directory.exists(), 'Output directory already exists')
    directory.mkdir(parents=True, exist_ok=False)
    output = Output(directory, accounting)
    completed = []
    try:
        cases = read_cases(cases_path, accounting)
        groups = read_points(points_path, cases, accounting)
        with (directory / 'windows.csv').open('xb') as windows_file, \
             (directory / 'peak_ties.csv').open('xb') as ties_file, \
             (directory / 'missing_points.csv').open('xb') as missing_file:
            output.csv_row(windows_file, WINDOW_FIELDS)
            output.csv_row(ties_file, TIE_FIELDS)
            output.csv_row(missing_file, MISSING_FIELDS)
            for case in cases.values():
                accounting.last_case = case['case_id']
                accounting.check()
                details = {}
                for window in ('full', 'quality', 'later'):
                    row, detail = reduce_window(case, groups[case['case_id']], window,
                        lambda item: output.csv_row(ties_file, TIE_FIELDS, item))
                    output.csv_row(windows_file, WINDOW_FIELDS, row)
                    for missing in missing_rows(case, groups[case['case_id']], window):
                        output.csv_row(missing_file, MISSING_FIELDS, missing)
                    details[window] = detail
                completed.append(dict(identity={key: case[key] for key in IDENTITY}, windows=details))
                accounting.counts['completed_cases'] += 1
                windows_file.flush()
                ties_file.flush()
                missing_file.flush()
            output.sync(windows_file)
            output.sync(ties_file)
            output.sync(missing_file)
        accounting.check()
        receipt = accounting.receipt()
        receipt['measurement_window'] = ('Data reading through scalar reduction and CSV writes; '
                                         'cost receipt encoding/write follows and final stdout accounts for it')
        output.json('costs.json', receipt)
        return dict(status='complete_scalar_reduction', case_count=len(cases), costs=accounting.receipt())
    except Exception as error:
        output.json('failure.json', dict(status='partial_outputs_retained_no_retry',
            error_type=type(error).__name__, last_case_id=accounting.last_case,
            completed_case_count=len(completed), costs=accounting.receipt()), failure=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('run')
    command.add_argument('--cases', required=True)
    command.add_argument('--points', required=True)
    command.add_argument('--output', required=True)
    for name, value in LIMITS.items():
        command.add_argument('--' + name.replace('_', '-'), default=value,
                             type=float if name == 'max_seconds' else int)
    args = parser.parse_args(argv)
    try:
        result = run(args.cases, args.points, args.output,
                     {name: getattr(args, name) for name in LIMITS})
    except Exception as error:
        # No actual input/output locations or machine-specific exception text.
        print(json.dumps(dict(status='failed', error_type=type(error).__name__), allow_nan=False))
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
