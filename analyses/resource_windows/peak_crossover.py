"""Summarize when the paired Image scheduled-peak ranking changes."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean


DATA = Path(__file__).with_name('data')
COMPARATORS = {
    'correction_controls': 'correction_matched_exact_ridge',
    'selected_ridge_policies': 'exact_ridge',
    'fixed_policy_repetitions': 'exact_ridge',
}
SCHEDULED_PHASES = {'before_prediction', 'after_query_enqueue', 'before_checkpoint'}
SIZE_FIELDS = ('contract_bytes', 'resident_bytes', 'restored_contract_bytes',
               'restored_resident_bytes', 'serialized_bytes', 'charged_bytes')


def analyze(data):
    """Return the charged crossover and the separate same-pair peak comparisons."""
    cases = {}
    pairs = defaultdict(dict)
    with (data / 'cases.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            study, arm, layout = (row[key] for key in ('study', 'arm', 'layout'))
            if row['domain'] != 'Image' or study not in COMPARATORS:
                continue
            if arm == COMPARATORS[study] and layout == 'retained_replay':
                side = 'replay'
            elif arm == 'rfd_ridge' and layout == 'fixed_capacity':
                side = 'rfd'
            else:
                continue
            key = (study, int(row['seed']), int(row['delay']))
            if side in pairs[key] or row['case_id'] in cases:
                raise ValueError('Duplicate paired case')
            pairs[key][side] = row['case_id']
            cases[row['case_id']] = (int(row['episodes']), int(row['last_quality_episode']))
    observations = defaultdict(dict)
    with (data / 'points.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            case = row['case_id']
            if case not in cases or row['scheduled'] != '1':
                continue
            if row['missing'] == '1':
                raise ValueError('Missing scheduled charge in a required Image pair')
            kind = row['observation_kind']
            if kind == 'initial':
                position = (-1, 'initial')
            elif kind == 'final':
                position = (int(row['anchor_episode']), 'final')
            else:
                position = (int(row['episode']), row['phase'])
            if position in observations[case]:
                raise ValueError('Duplicate scheduled observation')
            sizes = {field: int(row[field]) for field in SIZE_FIELDS}
            if min(sizes.values()) < 0 or sizes['charged_bytes'] != 4096 + max(sizes[f] for f in SIZE_FIELDS[:-1]):
                raise ValueError(f'Inconsistent scheduled account for {case} at {position}')
            observations[case][position] = sizes

    def window_statistics(case):
        episodes, cutoff = cases[case]
        accounts = observations[case]
        points = {position: sizes['charged_bytes'] for position, sizes in accounts.items()}
        expected = {(episode, phase) for episode in range(episodes) for phase in SCHEDULED_PHASES}
        if points.keys() != expected | {(-1, 'initial'), (episodes - 1, 'final')}:
            raise ValueError('Incomplete scheduled trajectory')
        peak = points[-1, 'initial']
        values = []
        for episode in range(episodes):
            peak = max(peak, *(points[episode, phase] for phase in SCHEDULED_PHASES))
            if episode == episodes - 1:
                peak = max(peak, points[episode, 'final'])
            values.append(peak)
        quality = [charge for (episode, _), charge in points.items() if episode <= cutoff]
        component_peaks = {}
        for window, end in (('quality', cutoff), ('full', episodes - 1)):
            positions = [v for (e, _), v in accounts.items() if e <= end]
            component_peaks[window] = {field: max(row[field] for row in positions) for field in SIZE_FIELDS}
        return {'peaks': values, 'quality_mean_bytes': mean(quality), 'full_mean_bytes': mean(points.values()),
                'component_peaks': component_peaks}

    output = []
    paired_fields = []
    for (study, seed, delay), pair in sorted(pairs.items()):
        replay, rfd = pair['replay'], pair['rfd']
        if cases[replay] != cases[rfd]:
            raise ValueError('Paired horizons disagree')
        _, cutoff = cases[replay]
        rfd_stats, replay_stats = (window_statistics(case) for case in (rfd, replay))
        for field in SIZE_FIELDS:
            row = {'study': study, 'seed': seed, 'delay': delay, 'replay_case': replay, 'rfd_case': rfd, 'field': field}
            for window in ('quality', 'full'):
                reference = replay_stats['component_peaks'][window][field]
                sketch = rfd_stats['component_peaks'][window][field]
                row[f'{window}_replay_bytes'] = reference
                row[f'{window}_rfd_bytes'] = sketch
                row[f'{window}_change_percent'] = 100 * (sketch - reference) / reference
            paired_fields.append(row)
        difference = [a - b for a, b in zip(rfd_stats['peaks'], replay_stats['peaks'])]
        first = next((index for index, value in enumerate(difference) if value < 0), None)
        output.append({'study': study, 'seed': seed, 'delay': delay, 'last_quality_episode': cutoff,
                       'first_lower_rfd_peak_episode': first,
                       'receipt_frontier_at_crossing': None if first is None else first - delay,
                       'recrossed_afterward': None if first is None else any(v >= 0 for v in difference[first + 1:]),
                       'quality_peak_difference_bytes': difference[cutoff], 'full_peak_difference_bytes': difference[-1],
                       'quality_mean_difference_bytes': rfd_stats['quality_mean_bytes'] - replay_stats['quality_mean_bytes'],
                       'full_mean_difference_bytes': rfd_stats['full_mean_bytes'] - replay_stats['full_mean_bytes'],
                       'cumulative_peak_difference_bytes': difference})
    if len(output) != 20:
        raise ValueError('Expected twenty paired Image comparisons')
    ranges = {}
    for field in SIZE_FIELDS:
        rows = [row for row in paired_fields if row['field'] == field]
        ranges[field] = {'pairs': len(rows), 'quality_higher_and_full_lower': sum(
            row['quality_change_percent'] > 0 > row['full_change_percent'] for row in rows)}
        for window in ('quality', 'full'):
            changes = [row[f'{window}_change_percent'] for row in rows]
            ranges[field][f'{window}_range_percent'] = [min(changes), max(changes)]
    return output, {'ranges': ranges, 'paired_field_peaks': paired_fields}


def summarize(data):
    return analyze(data)[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--components', action='store_true',
                        help='Report each recorded size field and charge separately for the same twenty pairs')
    args = parser.parse_args()
    crossover, components = analyze(args.data)
    print(json.dumps(components if args.components else crossover, indent=2, allow_nan=False))
