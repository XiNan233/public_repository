"""Reproduce the HAPT development-only comparison on a common ridge grid."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys


GRID = (0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
ARMS = ('fd', 'fd_plus_beta')
MODES = ('acc', 'gyro')
BASES = (0.001, 10.0)
COUNTS = ('q_hit', 'q_n', 'old_hit', 'old_n')
KEYS = ('view', 'arm', 'base', 'schedule', 'delay', 'participant')
HAPT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(__file__).with_name('development_counts.csv')


def read_protocol():
    return json.loads((HAPT_ROOT / 'protocol.json').read_text(encoding='utf-8'))


def write_counts(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow((*KEYS, *COUNTS))
        writer.writerows(rows)


def summarize(paths):
    protocol = read_protocol()
    d = protocol['design']
    participants = protocol['participants']['development']
    counts = {}
    for path in paths:
        with path.open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                key = (row['view'], row['arm'], float(row['base']), int(row['schedule']), int(row['delay']),
                       int(row['participant']))
                values = [int(row[field]) for field in COUNTS]
                if key in counts or not (0 <= values[0] <= values[1] and 0 <= values[2] <= values[3]
                                         and values[1] > 0 and values[3] > 0):
                    raise ValueError('Duplicate or invalid development observation')
                counts[key] = values
    expected = len(MODES) * len(ARMS) * len(GRID) * len(d['seeds']) * len(d['delays']) * len(participants)
    if len(counts) != expected:
        raise ValueError('Incomplete development grid')

    def aggregate(view, arm, base, schedules, cohort, delays):
        cell_rates = []
        for seed in schedules:
            for delay in delays:
                rows = [counts[view, arm, base, seed, delay, person] for person in cohort]
                q_hit, q_n, old_hit, old_n = map(sum, zip(*rows))
                cell_rates.append((Fraction(q_hit, q_n), Fraction(old_hit, old_n)))
        return tuple(sum(rates) / len(cell_rates) for rates in zip(*cell_rates))

    def pp(value):
        return float(value * 100)

    schedules = d['seeds']
    result = {}
    for view in MODES:
        def rate_table(selection_schedules, selection_people):
            return {(arm, base): aggregate(view, arm, base, selection_schedules, selection_people, d['delays'])
                    for arm in ARMS for base in GRID}

        def select(grid, rates):
            floor = rates['fd', 10.0][1] - Fraction(1, 100)
            return [max((base for base in grid if rates[arm, base][1] >= floor),
                        key=lambda base: (rates[arm, base][0], -base)) for arm in ARMS]

        def compare(bases, evaluation_schedules, evaluation_people, delays, *, held_reference=None):
            fd, rfd = [aggregate(view, arm, base, evaluation_schedules, evaluation_people, delays)
                       for arm, base in zip(ARMS, bases)]
            comparison = {'Q': pp(rfd[0] - fd[0]), 'old': pp(rfd[1] - fd[1])}
            if held_reference is not None:
                comparison['old_minus_held_reference_pp'] = {
                    'fd': pp(fd[1] - held_reference),
                    'fd_plus_beta': pp(rfd[1] - held_reference),
                }
            return comparison

        rates = rate_table(schedules, participants)
        pair = select(GRID, rates)
        two = select(BASES, rates)
        def held_fold(training_schedules, training_people, held_schedules, held_people):
            retained = rate_table(training_schedules, training_people)
            held_fd10_old = aggregate(view, 'fd', 10.0, held_schedules, held_people, d['delays'])[1]
            held_reference = held_fd10_old - Fraction(1, 100)
            fold = {
                'selection_old_floor_percent': pp(retained['fd', 10.0][1] - Fraction(1, 100)),
                'held_old_reference_percent': pp(held_reference),
            }
            for name, candidates in (('two_point', BASES), ('eight_point', GRID)):
                bases = select(candidates, retained)
                scores = compare(bases, held_schedules, held_people, d['delays'], held_reference=held_reference)
                fold[name] = {'bases_fd_rfd': bases, **scores}
            return fold

        held = {
            'person': {person: held_fold(schedules, [p for p in participants if p != person], schedules, [person])
                       for person in participants},
            'schedule': {seed: held_fold([s for s in schedules if s != seed], participants, [seed], participants)
                         for seed in schedules},
        }
        fold_means = {unit: {name: {endpoint: sum(row[name][endpoint] for row in folds.values()) / len(folds)
                                   for endpoint in ('Q', 'old')} for name in ('two_point', 'eight_point')}
                      for unit, folds in held.items()}
        fixed_pair = {seed: compare(pair, [s for s in schedules if s != seed], participants, d['delays'])
                      for seed in schedules}
        grid_checks = {}
        for name, candidates in (('two_plus_upper_endpoint', (*BASES, GRID[-1])), ('through_base_10', GRID[:-1])):
            selected = select(candidates, rates)
            grid_checks[name] = {'bases_fd_rfd': selected, **compare(selected, schedules, participants, d['delays'])}
        arm_frontiers = {}
        for arm in ARMS:
            arm_frontiers[arm] = [base for base in GRID if not any(
                all(a >= b for a, b in zip(rates[arm, other], rates[arm, base]))
                and rates[arm, other] != rates[arm, base] for other in GRID)]
        result[view] = {
            'old_floor_percent': pp(rates['fd', 10.0][1] - Fraction(1, 100)),
            'selected_bases_fd_rfd': pair, 'difference_pp': compare(pair, schedules, participants, d['delays']),
            'two_point_bases_fd_rfd': two, 'two_point_difference_pp': compare(two, schedules, participants, d['delays']),
            'fixed_pair_omit_schedule_pp': fixed_pair, 'within_arm_pareto_bases': arm_frontiers,
            'reselect_and_report_held_schedule_pp': {k: v['eight_point'] for k, v in held['schedule'].items()},
            'reselect_and_report_held_person_pp': {k: v['eight_point'] for k, v in held['person'].items()},
            'same_held_folds_pp': held, 'unweighted_fold_means_pp': fold_means,
            'full_panel_grid_checks_pp': grid_checks,
            'selected_eight_point_pair_by_delay_pp': {delay: compare(pair, schedules, participants, [delay])
                                                     for delay in d['delays']},
            'table': [{'arm': arm, 'base': base, 'Q': pp(q), 'old': pp(old)}
                      for (arm, base), (q, old) in rates.items()],
        }
    return result


def replay(view, data):
    import numpy as np
    from threadpoolctl import threadpool_limits

    sys.path.insert(0, str(HAPT_ROOT.parents[1]))
    from analyses.hapt_multimodal import hapt_readouts as hapt

    protocol = read_protocol()
    d = dict(protocol['design'], monitored_modality=view)
    hapt.hapt_contract(d)
    arrays = []
    for split in ('train', 'development'):
        x, y, people = [np.load(data / split / name, allow_pickle=False)
                        for name in ('features.npy', 'labels.npy', 'subject_ids.npy')]
        if (x.shape != (len(y), 18) or x.dtype != np.float32 or not np.isfinite(x).all()
                or y.shape != people.shape or people.shape != (len(x),)
                or y.dtype != np.int64 or people.dtype != np.int64
                or set(people.tolist()) != set(protocol['participants'][split])):
            raise ValueError('Input does not match the HAPT development protocol')
        arrays.extend((x[:, hapt.MODALITY[view]], y, people))
    train, train_y, _, panel, panel_y, people = arrays

    def row_keys(x):
        return {row.tobytes() for row in np.where(x == 0, np.float32(0), x)}

    if row_keys(train) & row_keys(panel):
        raise ValueError('Feature rows overlap across participant splits')
    # The release reused the two existing bases. A complete replay adds their 24 trajectories.
    observer = hapt.BoundedObserver(dict(d, max_solves=1440))
    rows = []
    with threadpool_limits(limits=1):
        for schedule in d['seeds']:
            plan = hapt.schedule(train_y, panel_y, people, d, schedule)
            for delay in d['delays']:
                common_gate = None
                for base in GRID:
                    for arm in ARMS:
                        item = hapt.run_condition(train, train_y, panel, panel_y, people, plan, d,
                                                  schedule, delay, arm, base, observer)
                        gate = [ep['gate_digest'] for ep in item['history']]
                        if common_gate is not None and gate != common_gate:
                            raise ValueError('Feedback or rejection differs across the paired conditions')
                        common_gate = gate
                        summary = hapt.publish_summary(item, {}, d)
                        if summary['state_violations']:
                            raise ValueError('State accounting cap exceeded')
                        rows.extend((view, arm, base, schedule, delay, row['subject'],
                                     *(row[field] for field in COUNTS)) for row in summary['subjects'])
    return rows


def align_receipts(paths):
    protocol = read_protocol()
    design = protocol['design']
    standing = ('exact', 'exact_plus_beta', *ARMS)
    pairs = participant_pairs = common_arriving_pairs = 0
    seen_views = set()
    fields = ('old_n', 'old_hit', 'unknown_n', 'unknown_accepted')
    for path in paths:
        receipt = json.loads(path.with_name('receipt.json').read_text(encoding='utf-8'))
        view = receipt['modality']
        if view not in MODES or view in seen_views or receipt['phase'] != 'confirmation' or receipt['status'] != 'completed':
            raise ValueError('Expected completed fixed-base confirmation receipts from the two distinct views')
        seen_views.add(view)
        with path.open(encoding='utf-8') as stream:
            histories = {}
            for line in stream:
                row = json.loads(line)
                if row['arm'] in standing:
                    key = (row['arm'], row['ridge'], row['seed'], row['delay'])
                    if key in histories:
                        raise ValueError('Duplicate standing condition')
                    histories[key] = row['history']
        if len(histories) != 48:
            raise ValueError('Expected 48 standing conditions from one fixed HAPT view')
        for arm in standing:
            for base in BASES:
                for schedule in design['seeds']:
                    early = histories[arm, base, schedule, 4]
                    late = histories[arm, base, schedule, 8]
                    if len(early) != design['episodes'] or len(late) != design['episodes']:
                        raise ValueError('Incomplete episode histories')
                    for episode, (left, right) in enumerate(zip(early, late[4:])):
                        if (left['episode'] != episode or right['episode'] != episode + 4
                                or any(left[k] != right[k] for k in ('counts', 'beta', 'cutoff'))):
                            raise ValueError('Support, correction or cutoff differs at the aligned receipt')
                        pairs += 1
                        left_people, right_people = (sorted(item['by_subject'], key=lambda r: r['subject'])
                                                    for item in (left, right))
                        if ([r['subject'] for r in left_people] != sorted(protocol['participants']['confirmation'])
                                or [(r['subject'], *(r[k] for k in fields)) for r in left_people]
                                != [(r['subject'], *(r[k] for k in fields)) for r in right_people]):
                            raise ValueError('Participant, old-class or unknown-class count mismatch')
                        participant_pairs += len(left_people)
                        # All three arrivals are inside both planned age windows at these visits.
                        if max(design['arrivals']) <= episode < min(design['arrivals']) + design['ages'] - 4:
                            if [(row['q_n'], row['q_hit']) for row in left_people] != [
                                    (row['q_n'], row['q_hit']) for row in right_people]:
                                raise ValueError('Arriving-class count mismatch on the common fixed panel')
                            common_arriving_pairs += len(left_people)
    return {'paired_support_correction_and_cutoff_rows': pairs,
            'paired_participant_old_and_unknown_count_rows': participant_pairs,
            'paired_participant_arriving_count_rows_on_common_panel': common_arriving_pairs,
            'delay_four_episodes': [0, design['episodes'] - 5],
            'delay_eight_episodes': [4, design['episodes'] - 1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    table = commands.add_parser('summarize', help='Reduce released or replayed participant counts')
    table.add_argument('counts', type=Path, nargs='*')
    run = commands.add_parser('replay', help='Replay one view on fitting and development participants')
    run.add_argument('--view', choices=MODES, required=True)
    run.add_argument('--data', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    clock = commands.add_parser('align-receipts', help='Check stored confirmation scalars on the receipt clock')
    clock.add_argument('histories', type=Path, nargs=2, metavar='CONDITIONS')
    args = parser.parse_args()
    if args.command == 'summarize':
        print(json.dumps(summarize(args.counts or [DEFAULT]), indent=2, allow_nan=False))
    elif args.command == 'align-receipts':
        if args.histories[0].resolve() == args.histories[1].resolve():
            parser.error('Supply the two distinct sensor views')
        print(json.dumps(align_receipts(args.histories), indent=2))
    else:
        if args.output.exists():
            parser.error('Choose a new output CSV')
        write_counts(args.output, replay(args.view, args.data))


if __name__ == '__main__':
    main()
