"""Run the three worked evaluation controls from the released scalar inputs."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from hapt_multimodal.ridge_selection import grid
from resource_windows import peak_crossover


ANALYSES = Path(__file__).resolve().parent
OPPORTUNITIES = ANALYSES / 'sensor_study/results/confirmation_summary/age_opportunity_rates.csv'
RATE_FIELDS = ('unadmitted_rate', 'admitted_rejected_rate', 'accepted_wrong_rate', 'accepted_correct_rate')


def opportunity_summary(path, model, population, ages):
    """Average the released equal-stratum rates over ages, then condition on eligibility."""
    by_delay = defaultdict(dict)
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['population'] != population or row['model'] != model:
                continue
            delay, age = int(row['delay']), int(row['age'])
            rates = [float(row[field]) for field in RATE_FIELDS]
            if (age in by_delay[delay] or row['any_missing_required_cell'] != 'False'
                    or not all(0 <= rate <= 1 for rate in rates) or abs(sum(rates) - 1) > 1e-10):
                raise ValueError(f'Invalid opportunity partition at delay {delay}, age {age}')
            by_delay[delay][age] = rates
    if not by_delay or any(set(ages) != set(cells) for cells in by_delay.values()):
        raise ValueError('Incomplete age windows')
    out = {}
    for delay, cells in sorted(by_delay.items()):
        unadmitted, rejected, wrong, correct = map(mean, zip(*(cells[age] for age in ages)))
        eligible = wrong + correct
        out[delay] = {'unadmitted': unadmitted, 'admitted_rejected': rejected, 'admitted_and_accepted': eligible,
                      'Q': correct, 'accuracy_among_admitted_and_accepted': correct / eligible if eligible else None}
    return out


def run(counts, histories, opportunity_rates, state_accounts):
    clock = (grid.align_receipts(histories) if histories else
             json.loads(grid.DEFAULT.with_name('receipt_clock_summary.json').read_text(encoding='utf-8')))
    crossovers, components = peak_crossover.analyze(state_accounts)
    return {
        'common_penalty_search_HAPT_development': grid.summarize(counts),
        'feedback_receipt_fixed_HAPT_replays': {'source': 'reduced given histories' if histories else 'released check', **clock},
        'calendar_opportunity_DSADS_exact_base_10': opportunity_summary(opportunity_rates, 'exact@10', 'eligible', range(12)),
        'scheduled_peak_ordering_Image': crossovers,
        'scheduled_peak_by_component_Image': components['ranges'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid-counts', type=Path, nargs='+', default=[grid.DEFAULT])
    parser.add_argument('--receipt-histories', type=Path, nargs=2, metavar='CONDITIONS')
    parser.add_argument('--opportunity-rates', type=Path, default=OPPORTUNITIES)
    parser.add_argument('--state-accounts', type=Path, default=peak_crossover.DATA)
    args = parser.parse_args()
    print(json.dumps(run(args.grid_counts, args.receipt_histories, args.opportunity_rates, args.state_accounts),
                     indent=2, allow_nan=False))
