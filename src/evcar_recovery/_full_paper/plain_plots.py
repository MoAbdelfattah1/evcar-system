"""Basic plots of the recalculated EVCAR values (default Matplotlib style).

The plots read only the CSV files written by the numeric route under
numeric/. They are plain views of the numbers, not the manuscript figures.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def draw(output):
    output = Path(output)
    numeric = output / 'numeric'
    plots = output / 'plain_plots'
    plots.mkdir(exist_ok=True)
    durations = pd.read_csv(numeric / 'comparison/duration_figure_values.csv')
    measures = list(dict.fromkeys(durations['measure']))
    fig, axes = plt.subplots(1, len(measures), figsize=(3.5 * len(measures), 3.5))
    for ax, measure in zip(axes, measures):
        part = durations[durations['measure'] == measure].sort_values('dur')
        ax.plot(part['dur'], part['nsga_change'], marker='o')
        ax.set_title(measure)
        ax.set_xlabel('Outage duration (h)')
    fig.suptitle('Change with the selected EVCAR policy against no recovery system')
    fig.tight_layout()
    fig.savefig(plots / 'duration_values.png')
    plt.close(fig)
    pareto = pd.read_csv(numeric / 'calibration/calibration_pareto.csv')
    fig, ax = plt.subplots()
    ax.scatter(pareto['service'], pareto['recovery_h'])
    ax.set_xlabel('service')
    ax.set_ylabel('recovery_h')
    ax.set_title('Calibration Pareto front')
    fig.savefig(plots / 'calibration_pareto.png')
    plt.close(fig)
    flows = pd.read_csv(numeric / 'actions/actions_flow_summary.csv')
    fig, ax = plt.subplots()
    ax.bar(flows['case'], flows['moved_pct'])
    ax.set_ylabel('Requests moved to a powered district (%)')
    ax.set_title('Redistribution Agent actions')
    fig.savefig(plots / 'actions_moved_share.png')
    plt.close(fig)
    allowances = pd.read_csv(numeric / 'actions/actions_allowances.csv')
    districts = allowances[allowances['kind'] == 'district']
    fig, ax = plt.subplots()
    for case, part in districts.groupby('case'):
        ax.plot(part['item'], part['allowance'], marker='o', label=case)
    ax.set_ylabel('Charging allowance')
    ax.set_title('Charging allowance by district')
    ax.legend()
    fig.savefig(plots / 'actions_allowances.png')
    plt.close(fig)
    return sorted(p.name for p in plots.glob('*.png'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    print(json.dumps(draw(parser.parse_args().output)))
