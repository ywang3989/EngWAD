"""
Regenerate Figure 4 of the EngWAD paper (nominal shear strength by group) and print
the group statistics reported in Table 1.

The strength records are not public, so this script contains no data. It reads them
from an Excel datasheet (default data/lap_shear_strength.xlsx), sheet "Strength",
which must have these columns:
    Group                    one of the four labels in GROUP_ORDER
    Nominal Strength (MPa)   nominal lap-shear strength (breaking force / bonded area)
    Used in Paper            "Yes" to include the specimen; "No" for the specimens the
                             paper excludes (delamination failures)

Usage:
    python visualize_strength.py                       # writes results/strength.png
    python visualize_strength.py --data my_sheet.xlsx --out Fig4_strength.png --show
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

SHEET = 'Strength'
GROUP_ORDER = ['100% PB', '~85% WB', '~70% WB', '<20% WB']   # x-axis order and labels of Figure 4


def load_groups(path):
    """Return {group label: strengths of the specimens used in the paper}, in figure order."""
    df = pd.read_excel(path, sheet_name=SHEET)
    unknown = sorted(set(df['Group'].dropna()) - set(GROUP_ORDER))
    if unknown:
        raise ValueError(f'{path}: unknown Group label(s) {unknown}; expected {GROUP_ORDER}')
    used = df[df['Used in Paper'].astype(str).str.strip().str.lower() == 'yes']
    groups = {g: used.loc[used['Group'] == g, 'Nominal Strength (MPa)'].astype(float).to_numpy()
              for g in GROUP_ORDER}
    empty = [g for g, v in groups.items() if v.size == 0]
    if empty:
        raise ValueError(f'{path}: no specimens marked "Yes" for group(s) {empty}')
    return groups


def main():
    parser = argparse.ArgumentParser(description='Regenerate Figure 4 and the Table 1 statistics.')
    parser.add_argument('--data', default=os.path.join('data', 'lap_shear_strength.xlsx'),
                        help='Excel datasheet with the strength records '
                             '(default: data/lap_shear_strength.xlsx)')
    parser.add_argument('--out', default=os.path.join('results', 'strength.png'),
                        help='output image path (default: results/strength.png)')
    parser.add_argument('--show', action='store_true', help='also open the figure in a window')
    args = parser.parse_args()

    groups = load_groups(args.data)

    print('Table 1: nominal shear strength by group (mean ± sample standard deviation)')
    for name, v in groups.items():
        print(f'  {name:<8} n = {v.size:>2}   {v.mean():.3f} ± {v.std(ddof=1):.3f} MPa')

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.boxplot(list(groups.values()))
    ax.set_xticks(range(1, len(groups) + 1), list(groups))
    ax.set_ylabel('Nominal Shear Strength [MPa]')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f'Figure 4 written to {args.out}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
