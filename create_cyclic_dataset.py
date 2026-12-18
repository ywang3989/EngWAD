"""
Create cyclic cross-validation dataset splits.

Cyclic design (John, 1987), 3 rounds x 10 folds:
  - Each round shuffles the 10 PB samples of 0710_A (k=10..19) and the 10 KB
    samples (k=0..9) with a fixed seed. In fold f (0-based), over the shuffled order:
      test_PB  = PB[f]
      calib_PB = PB[f+1], PB[f+2]      (indices mod 10)
      train_PB = the remaining 7
      OOD_KB   = KB[f], KB[f+1]        (indices mod 10)
  - Round seeds 14169, 34092 and 47118 give the folds used in the paper.

Output per fold:  data/cyclic/round_R/fold_F/
    train.csv     — A-scans from 7 PB training samples (no label col)
    augment.csv   — A-scans from 2 KB OOD samples      (no label col)
    test.csv      — remaining 0710_A samples + all 0302 samples (no label col)
    fold_meta.json — all index/count metadata needed by train/test scripts

With no arguments the script reads the paper's data files and crop tables below.
Options let it read other data with the same structure (e.g. the synthetic example in
examples/synthetic/): --campaign-a / --campaign-b give the two CSV files, --layout a JSON
file with each specimen's grid size, and --rounds / --folds write only some folds.
"""
import argparse
import json
import numpy as np
import os

parser = argparse.ArgumentParser(description='Create the cyclic cross-validation folds.')
parser.add_argument('--campaign-a', default=os.path.join('data', 'ascan_all_0710_A.csv'),
                    help='CSV with 20 specimens: k=0-9 defective (OOD source), k=10-19 pristine')
parser.add_argument('--campaign-b', default=os.path.join('data', 'ascan_test_20260302.csv'),
                    help='CSV with 12 defective specimens used only for testing')
parser.add_argument('--layout', default=None,
                    help='JSON with per-specimen grid sizes: {"campaign_a": {"nbeam": [20 ints], '
                         '"nscan": [20 ints]}, "campaign_b": {"nbeam": [12], "nscan": [12]}}. '
                         'Default: the crop tables of the paper data below.')
parser.add_argument('--rounds', type=int, nargs='+', default=[1, 2, 3], help='rounds to write')
parser.add_argument('--folds', type=int, nargs='+', default=list(range(1, 11)), help='folds to write')
args = parser.parse_args()

# ── Cropping tables ───────────────────────────────────────────────────────────
nbeam_L_0710 = [48, 49, 49, 49, 46, 42, 48, 45, 46, 50, 49, 49, 52, 51, 53, 49, 43, 53, 46, 43]
heights_0710 = [22, 27, 26, 28, 31, 25, 26, 25, 27, 25, 26, 27, 31, 25, 25, 24, 26, 26, 27, 26]
nbeam_U_0710 = [nbeam_L_0710[i] + heights_0710[i] + 1 for i in range(20)]
nscan_L_0710 = [46, 41, 29, 36, 41, 35, 46, 36, 46, 41, 64, 45, 50, 41, 40, 41, 41, 45, 43, 36]
widths_0710  = [23, 21, 31, 26, 29, 23, 26, 27, 29, 25, 29, 31, 27, 21, 28, 22, 27, 27, 27, 29]
nscan_U_0710 = [nscan_L_0710[i] + widths_0710[i] + 1 for i in range(20)]
counts_0710  = [(nbeam_U_0710[k] - nbeam_L_0710[k]) * (nscan_U_0710[k] - nscan_L_0710[k])
                for k in range(20)]
edges_0710   = np.cumsum([0] + counts_0710)

nbeam_L_0302 = [48, 47, 52, 47, 41, 44, 56, 50, 47, 49, 44, 42]
heights_0302 = [25, 25, 28, 26, 28, 28, 28, 26, 26, 27, 26, 27]
nbeam_U_0302 = [nbeam_L_0302[i] + heights_0302[i] + 1 for i in range(12)]
nscan_L_0302 = [20, 26, 26, 23, 26, 23, 27, 28, 22, 20, 39, 34]
widths_0302  = [35, 31, 30, 31, 30, 30, 32, 27, 32, 33, 35, 30]
nscan_U_0302 = [nscan_L_0302[i] + widths_0302[i] + 1 for i in range(12)]
counts_0302  = [(nbeam_U_0302[k] - nbeam_L_0302[k]) * (nscan_U_0302[k] - nscan_L_0302[k])
                for k in range(12)]
edges_0302   = np.cumsum([0] + counts_0302)

# Grid size (nbeam, nscan) of every specimen, from the tables above or from --layout
dims_0710 = [(nbeam_U_0710[k] - nbeam_L_0710[k], nscan_U_0710[k] - nscan_L_0710[k]) for k in range(20)]
dims_0302 = [(nbeam_U_0302[k] - nbeam_L_0302[k], nscan_U_0302[k] - nscan_L_0302[k]) for k in range(12)]
if args.layout:
    with open(args.layout) as fj:
        layout = json.load(fj)
    dims_0710 = list(zip(layout['campaign_a']['nbeam'], layout['campaign_a']['nscan']))
    dims_0302 = list(zip(layout['campaign_b']['nbeam'], layout['campaign_b']['nscan']))
    if len(dims_0710) != 20 or len(dims_0302) != 12:
        raise ValueError('--layout must list 20 campaign_a and 12 campaign_b specimens')
    counts_0710 = [nb * ns for nb, ns in dims_0710]
    counts_0302 = [nb * ns for nb, ns in dims_0302]
    edges_0710  = np.cumsum([0] + counts_0710)
    edges_0302  = np.cumsum([0] + counts_0302)

# ── Load raw A-scan data ──────────────────────────────────────────────────────
print('Loading raw data...')
X_0710 = np.genfromtxt(args.campaign_a, delimiter=',').astype('f4')
X_0302 = np.genfromtxt(args.campaign_b, delimiter=',').astype('f4')
print(f'  0710_A: {X_0710.shape[0]} pixels,  0302: {X_0302.shape[0]} pixels')
for name, X, edges in (('campaign A', X_0710, edges_0710), ('campaign B', X_0302, edges_0302)):
    if X.ndim != 2 or X.shape[1] < 274 or X.shape[0] != edges[-1]:
        raise ValueError(f'{name}: expected {edges[-1]} rows x 274 columns (one A-scan per row), '
                         f'got {X.shape}; check the file and the specimen grid sizes')

# ── Helper: pixel count for 0710_A sample k ───────────────────────────────────
def count_0710(k):
    return counts_0710[k]

def count_0302(k):
    return counts_0302[k]

# ── Round seeds: these reproduce the folds used in the paper ─────────────────
round_seeds = [14169, 34092, 47118]

# ── Generate all splits ───────────────────────────────────────────────────────
for round_idx in args.rounds:
    seed = round_seeds[round_idx - 1]
    round_rng = np.random.default_rng(seed)
    pb_perm = round_rng.permutation(10).tolist()
    kb_perm = round_rng.permutation(10).tolist()
    print(f'\nRound {round_idx}  seed={seed}')
    print(f'  PB permutation: {pb_perm}')
    print(f'  KB permutation: {kb_perm}')

    for fold_0idx in range(10):
        f = fold_0idx
        fold_label = fold_0idx + 1   # 1-indexed for folder/display
        if fold_label not in args.folds:
            continue

        # ── Cyclic PB assignment (over permuted order) ────────────────────────
        test_PB_k  = 10 + pb_perm[f]
        calib_PB_k = sorted([10 + pb_perm[(f + 1) % 10], 10 + pb_perm[(f + 2) % 10]])
        exclude_pos = {f, (f + 1) % 10, (f + 2) % 10}
        train_PB_k  = sorted([10 + pb_perm[i] for i in range(10) if i not in exclude_pos])

        # ── KB OOD selection (cyclic over permutation) ────────────────────────
        OOD_KB_k = sorted([kb_perm[f % 10], kb_perm[(f + 1) % 10]])
        test_0710_KB_k = sorted([j for j in range(10) if j not in OOD_KB_k])

        # ── Output folder ─────────────────────────────────────────────────────
        folder = os.path.join('data', 'cyclic', f'round_{round_idx}', f'fold_{fold_label}')
        os.makedirs(folder, exist_ok=True)

        # ── train.csv: 7 PB samples, in k order ──────────────────────────────
        train_rows = np.vstack([X_0710[edges_0710[k]:edges_0710[k + 1]] for k in train_PB_k])
        np.savetxt(os.path.join(folder, 'train.csv'), train_rows, delimiter=',', fmt='%.6f')
        train_pixel_counts = [count_0710(k) for k in train_PB_k]

        # ── augment.csv: 2 KB OOD samples, in k order ────────────────────────
        aug_rows = np.vstack([X_0710[edges_0710[k]:edges_0710[k + 1]] for k in OOD_KB_k])
        np.savetxt(os.path.join(folder, 'augment.csv'), aug_rows, delimiter=',', fmt='%.6f')
        aug_pixel_counts = [count_0710(k) for k in OOD_KB_k]

        # ── test.csv: remaining 0710_A (sorted by k) then all 0302 ────────────
        test_0710_k_sorted = sorted(test_0710_KB_k + calib_PB_k + [test_PB_k])
        test_0710_rows = np.vstack([X_0710[edges_0710[k]:edges_0710[k + 1]] for k in test_0710_k_sorted])
        test_rows = np.vstack([test_0710_rows, X_0302])
        np.savetxt(os.path.join(folder, 'test.csv'), test_rows, delimiter=',', fmt='%.6f')

        # ── test sample metadata ──────────────────────────────────────────────
        test_sample_order = (
            [{'source': '0710', 'k': k} for k in test_0710_k_sorted]
            + [{'source': '0302', 'k': k} for k in range(12)]
        )
        test_pixel_counts = (
            [count_0710(k) for k in test_0710_k_sorted]
            + [count_0302(k) for k in range(12)]
        )
        test_dims = (
            [{'nbeam': dims_0710[k][0], 'nscan': dims_0710[k][1]} for k in test_0710_k_sorted]
            + [{'nbeam': dims_0302[k][0], 'nscan': dims_0302[k][1]} for k in range(12)]
        )
        augment_dims = [{'nbeam': dims_0710[k][0], 'nscan': dims_0710[k][1]} for k in OOD_KB_k]

        # ── fold_meta.json ────────────────────────────────────────────────────
        meta = {
            'round': round_idx,
            'fold': fold_label,
            'round_seed': seed,
            'pb_perm': pb_perm,
            'kb_perm': kb_perm,
            'train_PB_k': train_PB_k,
            'calib_PB_k': calib_PB_k,
            'test_PB_k': [test_PB_k],
            'OOD_KB_k': OOD_KB_k,
            'test_0710_KB_k': test_0710_KB_k,
            'test_0302_k': list(range(12)),
            'train_pixel_counts': train_pixel_counts,
            'augment_pixel_counts': aug_pixel_counts,
            'augment_dims': augment_dims,
            'test_sample_order': test_sample_order,
            'test_pixel_counts': test_pixel_counts,
            'test_dims': test_dims,
        }
        with open(os.path.join(folder, 'fold_meta.json'), 'w') as fj:
            json.dump(meta, fj, indent=2)

        print(f'  Fold {fold_label:2d}: train_PB={train_PB_k}  '
              f'calib_PB={calib_PB_k}  test_PB={test_PB_k}  '
              f'OOD_KB={OOD_KB_k}  '
              f'train_rows={train_rows.shape[0]}  '
              f'aug_rows={aug_rows.shape[0]}  '
              f'test_rows={test_rows.shape[0]}')

print('\nDone. Cyclic datasets created.')
