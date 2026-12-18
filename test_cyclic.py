"""
Test EngWAD, WAD, EngAD, AD for every (round, fold) in the cyclic dataset.
Also computes an FFT baseline independently.

Reads from:
  data/cyclic/round_R/fold_F/{train.csv, test.csv, fold_meta.json}
  model_para/cyclic/round_R/fold_F/{variant}.pth
 
Writes to:
  results/cyclic/master_results.csv  (one row per round × fold × variant)

Score pipeline (TransAE):
  - feat_selection = 'b': normalize h and z scores separately, take max, exp
  - pixel threshold  = 95th percentile of calib PB pixel scores
  - sample threshold = max(mu_calib, 0.05) + 3/sqrt(n_calib) * sigma_calib

Score pipeline (FFT baseline):
  - get_fft_max_amplitude → normalize → exp  (mirrors test_FFT.py)
  - same threshold derivation from calib PB

Command-line options --variants, --rounds and --folds test only those (default: all).
"""
import argparse
import json
import csv
import os
import time
import numpy as np
import torch

from utlis import (per_series_zscore, numpy_per_series_zscore,
                   memory_processing_fast_ContraAE, filter_by_iforest,
                   get_fft_max_amplitude)
import torch.nn.functional as F
from models import TransAE, MemAE1D, DeepSVDD1D, PINN1D, compute_R_magnitude
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using {device} device')

# ── Hyperparameters ───────────────────────────────────────────────────────────
depth       = 274
r           = 4
h_dim       = 128
p_dim       = 128
batch_size  = 512
quantile    = 95
keep_ratio  = 0.999

# ── Evaluation mode ───────────────────────────────────────────────────────────
eval_mode = 'main'   # 'main' | 'sens_r' | 'sens_lam' | 'sens_N'
model_variants = ['EngWAD', 'WAD', 'EngAD', 'AD', 'DeepSVDD', 'MemAE', 'PINN', 'FFT']
# model_variants = ['EngWAD']
round_start = 1
round_end   = 3

parser = argparse.ArgumentParser(description='Test the trained models on the cyclic folds.')
parser.add_argument('--variants', nargs='+', default=model_variants)
parser.add_argument('--rounds', type=int, nargs='+', default=list(range(round_start, round_end + 1)))
parser.add_argument('--folds', type=int, nargs='+', default=list(range(1, 11)))
args = parser.parse_args()
model_variants = args.variants

# Sensitivity configs (used only when eval_mode != 'main')
sens_r_values  = [3, 4, 5]   # must match r_values in train_cyclic_sens_r.py
_slc = [0.1, 0.5, 1.0]; _slw = [1.0, 5.0, 10.0]; _skip = {(0.5, 5.0)}
sens_lam_pairs = [(lc, lw) for lc in _slc for lw in _slw if (lc, lw) not in _skip]
sens_N_names   = ['Np5', 'Np6', 'Nb128', 'Nb512', 'Nood1']  # must match N_configs in train_cyclic_sens_N.py

# For MemAE
z_dim_memae  = 8
mem_dim      = 20
shrink_thres = 0.025

# For DeepSVDD
z_dim_svdd   = 8

# For PINN — must match train_cyclic_pinn.py exactly
import math as _math
z_dim_pinn    = 32
K1_scale_pinn = 1.0    # MPa/nm
seg_start_pinn = 150
seg_end_pinn   = 200

_rho   = 1530;  _c   = 2820    # adherend: kg/m³, m/s
_rho_A = 1214;  _c_A = 2820    # adhesive: kg/m³, m/s
_t_A   = 2e-4;  _f   = 7.5e6  # adhesive thickness [m], frequency [Hz]
_omega = 2 * _math.pi * _f
K2_pinn          = 1.0                                      # MPa/nm
r_pinn           = (_rho * _c) / (_rho_A * _c_A)
kA_tA_pinn       = (_omega / _c_A) * _t_A
rho_c_omega_pinn = _rho * _c * _omega / 1e15               # MPa/nm

# ── Output ────────────────────────────────────────────────────────────────────
results_dir = os.path.join('results', 'cyclic')
os.makedirs(results_dir, exist_ok=True)
_csv_name    = {'main': 'master_results.csv',
                'sens_r': 'master_results_sens_r.csv',
                'sens_lam': 'master_results_sens_lam.csv',
                'sens_N': 'master_results_sens_N.csv'}[eval_mode]
results_path = os.path.join(results_dir, _csv_name)

csv_header = [
    'round', 'fold', 'variant',
    'p0710_acc', 'p0710_prec', 'p0710_rec', 'p0710_f1', 'p0710_far', 'p0710_auroc', 'p0710_auprc',
    'p0302_acc', 'p0302_prec', 'p0302_rec', 'p0302_f1', 'p0302_far', 'p0302_auroc', 'p0302_auprc',
    'all_acc',   'all_prec',   'all_rec',   'all_f1',   'all_far',   'all_auroc',   'all_auprc',
    'pixel_thre', 'sample_thre',
]

with open(results_path, 'w', newline='') as f:
    csv.writer(f).writerow(csv_header)


def compute_metrics(y_true, y_pred_score, sample_thre):
    y_pred_label = (y_pred_score >= sample_thre).astype(int)
    acc  = accuracy_score(y_true, y_pred_label)
    prec = precision_score(y_true, y_pred_label, zero_division=0)
    rec  = recall_score(y_true, y_pred_label, zero_division=0)
    f1   = f1_score(y_true, y_pred_label, zero_division=0)
    # FAR (False Alarm Rate) = FP / (FP + TN) = 1 − Specificity
    # NaN when no negative samples exist
    neg = (y_true == 0)
    if neg.sum() == 0:
        far = float('nan')
    else:
        fp = int(((y_pred_label == 1) & neg).sum())
        tn = int(((y_pred_label == 0) & neg).sum())
        far = fp / (fp + tn + 1e-10)
    try:
        auroc = roc_auc_score(y_true, y_pred_score)
    except ValueError:
        auroc = float('nan')
    try:
        auprc = average_precision_score(y_true, y_pred_score)
    except ValueError:
        auprc = float('nan')
    return acc, prec, rec, f1, far, auroc, auprc


# ── Main loop ─────────────────────────────────────────────────────────────────
from collections import defaultdict
engwad_not_best_folds = []
eval_times     = defaultdict(list)   # variant → list of per-fold total seconds
eval_breakdown = defaultdict(list)   # variant → list of {component: seconds} per fold

_round_range = args.rounds if eval_mode == 'main' else [3]
for round_idx in _round_range:
    for fold_idx in args.folds:
        fold_dir = os.path.join('data', 'cyclic', f'round_{round_idx}', f'fold_{fold_idx}')
        with open(os.path.join(fold_dir, 'fold_meta.json')) as fj:
            meta = json.load(fj)

        # ── Load test data ────────────────────────────────────────────────────
        test_raw = np.genfromtxt(os.path.join(fold_dir, 'test.csv'),
                                 delimiter=',').astype('f4')
        test_signals = test_raw[:, :depth]   # (N_test_pixels, depth)

        # Edge array for test samples
        test_counts  = meta['test_pixel_counts']
        test_edges   = np.cumsum([0] + test_counts)
        test_dims    = meta['test_dims']
        n_test_samp  = len(meta['test_sample_order'])

        # ── Classify each sample in test.csv ─────────────────────────────────
        calib_PB_set = set(meta['calib_PB_k'])
        test_PB_set  = set(meta['test_PB_k'])

        calib_samp_idx  = []   # calib PB (threshold calibration only, excluded from metrics)
        idx_0710kb      = []   # 0710 KB test samples
        idx_0302        = []   # 0302 samples
        idx_test_pb     = []   # 1 PB test sample

        for i, s in enumerate(meta['test_sample_order']):
            src, k = s['source'], s['k']
            if src == '0710' and k in calib_PB_set:
                calib_samp_idx.append(i)
            elif src == '0710' and k in test_PB_set:
                idx_test_pb.append(i)
            elif src == '0710':
                idx_0710kb.append(i)
            else:
                idx_0302.append(i)

        # Combined index and ground truth for the three evaluation groups
        # Group 1: all 0710 test samples (1 PB negative + 8 KB positive)
        idx_0710 = idx_0710kb + idx_test_pb
        y_0710   = np.array([1]*len(idx_0710kb) + [0]*len(idx_test_pb))
        # Group 2: 0302 only
        y_0302   = np.ones(len(idx_0302), dtype=int)
        # Group 3: all combined
        idx_all  = idx_test_pb + idx_0710kb + idx_0302
        y_all    = np.array([0]*len(idx_test_pb) + [1]*len(idx_0710kb) + [1]*len(idx_0302))


        # ── Prepare shared tensors ────────────────────────────────────────────
        pixel_score_dict = {}
        fold_accs        = {}

        X_test_t = per_series_zscore(
            torch.from_numpy(test_signals).view(-1, 1, depth)
        ).float().to(device)

        _transae = {'EngWAD', 'WAD', 'EngAD', 'AD'}
        if any(v in _transae for v in model_variants) or eval_mode != 'main':
            train_raw = np.genfromtxt(os.path.join(fold_dir, 'train.csv'),
                                      delimiter=',').astype('f4')
            X_train_t = per_series_zscore(
                torch.from_numpy(train_raw[:, :depth]).view(-1, 1, depth)
            ).float().to(device)

        # ── Build sensitivity jobs (custom ckpt paths override for sens modes) ─
        if eval_mode == 'sens_r':
            _ckpt_override = {
                f'EngWAD_r{rv}': os.path.join('model_para', 'cyclic_sens_r',
                                               f'r_{rv}', f'fold_{fold_idx}', 'EngWAD.pth')
                for rv in sens_r_values
            }
            _loop_variants = list(_ckpt_override.keys())
        elif eval_mode == 'sens_lam':
            _ckpt_override = {
                f'lc{lc}_lw{lw}': os.path.join('model_para', 'cyclic_sens_lam',
                                                 f'lc{lc}_lw{lw}', f'fold_{fold_idx}', 'EngWAD.pth')
                for lc, lw in sens_lam_pairs
            }
            _loop_variants = list(_ckpt_override.keys())
        elif eval_mode == 'sens_N':
            _ckpt_override = {
                name: os.path.join('model_para', 'cyclic_sens_N',
                                   name, f'fold_{fold_idx}', 'EngWAD.pth')
                for name in sens_N_names
            }
            _loop_variants = list(_ckpt_override.keys())
        else:
            _ckpt_override = {}
            _loop_variants = model_variants

        # ── Unified scoring loop ──────────────────────────────────────────────
        for variant in _loop_variants:
            _t0 = time.perf_counter()

            if variant in _transae or variant in _ckpt_override:
                ckpt_path = _ckpt_override.get(variant) or os.path.join(
                    'model_para', 'cyclic',
                    f'round_{round_idx}', f'fold_{fold_idx}', f'{variant}.pth')
                if not os.path.exists(ckpt_path):
                    print(f'  [missing] {ckpt_path} — skip')
                    continue
                print(f'  R{round_idx}F{fold_idx} {variant}: scoring...')
                _ta = time.perf_counter()
                model = TransAE(c_in=1, r=r, h_dim=h_dim, p_dim=p_dim).to(device)
                model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=True)
                model.eval()
                _t_load = time.perf_counter() - _ta

                _ta = time.perf_counter()
                with torch.no_grad():
                    z_tr, h_tr, _ = model.encode_to_proj(X_train_t)
                _t_bank = time.perf_counter() - _ta

                _ta = time.perf_counter()
                h_np = h_tr.view(h_tr.shape[0], -1).cpu().numpy()
                z_np = z_tr.view(z_tr.shape[0], -1).cpu().numpy()
                keep_h, _ = filter_by_iforest(h_np, keep_ratio=keep_ratio)
                keep_z, _ = filter_by_iforest(z_np, keep_ratio=keep_ratio)
                h_bank = h_tr[keep_h]; z_bank = z_tr[keep_z]
                _t_iforest = time.perf_counter() - _ta

                _ta = time.perf_counter()
                raw = np.zeros((X_test_t.shape[0], 2), dtype='f4')
                for start in range(0, X_test_t.shape[0], batch_size):
                    Xb = X_test_t[start:start + batch_size]
                    raw[start:start + batch_size, 0] = memory_processing_fast_ContraAE(
                        model, h_bank, Xb, R=1, feat_selection='h')
                    raw[start:start + batch_size, 1] = memory_processing_fast_ContraAE(
                        model, z_bank, Xb, R=1, feat_selection='z')
                _t_score = time.perf_counter() - _ta

                _ta = time.perf_counter()
                raw_min = np.min(raw, axis=0, keepdims=True)
                raw_max = np.max(raw, axis=0, keepdims=True)
                pixel_score_dict[variant] = np.exp(
                    np.max(2 * (raw - raw_min) / (raw_max - raw_min + 1e-8) - 1, axis=1))
                _t_norm = time.perf_counter() - _ta

                _bd = {'load': _t_load, 'bank': _t_bank,
                       'iforest': _t_iforest, 'score': _t_score, 'norm': _t_norm}

            elif variant == 'FFT':
                print(f'  R{round_idx}F{fold_idx} FFT: scoring...')
                _ta = time.perf_counter()
                X_np  = numpy_per_series_zscore(test_signals)
                fraw  = get_fft_max_amplitude(X_np, seg_start=150, seg_end=200, L=1000)
                _t_score = time.perf_counter() - _ta
                _ta = time.perf_counter()
                fmin  = np.min(fraw, axis=0, keepdims=True)
                fmax  = np.max(fraw, axis=0, keepdims=True)
                pixel_score_dict['FFT'] = np.exp(
                    2 * (fraw - fmin) / (fmax - fmin + 1e-8) - 1)
                _t_norm = time.perf_counter() - _ta
                _bd = {'score': _t_score, 'norm': _t_norm}

            elif variant == 'MemAE':
                memae_ckpt = os.path.join('model_para', 'cyclic',
                                          f'round_{round_idx}', f'fold_{fold_idx}', 'MemAE.pth')
                if not os.path.exists(memae_ckpt):
                    print(f'  [missing] {memae_ckpt} — skip'); continue
                print(f'  R{round_idx}F{fold_idx} MemAE: scoring...')
                _ta = time.perf_counter()
                memae_model = MemAE1D(in_ch=1, depth=depth, z_dim=z_dim_memae,
                                      mem_dim=mem_dim, shrink_thres=shrink_thres).to(device)
                memae_model.load_state_dict(
                    torch.load(memae_ckpt, map_location=device), strict=True)
                memae_model.eval()
                _t_load = time.perf_counter() - _ta
                _ta = time.perf_counter()
                raw_m = np.zeros(X_test_t.shape[0], dtype='f4')
                with torch.no_grad():
                    for start in range(0, X_test_t.shape[0], batch_size):
                        Xb = X_test_t[start:start + batch_size]
                        x_hat, _ = memae_model(Xb)
                        raw_m[start:start + batch_size] = \
                            F.mse_loss(x_hat, Xb, reduction='none').mean(dim=[1, 2]).cpu().numpy()
                _t_score = time.perf_counter() - _ta
                _ta = time.perf_counter()
                r_min = raw_m.min(); r_max = raw_m.max()
                pixel_score_dict['MemAE'] = np.exp(
                    2 * (raw_m - r_min) / (r_max - r_min + 1e-8) - 1)
                _t_norm = time.perf_counter() - _ta
                _bd = {'load': _t_load, 'score': _t_score, 'norm': _t_norm}

            elif variant == 'DeepSVDD':
                svdd_ckpt = os.path.join('model_para', 'cyclic',
                                         f'round_{round_idx}', f'fold_{fold_idx}', 'DeepSVDD.pth')
                if not os.path.exists(svdd_ckpt):
                    print(f'  [missing] {svdd_ckpt} — skip'); continue
                print(f'  R{round_idx}F{fold_idx} DeepSVDD: scoring...')
                _ta = time.perf_counter()
                saved = torch.load(svdd_ckpt, map_location=device)
                svdd_model = DeepSVDD1D(in_ch=1, depth=depth, z_dim=z_dim_svdd).to(device)
                svdd_model.load_state_dict(saved['state_dict'], strict=True)
                c_svdd = saved['c'].to(device)
                svdd_model.eval()
                _t_load = time.perf_counter() - _ta
                _ta = time.perf_counter()
                raw_s = np.zeros(X_test_t.shape[0], dtype='f4')
                with torch.no_grad():
                    for start in range(0, X_test_t.shape[0], batch_size):
                        Xb = X_test_t[start:start + batch_size]
                        raw_s[start:start + batch_size] = \
                            ((svdd_model(Xb) - c_svdd) ** 2).sum(dim=1).cpu().numpy()
                _t_score = time.perf_counter() - _ta
                _ta = time.perf_counter()
                r_min = raw_s.min(); r_max = raw_s.max()
                pixel_score_dict['DeepSVDD'] = np.exp(
                    2 * (raw_s - r_min) / (r_max - r_min + 1e-8) - 1)
                _t_norm = time.perf_counter() - _ta
                _bd = {'load': _t_load, 'score': _t_score, 'norm': _t_norm}

            elif variant == 'PINN':
                pinn_ckpt = os.path.join('model_para', 'cyclic',
                                          f'round_{round_idx}', f'fold_{fold_idx}', 'PINN.pth')
                if not os.path.exists(pinn_ckpt):
                    print(f'  [missing] {pinn_ckpt} — skip'); continue
                if any(v is None for v in (K2_pinn, r_pinn, kA_tA_pinn, rho_c_omega_pinn)):
                    print('  [PINN] physics constants not set — skip'); continue
                print(f'  R{round_idx}F{fold_idx} PINN: scoring...')
                _ta = time.perf_counter()
                pinn_model = PINN1D(in_ch=1, depth=depth, z_dim=z_dim_pinn,
                                    K1_scale=K1_scale_pinn).to(device)
                pinn_model.load_state_dict(
                    torch.load(pinn_ckpt, map_location=device), strict=True)
                pinn_model.eval()
                _t_load = time.perf_counter() - _ta
                _ta = time.perf_counter()
                raw_p = np.zeros(X_test_t.shape[0], dtype='f4')
                with torch.no_grad():
                    for start in range(0, X_test_t.shape[0], batch_size):
                        Xb  = X_test_t[start:start + batch_size]
                        K1  = pinn_model(Xb)
                        raw_p[start:start + batch_size] = \
                            (1.0 / (K1 + 1e-6)).cpu().numpy()
                _t_score = time.perf_counter() - _ta
                _ta = time.perf_counter()
                r_min = raw_p.min(); r_max = raw_p.max()
                pixel_score_dict['PINN'] = np.exp(
                    2 * (raw_p - r_min) / (r_max - r_min + 1e-8) - 1)
                _t_norm = time.perf_counter() - _ta
                _bd = {'load': _t_load, 'score': _t_score, 'norm': _t_norm}

            else:
                print(f'  [unknown variant] {variant} — skip')
                continue   # don't record time for unknown variants

            _elapsed = time.perf_counter() - _t0
            eval_times[variant].append(_elapsed)
            eval_breakdown[variant].append(_bd)
            bd_str = '  '.join(f'{k}={v:.3f}s' for k, v in _bd.items())
            print(f'    ↳ {variant} total={_elapsed:.3f}s  [{bd_str}]')

        # ── Per-variant thresholding and metrics ──────────────────────────────
        for variant, pixel_scores in pixel_score_dict.items():
            # Pixel threshold from calib PB pixels (95th percentile)
            calib_pixel_scores = np.concatenate([
                pixel_scores[test_edges[i]:test_edges[i + 1]]
                for i in calib_samp_idx
            ])
            pixel_thre = np.percentile(calib_pixel_scores, quantile)

            # Sample-level anomaly index (IoU: fraction of pixels above pixel_thre)
            sample_scores = np.zeros(n_test_samp)
            for i in range(n_test_samp):
                nbeam = test_dims[i]['nbeam']
                nscan = test_dims[i]['nscan']
                score_map = pixel_scores[test_edges[i]:test_edges[i + 1]].reshape(nbeam, nscan)
                sample_scores[i] = np.mean(score_map > pixel_thre)

            # Sample threshold from calib PB sample scores
            calib_s  = sample_scores[calib_samp_idx]
            mu       = np.mean(calib_s)
            n_calib  = len(calib_s)
            sigma    = np.std(calib_s, ddof=1) if n_calib > 1 else 0.0
            x_bar    = 0.01 * (100 - quantile)
            sample_thre = max(mu, x_bar) + 3.0 / np.sqrt(n_calib) * sigma

            # ── Metrics: (1) 0710 test samples (1 PB + 8 KB) ─────────────
            s_0710 = sample_scores[idx_0710]
            acc1, prec1, rec1, f1_1, far1, auroc1, auprc1 = compute_metrics(y_0710, s_0710, sample_thre)

            # ── Metrics: (2) 0302 only ────────────────────────────────────
            s_0302 = sample_scores[idx_0302]
            acc2, prec2, rec2, f1_2, far2, auroc2, auprc2 = compute_metrics(y_0302, s_0302, sample_thre)

            # ── Metrics: (3) all combined ─────────────────────────────────
            s_all = sample_scores[idx_all]
            acc3, prec3, rec3, f1_3, far3, auroc3, auprc3 = compute_metrics(y_all, s_all, sample_thre)

            fold_accs[variant] = (acc1, acc2)

            def _fmt(v): return f'{v:.3f}' if not (isinstance(v, float) and v != v) else 'nan'
            print(f'  R{round_idx}F{fold_idx} {variant:<8s} | '
                  f'0710 acc={_fmt(acc1)} prec={_fmt(prec1)} rec={_fmt(rec1)} f1={_fmt(f1_1)} far={_fmt(far1)} auroc={_fmt(auroc1)} auprc={_fmt(auprc1)} | '
                  f'0302 acc={_fmt(acc2)} prec={_fmt(prec2)} rec={_fmt(rec2)} f1={_fmt(f1_2)} far={_fmt(far2)} auroc={_fmt(auroc2)} auprc={_fmt(auprc2)} | '
                  f'all  acc={_fmt(acc3)} prec={_fmt(prec3)} rec={_fmt(rec3)} f1={_fmt(f1_3)} far={_fmt(far3)} auroc={_fmt(auroc3)} auprc={_fmt(auprc3)}')

            def _s(v): return f'{v:.4f}' if not (isinstance(v, float) and v != v) else 'nan'
            with open(results_path, 'a', newline='') as f:
                csv.writer(f).writerow([
                    round_idx, fold_idx, variant,
                    _s(acc1), _s(prec1), _s(rec1), _s(f1_1), _s(far1), _s(auroc1), _s(auprc1),
                    _s(acc2), _s(prec2), _s(rec2), _s(f1_2), _s(far2), _s(auroc2), _s(auprc2),
                    _s(acc3), _s(prec3), _s(rec3), _s(f1_3), _s(far3), _s(auroc3), _s(auprc3),
                    f'{pixel_thre:.4f}', f'{sample_thre:.4f}',
                ])

# ── Flag folds where EngWAD is not the best (main mode only) ─────────────────
        if eval_mode == 'main' and 'EngWAD' in fold_accs and len(fold_accs) > 1:
            ew_0710, ew_0302 = fold_accs['EngWAD']
            best_0710 = max(fold_accs[v][0] for v in fold_accs)
            best_0302 = max(fold_accs[v][1] for v in fold_accs)
            not_best_0710 = ew_0710 < best_0710
            not_best_0302 = ew_0302 < best_0302
            if not_best_0710 or not_best_0302:
                losers = []
                if not_best_0710:
                    best_v = max(fold_accs, key=lambda v: fold_accs[v][0])
                    losers.append(
                        f'0710: EngWAD={ew_0710:.4f} < {best_v}={fold_accs[best_v][0]:.4f}')
                if not_best_0302:
                    best_v = max(fold_accs, key=lambda v: fold_accs[v][1])
                    losers.append(
                        f'0302: EngWAD={ew_0302:.4f} < {best_v}={fold_accs[best_v][1]:.4f}')
                msg = f'R{round_idx}F{fold_idx} — ' + ' | '.join(losers)
                engwad_not_best_folds.append(msg)
                print(f'  [!] {msg}')

# ── Aggregate summary ─────────────────────────────────────────────────────────
print('\n' + '=' * 70)
print('Summary (mean ± std across all 30 folds per variant)')
print('=' * 70)

import csv as _csv

# Re-read the per-fold rows (skip any previously appended summary rows)
rows = []
with open(results_path, newline='') as f:
    reader = _csv.DictReader(f)
    for row in reader:
        if row['round'] not in ('mean', 'std'):
            rows.append(row)

metric_cols = [c for c in csv_header if c not in ('round', 'fold', 'variant')]

groups = {
    '0710': ['p0710_acc', 'p0710_prec', 'p0710_rec', 'p0710_f1', 'p0710_far', 'p0710_auroc', 'p0710_auprc'],
    '0302': ['p0302_acc', 'p0302_prec', 'p0302_rec', 'p0302_f1', 'p0302_far', 'p0302_auroc', 'p0302_auprc'],
    'All':  ['all_acc',   'all_prec',   'all_rec',   'all_f1',   'all_far',   'all_auroc',   'all_auprc'],
}

with open(results_path, 'a', newline='') as f:
    writer = _csv.writer(f)
    writer.writerow([])   # blank separator row

    _summary_variants = model_variants if eval_mode == 'main' else list(_ckpt_override.keys())
    for variant in _summary_variants:
        vrows = [r for r in rows if r['variant'] == variant]
        if not vrows:
            continue

        # Compute mean and std for every metric column
        means = {}
        stds  = {}
        for col in metric_cols:
            vals = np.array([float(r[col]) for r in vrows if r[col] not in ('', 'nan')])
            means[col] = f'{np.nanmean(vals):.4f}' if len(vals) else 'nan'
            stds[col]  = f'{np.nanstd(vals):.4f}'  if len(vals) else 'nan'

        writer.writerow(['mean', 'all_folds', variant] + [means[c] for c in metric_cols])
        writer.writerow(['std',  'all_folds', variant] + [stds[c]  for c in metric_cols])

        # Console print
        print(f'  {variant}')
        for grp_name, cols in groups.items():
            parts = []
            for col in cols:
                parts.append(f'{col.split("_",1)[1]}={means[col]}±{stds[col]}')
            print(f'    [{grp_name}] ' + '  '.join(parts))
        print()

print('=' * 70)
if engwad_not_best_folds:
    print(f'EngWAD not best in {len(engwad_not_best_folds)} fold(s):')
    for msg in engwad_not_best_folds:
        print(f'  [!] {msg}')
else:
    print('EngWAD achieved best acc in all folds (both 0710 and 0302).')
print('=' * 70)

# ── Evaluation time summary ───────────────────────────────────────────────────
print('\n' + '=' * 70)
print('Evaluation time per model (mean ± std over folds, seconds)')
print('=' * 70)
_time_variants = model_variants if eval_mode == 'main' else list(_ckpt_override.keys())
for variant in _time_variants:
    times = eval_times[variant]
    if not times:
        print(f'  {variant:<12s}: no data')
        continue
    mu  = np.mean(times)
    std = np.std(times)
    print(f'  {variant:<12s}  total: {mu:.3f} ± {std:.3f} s  (n={len(times)})')
    # breakdown
    bds = eval_breakdown[variant]
    if bds:
        all_keys = list(bds[0].keys())
        for k in all_keys:
            vals = np.array([d[k] for d in bds if k in d])
            print(f'    {k:<10s}: {vals.mean():.3f} ± {vals.std():.3f} s')
print('=' * 70)
