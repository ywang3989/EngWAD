"""
Batch pixel-level anomaly score visualization for cyclic experiment.

Loops over all 30 folds (3 rounds × 10 folds) and saves one PNG per fold:
  results/cyclic/vis/scores_R{r}F{f}.png

Grid layout per figure (8 rows × 25 cols):
  Rows  : EngWAD | WAD | EngAD | AD | DeepSVDD | MemAE | PINN | FFT
  Cols  : 2 PB-calib | 2 KB-OOD | 1 PB-test | 8 KB-0710 | 12 KB-0302

Command-line options (all optional): --mode selected|all, --folds R:F [R:F ...],
--models, --dpi and --title-prefix.
"""
import argparse
import json
import os
import math as _math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utlis import (per_series_zscore, numpy_per_series_zscore,
                   memory_processing_fast_ContraAE, filter_by_iforest,
                   get_fft_max_amplitude)
from models import TransAE, MemAE1D, DeepSVDD1D, PINN1D

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using {device} device')

# ── User config ───────────────────────────────────────────────────────────────
model_list = ['EngWAD', 'WAD', 'EngAD', 'AD', 'DeepSVDD', 'MemAE', 'PINN', 'FFT']

# ── Visualization mode ────────────────────────────────────────────────────────
vis_mode = 'selected'   # 'all': 25-col full grid  |  'selected': 7-col focused view
# For 'selected' mode — fixed sample k-values to show:
sel_0710_ks = [5, 0]   # col 3 (KB-OOD), col 5 (KB-0710)
sel_0302_ks = [1, 11]  # col 6, col 7

parser = argparse.ArgumentParser(description='Draw pixel-level anomaly-score maps for cyclic folds.')
parser.add_argument('--mode', choices=['selected', 'all'], default=vis_mode)
parser.add_argument('--folds', nargs='+', default=None, metavar='R:F',
                    help="folds as round:fold, e.g. 1:1 (default: 3:2 in 'selected' mode, all 30 in 'all')")
parser.add_argument('--models', nargs='+', default=model_list)
parser.add_argument('--dpi', type=int, default=600)
parser.add_argument('--title-prefix', default='', help='text placed before the figure title')
args = parser.parse_args()
vis_mode   = args.mode
model_list = args.models

r     = 4;  h_dim = 128;  p_dim = 128;  depth = 274
keep_ratio = 0.999;  batch_size = 512;  quantile = 95

z_dim_memae  = 8;  mem_dim = 20;  shrink_thres = 0.025
z_dim_svdd   = 8

z_dim_pinn    = 32;  K1_scale_pinn = 1.0
_rho=1530; _c=2820; _rho_A=1214; _c_A=2820; _t_A=2e-4; _f=7.5e6
_omega = 2*_math.pi*_f
K2_pinn = 1.0; r_pinn = (_rho*_c)/(_rho_A*_c_A)
kA_tA_pinn = (_omega/_c_A)*_t_A; rho_c_omega_pinn = _rho*_c*_omega/1e15

out_dir = os.path.join('results', 'cyclic', 'vis')
os.makedirs(out_dir, exist_ok=True)

# ── 0710_A cropping table (for OOD sample dims) ───────────────────────────────
nbeam_L_0710 = [48,49,49,49,46,42,48,45,46,50,49,49,52,51,53,49,43,53,46,43]
heights_0710 = [22,27,26,28,31,25,26,25,27,25,26,27,31,25,25,24,26,26,27,26]
nbeam_U_0710 = [nbeam_L_0710[i]+heights_0710[i]+1 for i in range(20)]
nscan_L_0710 = [46,41,29,36,41,35,46,36,46,41,64,45,50,41,40,41,41,45,43,36]
widths_0710  = [23,21,31,26,29,23,26,27,29,25,29,31,27,21,28,22,27,27,27,29]
nscan_U_0710 = [nscan_L_0710[i]+widths_0710[i]+1 for i in range(20)]

_aug_dims = {}   # k -> (nbeam, nscan) from fold_meta['augment_dims'], when the fold has it

def ood_dims(k):
    if k in _aug_dims:
        return _aug_dims[k]
    return nbeam_U_0710[k]-nbeam_L_0710[k], nscan_U_0710[k]-nscan_L_0710[k]

# ── Normalize helpers ─────────────────────────────────────────────────────────
def norm_exp_2col(raw_t, raw_a):
    rmin = raw_t.min(0, keepdims=True); rmax = raw_t.max(0, keepdims=True)
    ts = np.exp(np.max(2*(raw_t-rmin)/(rmax-rmin+1e-8)-1, axis=1))
    as_ = np.exp(np.max(2*(raw_a-rmin)/(rmax-rmin+1e-8)-1, axis=1))
    return ts, as_

def norm_exp_1col(raw_t, raw_a):
    rmin, rmax = raw_t.min(), raw_t.max()
    ts  = np.exp(2*(raw_t-rmin)/(rmax-rmin+1e-8)-1)
    as_ = np.exp(2*(raw_a-rmin)/(rmax-rmin+1e-8)-1)
    return ts, as_

def get_map(pix, edges, dims, i):
    nb, ns = dims[i]['nbeam'], dims[i]['nscan']
    return pix[edges[i]:edges[i+1]].reshape(nb, ns)

def get_aug_map(pix, aug_edges, ood_kb_k, ki):
    nb, ns = ood_dims(ood_kb_k[ki])
    return pix[aug_edges[ki]:aug_edges[ki+1]].reshape(nb, ns)

def get_0710_map(k, ts, as_, meta, test_edges, test_dims, aug_edges):
    """Return score map for 0710_A sample k (OOD or test, wherever it lives)."""
    ood_list = meta['OOD_KB_k']
    if k in ood_list:
        ki = ood_list.index(k)
        nb, ns = ood_dims(k)
        return as_[aug_edges[ki]:aug_edges[ki+1]].reshape(nb, ns)
    for i, s in enumerate(meta['test_sample_order']):
        if s['source'] == '0710' and s['k'] == k:
            nb, ns = test_dims[i]['nbeam'], test_dims[i]['nscan']
            return ts[test_edges[i]:test_edges[i+1]].reshape(nb, ns)
    return None   # in train — not scored

def get_0302_map(k, ts, meta, test_edges, test_dims):
    """Return score map for 0302 sample k (always in test.csv)."""
    for i, s in enumerate(meta['test_sample_order']):
        if s['source'] == '0302' and s['k'] == k:
            nb, ns = test_dims[i]['nbeam'], test_dims[i]['nscan']
            return ts[test_edges[i]:test_edges[i+1]].reshape(nb, ns)
    return None

# ── Per-fold scoring ──────────────────────────────────────────────────────────
def score_model(model_name, round_idx, fold_idx,
                X_test_t, X_aug_t, X_train_t,
                test_signals, aug_signals, calib_idx, test_edges, quantile):
    if model_name in ('EngWAD', 'WAD', 'EngAD', 'AD'):
        ckpt = os.path.join('model_para', 'cyclic',
                            f'round_{round_idx}', f'fold_{fold_idx}',
                            f'{model_name}.pth')
        if not os.path.exists(ckpt): return None
        m = TransAE(c_in=1, r=r, h_dim=h_dim, p_dim=p_dim).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
        m.eval()
        with torch.no_grad():
            z_tr, h_tr, _ = m.encode_to_proj(X_train_t)
        kh, _ = filter_by_iforest(h_tr.view(h_tr.shape[0],-1).cpu().numpy(), keep_ratio=keep_ratio)
        kz, _ = filter_by_iforest(z_tr.view(z_tr.shape[0],-1).cpu().numpy(), keep_ratio=keep_ratio)
        hb, zb = h_tr[kh], z_tr[kz]

        def _s(X):
            raw = np.zeros((X.shape[0], 2), dtype='f4')
            for s in range(0, X.shape[0], batch_size):
                Xb = X[s:s+batch_size]
                raw[s:s+batch_size, 0] = memory_processing_fast_ContraAE(
                    m, hb, Xb, R=1, feat_selection='h')
                raw[s:s+batch_size, 1] = memory_processing_fast_ContraAE(
                    m, zb, Xb, R=1, feat_selection='z')
            return raw
        ts, as_ = norm_exp_2col(_s(X_test_t), _s(X_aug_t))

    elif model_name == 'FFT':
        fraw_t = get_fft_max_amplitude(
            numpy_per_series_zscore(test_signals), seg_start=150, seg_end=200, L=1000)
        fraw_a = get_fft_max_amplitude(
            numpy_per_series_zscore(aug_signals), seg_start=150, seg_end=200, L=1000)
        ts, as_ = norm_exp_1col(fraw_t, fraw_a)

    elif model_name == 'MemAE':
        ckpt = os.path.join('model_para', 'cyclic',
                            f'round_{round_idx}', f'fold_{fold_idx}', 'MemAE.pth')
        if not os.path.exists(ckpt): return None
        m = MemAE1D(in_ch=1, depth=depth, z_dim=z_dim_memae,
                    mem_dim=mem_dim, shrink_thres=shrink_thres).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
        m.eval()
        def _s(X):
            raw = np.zeros(X.shape[0], dtype='f4')
            with torch.no_grad():
                for s in range(0, X.shape[0], batch_size):
                    Xb = X[s:s+batch_size]; xh, _ = m(Xb)
                    raw[s:s+batch_size] = F.mse_loss(
                        xh, Xb, reduction='none').mean(dim=[1,2]).cpu().numpy()
            return raw
        ts, as_ = norm_exp_1col(_s(X_test_t), _s(X_aug_t))

    elif model_name == 'DeepSVDD':
        ckpt = os.path.join('model_para', 'cyclic',
                            f'round_{round_idx}', f'fold_{fold_idx}', 'DeepSVDD.pth')
        if not os.path.exists(ckpt): return None
        saved = torch.load(ckpt, map_location=device)
        m = DeepSVDD1D(in_ch=1, depth=depth, z_dim=z_dim_svdd).to(device)
        m.load_state_dict(saved['state_dict'], strict=True)
        c_svdd = saved['c'].to(device)
        m.eval()
        def _s(X):
            raw = np.zeros(X.shape[0], dtype='f4')
            with torch.no_grad():
                for s in range(0, X.shape[0], batch_size):
                    raw[s:s+batch_size] = \
                        ((m(X[s:s+batch_size])-c_svdd)**2).sum(dim=1).cpu().numpy()
            return raw
        ts, as_ = norm_exp_1col(_s(X_test_t), _s(X_aug_t))

    elif model_name == 'PINN':
        ckpt = os.path.join('model_para', 'cyclic',
                            f'round_{round_idx}', f'fold_{fold_idx}', 'PINN.pth')
        if not os.path.exists(ckpt): return None
        m = PINN1D(in_ch=1, depth=depth, z_dim=z_dim_pinn,
                   K1_scale=K1_scale_pinn).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
        m.eval()
        def _s(X):
            raw = np.zeros(X.shape[0], dtype='f4')
            with torch.no_grad():
                for s in range(0, X.shape[0], batch_size):
                    raw[s:s+batch_size] = (1.0/(m(X[s:s+batch_size])+1e-6)).cpu().numpy()
            return raw
        ts, as_ = norm_exp_1col(_s(X_test_t), _s(X_aug_t))

    else:
        return None

    calib_pix = np.concatenate([ts[test_edges[i]:test_edges[i+1]] for i in calib_idx])
    pthre = np.percentile(calib_pix, quantile)
    return ts, as_, pthre


# ── Batch loop ────────────────────────────────────────────────────────────────
if args.folds:
    _folds = [tuple(int(x) for x in s.split(':')) for s in args.folds]
else:
    _folds = [(3, 2)] if vis_mode == 'selected' else \
             [(r, f) for r in range(1, 4) for f in range(1, 11)]
for round_idx, fold_idx in _folds:
        out_path = os.path.join(out_dir, f'scores_R{round_idx}F{fold_idx}.png')
        print(f'\n=== R{round_idx}F{fold_idx} ===')

        fold_dir = os.path.join('data', 'cyclic',
                                 f'round_{round_idx}', f'fold_{fold_idx}')
        with open(os.path.join(fold_dir, 'fold_meta.json')) as fj:
            meta = json.load(fj)
        _aug_dims.clear()
        if 'augment_dims' in meta:
            _aug_dims.update({k: (d['nbeam'], d['nscan'])
                              for k, d in zip(meta['OOD_KB_k'], meta['augment_dims'])})

        test_raw  = np.genfromtxt(os.path.join(fold_dir, 'test.csv'),
                                   delimiter=',').astype('f4')
        aug_raw   = np.genfromtxt(os.path.join(fold_dir, 'augment.csv'),
                                   delimiter=',').astype('f4')
        train_raw = np.genfromtxt(os.path.join(fold_dir, 'train.csv'),
                                   delimiter=',').astype('f4')

        test_signals = test_raw[:, :depth]
        aug_signals  = aug_raw[:, :depth]

        X_test_t  = per_series_zscore(
            torch.from_numpy(test_signals).view(-1,1,depth)).float().to(device)
        X_aug_t   = per_series_zscore(
            torch.from_numpy(aug_signals).view(-1,1,depth)).float().to(device)
        X_train_t = per_series_zscore(
            torch.from_numpy(train_raw[:,:depth]).view(-1,1,depth)).float().to(device)

        test_counts = meta['test_pixel_counts']
        test_edges  = np.cumsum([0] + test_counts)
        test_dims   = meta['test_dims']
        aug_counts  = meta['augment_pixel_counts']
        aug_edges   = np.cumsum([0] + aug_counts)

        calib_set  = set(meta['calib_PB_k'])
        testpb_set = set(meta['test_PB_k'])
        calib_idx, kb0710_idx, pb_idx, idx0302 = [], [], [], []
        for i, s in enumerate(meta['test_sample_order']):
            src, k = s['source'], s['k']
            if src=='0710' and k in calib_set:     calib_idx.append(i)
            elif src=='0710' and k in testpb_set:  pb_idx.append(i)
            elif src=='0710':                       kb0710_idx.append(i)
            else:                                   idx0302.append(i)

        # Score all models
        results = {}
        for mn in model_list:
            out = score_model(mn, round_idx, fold_idx,
                              X_test_t, X_aug_t, X_train_t,
                              test_signals, aug_signals,
                              calib_idx, test_edges, quantile)
            if out is not None:
                results[mn] = out
            else:
                print(f'  [{mn}] missing — skip')

        if not results:
            print('  No models scored — skip figure')
            continue

        active_models = [mn for mn in model_list if mn in results]
        n_rows = len(active_models)

        if vis_mode == 'selected':
            # 7-column focused view
            n_cols     = 7
            group_after = []
            cell_w, cell_h = 1.2, 1.2
            col_specs = []
            # Cols 1-2: calib PB
            for idx in calib_idx:
                k = meta['test_sample_order'][idx]['k']
                col_specs.append((f'#{k}\n(PB-cal)',
                                   lambda ts,_as,i=idx: get_map(ts,test_edges,test_dims,i)))
            # Col 3: KB #sel_0710_ks[0]
            col_specs.append((f'#{sel_0710_ks[0]}\n(KB)',
                               lambda ts,_as,k=sel_0710_ks[0]:
                                   get_0710_map(k,ts,_as,meta,test_edges,test_dims,aug_edges)))
            # Col 4: PB test
            for idx in pb_idx:
                k = meta['test_sample_order'][idx]['k']
                col_specs.append((f'#{k}\n(PB)',
                                   lambda ts,_as,i=idx: get_map(ts,test_edges,test_dims,i)))
            # Col 5: 0710 KB #sel_0710_ks[1]
            col_specs.append((f'#{sel_0710_ks[1]}\n(KB)',
                               lambda ts,_as,k=sel_0710_ks[1]:
                                   get_0710_map(k,ts,_as,meta,test_edges,test_dims,aug_edges)))
            # Col 6: 0302 #sel_0302_ks[0]
            col_specs.append((f'0302#{sel_0302_ks[0]}\n(KB)',
                               lambda ts,_as,k=sel_0302_ks[0]:
                                   get_0302_map(k,ts,meta,test_edges,test_dims)))
            # Col 7: 0302 #sel_0302_ks[1]
            col_specs.append((f'0302#{sel_0302_ks[1]}\n(KB)',
                               lambda ts,_as,k=sel_0302_ks[1]:
                                   get_0302_map(k,ts,meta,test_edges,test_dims)))
        else:
            # 25-column full view
            n_cols     = 25
            group_after = [1, 3, 4, 12]
            cell_w, cell_h = 0.75, 1.0
            col_specs = []
            for idx in calib_idx:
                k = meta['test_sample_order'][idx]['k']
                col_specs.append((f'#{k}\n(PB-cal)',
                                   lambda ts,_as,i=idx: get_map(ts,test_edges,test_dims,i)))
            for ki, k in enumerate(meta['OOD_KB_k']):
                col_specs.append((f'#{k}\n(KB-OOD)',
                                   lambda ts,_as,ki=ki: get_aug_map(_as,aug_edges,meta['OOD_KB_k'],ki)))
            for idx in pb_idx:
                k = meta['test_sample_order'][idx]['k']
                col_specs.append((f'#{k}\n(PB)',
                                   lambda ts,_as,i=idx: get_map(ts,test_edges,test_dims,i)))
            for idx in kb0710_idx:
                k = meta['test_sample_order'][idx]['k']
                col_specs.append((f'#{k}\n(KB)',
                                   lambda ts,_as,i=idx: get_map(ts,test_edges,test_dims,i)))
            for idx in idx0302:
                k = meta['test_sample_order'][idx]['k']
                col_specs.append((f'0302#{k}\n(KB)',
                                   lambda ts,_as,i=idx: get_map(ts,test_edges,test_dims,i)))

        all_scores = np.concatenate([
            np.concatenate([ts, as_]) for ts, as_, _ in results.values()])
        vmin, vmax = float(all_scores.min()), float(all_scores.max())

        fig_w = cell_w * n_cols + 2.0
        fig_h = cell_h * n_rows + 0.8
        fig, axes = plt.subplots(nrows=n_rows, ncols=n_cols,
                                 figsize=(fig_w, fig_h),
                                 gridspec_kw={'wspace': 0.05, 'hspace': 0.15})
        if n_rows == 1:
            axes = axes[np.newaxis, :]

        for row_i, model_name in enumerate(active_models):
            ts, as_, pthre = results[model_name]
            for col_j, (header, map_fn) in enumerate(col_specs):
                ax = axes[row_i, col_j]
                smap = map_fn(ts, as_)
                if smap is None:
                    ax.axis('off')
                    continue
                ax.imshow(smap, aspect='auto', cmap='jet',
                          vmin=vmin, vmax=vmax, interpolation='nearest')
                ax.set_box_aspect(1)   # force square axes box
                try:
                    ax.contour(np.arange(smap.shape[1]), np.arange(smap.shape[0]),
                               smap, levels=[pthre], colors='black', linewidths=0.5)
                except Exception:
                    pass
                ax.set_xticks([]); ax.set_yticks([])
                if row_i == 0:
                    ax.set_title(header, fontsize=5.5, pad=2, linespacing=1.2)
                if col_j in group_after:
                    ax.spines['right'].set_visible(True)
                    ax.spines['right'].set_color('gray')
                    ax.spines['right'].set_linewidth(1.5)
            axes[row_i, 0].set_ylabel(model_name, fontsize=8, rotation=90,
                                       labelpad=4, va='center')

        cbar_ax = fig.add_axes([0.92, 0.08, 0.012, 0.84])
        sm_cb = plt.cm.ScalarMappable(cmap='jet',
                                       norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm_cb.set_array([])
        fig.colorbar(sm_cb, cax=cbar_ax)
        cbar_ax.tick_params(labelsize=7)
        fig.suptitle(f'{args.title_prefix}Pixel-level anomaly scores — Round {round_idx}, Fold {fold_idx}',
                     fontsize=10, y=0.995)
        fig.subplots_adjust(left=0.07, right=0.91, top=0.96, bottom=0.02)

        fig.savefig(out_path, dpi=args.dpi, bbox_inches='tight')
        plt.close(fig)
        print(f'  Saved → {out_path}')

print('\nAll figures saved.')
