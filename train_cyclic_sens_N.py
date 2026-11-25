"""
Sensitivity analysis: effect of sample-count parameters on EngWAD.

Each config varies one parameter while holding others at baseline:
  N_P   — number of pristine training samples   (baseline = 7)
  N_b   — batch size                            (baseline = 256)
  N_OOD — number of OOD/KB samples (Wasserstein) (baseline = 2)

Subsetting uses existing round-3 fold CSVs — no new datasets needed.
Pixel rows in train.csv and augment.csv are in sample order, so taking
the first sum(train_pixel_counts[:N_P]) rows gives exactly N_P samples.

Reads from:  data/cyclic/round_3/fold_F/{train.csv, augment.csv, fold_meta.json}
Writes to:   model_para/cyclic_sens_N/{config_name}/fold_{F}/EngWAD.pth
"""
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import os

from utlis import (per_series_zscore, consis_var_loss, sinkhorn_w2_torch, softmin,
                   memory_processing_fast_ContraAE, filter_by_iforest)
from models import TransAE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using {device} device')

# ── Sensitivity configurations ────────────────────────────────────────────────
# (config_name, N_P, N_b, N_OOD)
# Baseline: N_P=7, N_b=256, N_OOD=2
N_configs = [
    ('Np5',   5, 256, 2),   # N_P sensitivity: 5 pristine samples
    ('Np6',   6, 256, 2),   # N_P sensitivity: 6 pristine samples
    ('Nb128', 7, 128, 2),   # batch size sensitivity: 128
    ('Nb512', 7, 512, 2),   # batch size sensitivity: 512
    ('Nood1', 7, 256, 1),   # N_OOD sensitivity: 1 OOD sample
]
print(f'Configurations: {len(N_configs)} × 10 folds = {len(N_configs)*10} runs')
for name, N_P, N_b, N_OOD in N_configs:
    print(f'  {name:<8s}  N_P={N_P}  N_b={N_b}  N_OOD={N_OOD}')

round_idx = 3   # fixed: round 3 only

# ── Resume control ────────────────────────────────────────────────────────────
resume_config_idx = 0    # 0-based index into N_configs
resume_fold       = 1
continue_training = False
print_metrics     = False
print_interval    = 20

# ── EngWAD loss weights (baseline) ───────────────────────────────────────────
lam = dict(consis=0.5, recons=1.0, wasser=5.0)

# ── Hyperparameters ───────────────────────────────────────────────────────────
r              = 4
h_dim          = 128
p_dim          = 128
depth          = 274
epochs         = 500
epsilon        = 1e-4
sink_eps       = 0.02
sink_iters     = 50
softmin_T      = 50.0
base_lr        = 1e-3
base_wd        = 1e-4
lr_min         = 1e-6
wd_min         = 1e-5
warmup_epochs  = 10
T_sched        = max(1, epochs - warmup_epochs)
quantile       = 95
keep_ratio_eval = 0.999
batch_size_eval = 512


def build_label_tensor(pixel_counts, dev):
    parts = [torch.full((n,), i, dtype=torch.long) for i, n in enumerate(pixel_counts)]
    return torch.cat(parts).to(dev)


def cosine_schedule(base, lo, t, T):
    return lo + 0.5 * (base - lo) * (1.0 + np.cos(np.pi * t / max(1, T - 1)))


# ── Main loop: config → fold ──────────────────────────────────────────────────
for config_idx, (name, N_P, N_b, N_OOD) in enumerate(N_configs):

    for fold_idx in range(1, 11):
        if (config_idx, fold_idx) < (resume_config_idx, resume_fold):
            print(f'[resume-skip] {name} F{fold_idx}')
            continue

        ckpt_dir  = os.path.join('model_para', 'cyclic_sens_N',
                                  name, f'fold_{fold_idx}')
        ckpt_path = os.path.join(ckpt_dir, 'EngWAD.pth')

        fold_dir = os.path.join('data', 'cyclic',
                                 f'round_{round_idx}', f'fold_{fold_idx}')
        with open(os.path.join(fold_dir, 'fold_meta.json')) as fj:
            meta = json.load(fj)

        # ── Load and subset training data ─────────────────────────────────────
        train_raw = pd.read_csv(os.path.join(fold_dir, 'train.csv'),
                                header=None).to_numpy('f4')
        aug_raw   = pd.read_csv(os.path.join(fold_dir, 'augment.csv'),
                                header=None).to_numpy('f4')

        # Subset to first N_P pristine samples
        n_train  = int(sum(meta['train_pixel_counts'][:N_P]))
        train_raw = train_raw[:n_train]

        # Subset to first N_OOD augmentation samples
        n_aug    = int(sum(meta['augment_pixel_counts'][:N_OOD]))
        aug_raw  = aug_raw[:n_aug]

        X_train = per_series_zscore(
            torch.from_numpy(train_raw[:, :depth]).view(-1, 1, depth)
        ).float().to(device)
        X_aug   = per_series_zscore(
            torch.from_numpy(aug_raw[:, :depth]).view(-1, 1, depth)
        ).float().to(device)

        y_train = build_label_tensor(meta['train_pixel_counts'][:N_P],   device)
        y_aug   = build_label_tensor(meta['augment_pixel_counts'][:N_OOD], device)

        X_train_eval = X_train   # keep un-shuffled for memory bank
        perm    = torch.randperm(X_train.size(0), device=device)
        X_train = X_train[perm]
        y_train = y_train[perm]

        ds = TensorDataset(X_train, y_train)
        dl = DataLoader(ds, batch_size=N_b, shuffle=True, drop_last=True)

        # ── Load test data for in-epoch evaluation (only when print_metrics) ───
        if print_metrics:
            test_raw_np = np.genfromtxt(os.path.join(fold_dir, 'test.csv'),
                                         delimiter=',').astype('f4')
            X_test_eval = per_series_zscore(
                torch.from_numpy(test_raw_np[:, :depth]).view(-1, 1, depth)
            ).float().to(device)
            _tc   = meta['test_pixel_counts']
            _te   = np.cumsum([0] + _tc)
            _tdim = meta['test_dims']
            _nsamp = len(meta['test_sample_order'])
            _calib_set  = set(meta['calib_PB_k'])
            _testpb_set = set(meta['test_PB_k'])
            _ci, _kbi, _pbi, _i302 = [], [], [], []
            for _i, _s in enumerate(meta['test_sample_order']):
                _src, _k = _s['source'], _s['k']
                if _src == '0710' and _k in _calib_set:     _ci.append(_i)
                elif _src == '0710' and _k in _testpb_set:  _pbi.append(_i)
                elif _src == '0710':                         _kbi.append(_i)
                else:                                        _i302.append(_i)
            _idx_all = _pbi + _kbi + _i302
            _y_all   = np.array([0]*len(_pbi) + [1]*len(_kbi) + [1]*len(_i302))

        os.makedirs(ckpt_dir, exist_ok=True)

        model = TransAE(c_in=1, r=r, h_dim=h_dim, p_dim=p_dim).to(device)
        if continue_training and os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f'[loaded] {name} F{fold_idx}')

        decay, no_decay = [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(s in pname for s in ('bias', 'bn', 'norm', 'running_')):
                no_decay.append(p)
            else:
                decay.append(p)
        opt = torch.optim.AdamW(
            [{'params': decay,    'weight_decay': base_wd},
             {'params': no_decay, 'weight_decay': 0.0}],
            lr=base_lr
        )

        # Precompute per-fold constants
        uniq_ood  = torch.unique(y_aug)
        aug_masks = {int(j): (y_aug == j) for j in uniq_ood}

        def rel(hist):
            return abs(hist[-1] - hist[-2]) / (abs(hist[-2]) + 1e-10)

        recons_hist = []
        consis_hist = []
        wasser_hist = []
        model.train()
        t_start = time.perf_counter()

        for ep in range(1, epochs + 1):
            if ep <= warmup_epochs:
                fac    = min(1.0, ep / float(warmup_epochs))
                lr_now = base_lr * fac
                wd_now = base_wd * fac
            else:
                t = ep - warmup_epochs - 1
                lr_now = cosine_schedule(base_lr, lr_min, t, T_sched)
                wd_now = cosine_schedule(base_wd, wd_min, t, T_sched)

            for pg in opt.param_groups:
                pg['lr'] = lr_now
                if pg.get('weight_decay', 0.0) > 0.0:
                    pg['weight_decay'] = wd_now

            run = {'recons': 0.0, 'consis': 0.0, 'wasser': 0.0, 'loss': 0.0}
            nsteps = 0

            for xb, yb in dl:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                z, h, _, z_fw, out = model.encode_to_proj(xb, return_fw=True, decode=True)
                loss_recons = F.mse_loss(out, xb)
                loss_consis = consis_var_loss(z_fw.float(), reduction='mean')

                _, h_ood, _ = model.encode_to_proj(X_aug)
                uniq_pb    = torch.unique(yb)
                W_min_list = []
                for j in uniq_ood:
                    Uj     = h_ood[aug_masks[int(j)]]
                    pair_w = []
                    for k_pb in uniq_pb:
                        Vk = h[yb == k_pb]
                        if Vk.numel() == 0 or Uj.numel() == 0:
                            continue
                        pair_w.append(
                            sinkhorn_w2_torch(Vk, Uj, eps=sink_eps, n_iters=sink_iters)
                        )
                    if pair_w:
                        W_min_list.append(softmin(torch.stack(pair_w), alpha=softmin_T))
                wasser = (torch.mean(torch.stack(W_min_list))
                          if W_min_list else torch.tensor(0.0, device=device))

                loss = (lam['recons'] * loss_recons
                        + lam['consis'] * loss_consis
                        - lam['wasser'] * wasser)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                run['recons'] += loss_recons.item()
                run['consis'] += loss_consis.item()
                run['wasser'] += wasser.item()
                run['loss']   += loss.item()
                nsteps += 1

            avg = {k: v / max(1, nsteps) for k, v in run.items()}
            recons_hist.append(avg['recons'])
            consis_hist.append(avg['consis'])
            wasser_hist.append(avg['wasser'])

            if ep % print_interval == 0 or ep == 1:
                elapsed = time.perf_counter() - t_start

                _metrics_str = ''
                if print_metrics:
                    model.eval()
                    with torch.no_grad():
                        z_tr, h_tr, _ = model.encode_to_proj(X_train_eval)
                    _hk, _ = filter_by_iforest(
                        h_tr.view(h_tr.shape[0], -1).cpu().numpy(), keep_ratio=keep_ratio_eval)
                    _zk, _ = filter_by_iforest(
                        z_tr.view(z_tr.shape[0], -1).cpu().numpy(), keep_ratio=keep_ratio_eval)
                    _hbank = h_tr[_hk]; _zbank = z_tr[_zk]
                    _raw = np.zeros((X_test_eval.shape[0], 2), dtype='f4')
                    for _s in range(0, X_test_eval.shape[0], batch_size_eval):
                        _xb = X_test_eval[_s:_s + batch_size_eval]
                        _raw[_s:_s + batch_size_eval, 0] = memory_processing_fast_ContraAE(
                            model, _hbank, _xb, R=1, feat_selection='h')
                        _raw[_s:_s + batch_size_eval, 1] = memory_processing_fast_ContraAE(
                            model, _zbank, _xb, R=1, feat_selection='z')
                    _rmin = _raw.min(0, keepdims=True); _rmax = _raw.max(0, keepdims=True)
                    _pix  = np.exp(np.max(2*(_raw-_rmin)/(_rmax-_rmin+1e-8)-1, axis=1))
                    _pix_thre = np.percentile(
                        np.concatenate([_pix[_te[i]:_te[i+1]] for i in _ci]), quantile)
                    _ss = np.zeros(_nsamp)
                    for _i in range(_nsamp):
                        _nb = _tdim[_i]['nbeam']; _ns = _tdim[_i]['nscan']
                        _ss[_i] = np.mean(_pix[_te[_i]:_te[_i+1]].reshape(_nb, _ns) > _pix_thre)
                    _cs = _ss[_ci]
                    _sthre = max(np.mean(_cs), 0.01*(100-quantile)) + \
                             3/np.sqrt(len(_cs)) * (np.std(_cs, ddof=1) if len(_cs)>1 else 0.)
                    _pred = (_ss[_idx_all] >= _sthre).astype(int)
                    _acc  = accuracy_score(_y_all, _pred)
                    _prec = precision_score(_y_all, _pred, zero_division=0)
                    _rec  = recall_score(_y_all, _pred, zero_division=0)
                    _f1   = f1_score(_y_all, _pred, zero_division=0)
                    _neg  = (_y_all == 0)
                    _far  = ((_pred==1)&_neg).sum()/((_neg).sum()+1e-10) \
                            if _neg.sum() > 0 else float('nan')
                    _metrics_str = (f' | acc={_acc:.3f} prec={_prec:.3f} '
                                    f'rec={_rec:.3f} f1={_f1:.3f} far={_far:.3f}')
                    model.train()

                print(f'{name}  F{fold_idx} EngWAD '
                      f'ep{ep:04d} [{elapsed:.1f}s] '
                      f'loss={avg["loss"]:.4f} '
                      f'recons={avg["recons"]:.4f} '
                      f'consis={avg["consis"]:.4f} '
                      f'wasser={avg["wasser"]:.4f}'
                      + _metrics_str)
                torch.save(model.state_dict(), ckpt_path)

            if ep >= 2:
                if (rel(recons_hist) <= epsilon
                        and rel(consis_hist) <= epsilon
                        and rel(wasser_hist) <= epsilon):
                    print(f'  Early stop at epoch {ep}')
                    break

        torch.save(model.state_dict(), ckpt_path)
        elapsed = time.perf_counter() - t_start
        print(f'  Saved {ckpt_path}  ({elapsed:.1f}s, {ep} epochs)')

print('\nN sensitivity analysis training complete.')
