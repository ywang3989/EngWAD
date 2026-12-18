"""
Train EngWAD, WAD, EngAD, AD for every (round, fold) in the cyclic dataset.

Reads from:  data/cyclic/round_R/fold_F/{train.csv, augment.csv, fold_meta.json}
Writes to:   model_para/cyclic/round_R/fold_F/{EngWAD,WAD,EngAD,AD}.pth

Runs in model -> round -> fold order, starting from (resume_model, resume_round,
resume_fold). Set plot_loss = True to skip training and only plot the saved
loss histories in results/cyclic/loss_history/ (Figure A1 of the paper).

Command-line options (all optional; the defaults are the paper's settings):
  --variants, --rounds, --folds   train only these
  --epochs N                      maximum number of epochs (default 1000)
  --seed S                        seed the random generators for a repeatable run
  --plot-loss                     same as plot_loss = True
"""
import argparse
import json
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utlis import per_series_zscore, consis_var_loss, sinkhorn_w2_torch, softmin
from models import TransAE

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using {device} device')

loss_dir = os.path.join('results', 'cyclic', 'loss_history')
os.makedirs(loss_dir, exist_ok=True)

# ── Resume control ────────────────────────────────────────────────────────────
# Set the (model, round, fold) to resume from (inclusive).
# Everything before this 3-tuple (in model → round → fold order) is skipped.
# Default ('EngWAD', 1, 1) = start from the very beginning.
model_variants = ['EngWAD', 'WAD', 'EngAD', 'AD']
resume_model      = 'EngWAD'
resume_round      = 1
resume_fold       = 1
continue_training = False   # True: load existing weights and keep training
                             # False: always train from scratch

plot_loss = False   # True: skip training; only plot the saved loss histories (Figure A1)


# ── Training hyperparameters ──────────────────────────────────────────────────
depth          = 274
r              = 4
h_dim          = 128
p_dim          = 128
batch_size     = 256
epochs         = 1000
epsilon        = 1e-4      # early-stop relative tolerance
wasser_pattern = 'avg'
sink_eps       = 0.02
sink_iters     = 50
softmin_T      = 50.0
base_lr        = 1e-3
base_wd        = 1e-4
lr_min         = 1e-6
wd_min         = 1e-5
warmup_epochs  = 10


# ── Loss weight configuration per variant ─────────────────────────────────────
lambda_cfg = {
    'EngWAD': dict(consis=1.0, recons=2.0, wasser=10.0),
    'WAD':    dict(consis=0.0, recons=1.0, wasser=5.0),
    'EngAD':  dict(consis=1.0, recons=2.0, wasser=0.0),
    'AD':     dict(consis=0.0, recons=1.0, wasser=0.0),
}

parser = argparse.ArgumentParser(description='Train EngWAD and its ablations on the cyclic folds.')
parser.add_argument('--variants', nargs='+', default=model_variants, choices=model_variants)
parser.add_argument('--rounds', type=int, nargs='+', default=[1, 2, 3])
parser.add_argument('--folds', type=int, nargs='+', default=list(range(1, 11)))
parser.add_argument('--epochs', type=int, default=epochs, help=f'maximum epochs (default {epochs})')
parser.add_argument('--seed', type=int, default=None,
                    help='seed the random generators (default: unseeded, as for the paper runs)')
parser.add_argument('--plot-loss', action='store_true', help='same as plot_loss = True')
args = parser.parse_args()
epochs    = args.epochs
plot_loss = plot_loss or args.plot_loss


def build_label_tensor(pixel_counts, device):
    """Return a 1-D int64 label tensor: label i for all pixels of sample i."""
    parts = [torch.full((n,), i, dtype=torch.long) for i, n in enumerate(pixel_counts)]
    return torch.cat(parts).to(device)


def cosine_schedule(base, lo, t, T):
    return lo + 0.5 * (base - lo) * (1.0 + np.cos(np.pi * t / max(1, T - 1)))


comp_names  = ['recons', 'consis', 'wasser']
comp_colors = ['tab:blue', 'tab:orange', 'tab:green']

if plot_loss:
    # ── Plot-only mode: load saved .npy files, no training ───────────────────
    all_histories = []
    for r in range(1, 4):
        for f in range(1, 11):
            p = os.path.join(loss_dir, f'EngWAD_r{r}_f{f}.npy')
            if not os.path.exists(p):
                continue
            comp_arr = np.load(p)   # (3, n_epochs)
            all_histories.append(comp_arr)

            xs = range(1, comp_arr.shape[1] + 1)
            fig, ax = plt.subplots(figsize=(9, 4))
            for ci, (name, color) in enumerate(zip(comp_names, comp_colors)):
                ax.semilogy(xs, comp_arr[ci], color=color, linewidth=1.5, label=name)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss (log scale)')
            ax.set_title(f'EngWAD  Round {r}  Fold {f}  ({comp_arr.shape[1]} epochs)')
            ax.legend(fontsize=9)
            plt.tight_layout()
            plt.savefig(os.path.join(loss_dir, f'EngWAD_r{r}_f{f}_loss.png'),
                        dpi=120, bbox_inches='tight')
            plt.close(fig)
            print(f'  Plotted R{r}F{f}')

    if all_histories:
        max_len = max(h.shape[1] for h in all_histories)
        fig, ax = plt.subplots(figsize=(10, 5))
        latex_names = [r'$L_{\mathrm{recon}}$',
                       r'$L_{\mathrm{consis}}$',
                       r'$L_{\mathrm{wasser}}$']
        for ci, (latex, color) in enumerate(zip(latex_names, comp_colors)):
            padded = np.array([
                np.concatenate([h[ci], np.full(max_len - h.shape[1], h[ci, -1])])
                for h in all_histories
            ])
            median_c = np.median(padded, axis=0)
            p10_c    = np.percentile(padded, 10, axis=0)
            p90_c    = np.percentile(padded, 90, axis=0)
            xs = np.arange(1, max_len + 1)
            ax.semilogy(xs, median_c, color=color, linewidth=2, label=latex)
            ax.fill_between(xs,
                            np.maximum(p10_c, 1e-12),
                            p90_c,
                            alpha=0.15, color=color, linewidth=0,
                            label=f'{latex} $10^{{\\mathrm{{th}}}}$–$90^{{\\mathrm{{th}}}}$ pct')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (log scale)')
        ax.legend(fontsize=9, loc='lower left')
        plt.tight_layout()
        out = os.path.join(loss_dir, 'EngWAD_loss_summary.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved EngWAD loss summary ({len(all_histories)} runs) → {out}')
    else:
        print('No EngWAD loss history files found.')

else:
    # ── Training mode: model → round → fold ──────────────────────────────────
    resume_model_idx = model_variants.index(resume_model)

    for variant in args.variants:
        model_idx = model_variants.index(variant)
        for round_idx in args.rounds:
            for fold_idx in args.folds:
                if (model_idx, round_idx, fold_idx) < (resume_model_idx, resume_round, resume_fold):
                    print(f'[resume-skip] {variant} R{round_idx}F{fold_idx}')
                    continue

                ckpt_dir  = os.path.join('model_para', 'cyclic',
                                         f'round_{round_idx}', f'fold_{fold_idx}')
                ckpt_path = os.path.join(ckpt_dir, f'{variant}.pth')

                fold_dir = os.path.join('data', 'cyclic',
                                        f'round_{round_idx}', f'fold_{fold_idx}')
                with open(os.path.join(fold_dir, 'fold_meta.json')) as fj:
                    meta = json.load(fj)

                train_raw = np.genfromtxt(os.path.join(fold_dir, 'train.csv'),
                                          delimiter=',').astype('f4')
                aug_raw   = np.genfromtxt(os.path.join(fold_dir, 'augment.csv'),
                                          delimiter=',').astype('f4')

                X_train_feat = per_series_zscore(
                    torch.from_numpy(train_raw[:, :depth]).view(-1, 1, depth)
                ).float().to(device)
                X_aug_feat   = per_series_zscore(
                    torch.from_numpy(aug_raw[:, :depth]).view(-1, 1, depth)
                ).float().to(device)

                y_train = build_label_tensor(meta['train_pixel_counts'], device)
                y_aug   = build_label_tensor(meta['augment_pixel_counts'], device)

                if args.seed is not None:
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    torch.manual_seed(args.seed)
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False

                perm = torch.randperm(X_train_feat.size(0), device=device)
                X_train_feat = X_train_feat[perm]
                y_train      = y_train[perm]

                ds = TensorDataset(X_train_feat, y_train)
                dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

                os.makedirs(ckpt_dir, exist_ok=True)
                lam = lambda_cfg[variant]
                use_wasser = lam['wasser'] > 0.0

                model = TransAE(c_in=1, r=r, h_dim=h_dim, p_dim=p_dim).to(device)
                if continue_training and os.path.exists(ckpt_path):
                    model.load_state_dict(torch.load(ckpt_path, map_location=device))
                    print(f'[loaded weights] {variant} R{round_idx}F{fold_idx}')
                decay, no_decay = [], []
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    if any(s in name for s in ('bias', 'bn', 'norm', 'running_')):
                        no_decay.append(p)
                    else:
                        decay.append(p)
                opt = torch.optim.AdamW(
                    [{'params': decay,    'weight_decay': base_wd},
                     {'params': no_decay, 'weight_decay': 0.0}],
                    lr=base_lr
                )

                loss_hist   = []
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
                        T = max(1, epochs - warmup_epochs)
                        lr_now = cosine_schedule(base_lr, lr_min, t, T)
                        wd_now = cosine_schedule(base_wd, wd_min, t, T)

                    for pg in opt.param_groups:
                        pg['lr'] = lr_now
                        if pg.get('weight_decay', 0.0) > 0.0:
                            pg['weight_decay'] = wd_now

                    run = {'loss': 0.0, 'recons': 0.0, 'consis': 0.0, 'wasser': 0.0}
                    nsteps = 0

                    for xb, yb in dl:
                        xb = xb.to(device, non_blocking=True)
                        yb = yb.to(device, non_blocking=True)

                        z, h, _, z_fw, out = model.encode_to_proj(xb, return_fw=True, decode=True)
                        loss_recons = F.mse_loss(out, xb)
                        loss_consis = consis_var_loss(z_fw.float(), reduction='mean')

                        if use_wasser:
                            _, h_ood, _ = model.encode_to_proj(X_aug_feat)
                            uniq_pb  = torch.unique(yb)
                            uniq_ood = torch.unique(y_aug)
                            W_min_list = []
                            for j in uniq_ood:
                                Uj = h_ood[y_aug == j]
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
                            wasserstein_dist = (
                                torch.mean(torch.stack(W_min_list))
                                if W_min_list
                                else torch.tensor(0.0, device=device)
                            )
                        else:
                            wasserstein_dist = torch.tensor(0.0, device=device)

                        loss = (lam['recons'] * loss_recons
                                + lam['consis'] * loss_consis
                                - lam['wasser'] * wasserstein_dist)

                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()

                        run['loss']   += float(loss)
                        run['recons'] += float(loss_recons)
                        run['consis'] += float(loss_consis)
                        run['wasser'] += float(wasserstein_dist)
                        nsteps += 1

                    avg = {k: v / max(1, nsteps) for k, v in run.items()}
                    loss_hist.append(avg['loss'])
                    recons_hist.append(avg['recons'])
                    consis_hist.append(avg['consis'])
                    wasser_hist.append(avg['wasser'])

                    if ep % 20 == 0 or ep == 1:
                        print(f'R{round_idx}F{fold_idx} {variant} '
                              f'ep{ep:04d} lr={lr_now:.2e} '
                              f'loss={avg["loss"]:.4f} '
                              f'recons={avg["recons"]:.4f} '
                              f'consis={avg["consis"]:.4f} '
                              f'wasser={avg["wasser"]:.4f}')
                        torch.save(model.state_dict(), ckpt_path)

                    if ep >= 2:
                        def rel(hist):
                            return abs(hist[-1] - hist[-2]) / (abs(hist[-2]) + 1e-10)
                        if (rel(recons_hist) <= epsilon
                                and rel(consis_hist) <= epsilon
                                and rel(wasser_hist) <= epsilon):
                            print(f'  Early stop at epoch {ep}')
                            break

                elapsed = time.perf_counter() - t_start
                torch.save(model.state_dict(), ckpt_path)
                print(f'  Saved {ckpt_path}  ({elapsed:.1f}s, {ep} epochs)')

                if variant == 'EngWAD':
                    comp_arr = np.array([recons_hist, consis_hist, wasser_hist])
                    np.save(os.path.join(loss_dir, f'EngWAD_r{round_idx}_f{fold_idx}.npy'),
                            comp_arr)

    print('\nAll training complete.')
