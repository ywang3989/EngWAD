"""
Deep One-Class SVDD cyclic training script.

One-Class Deep SVDD (Ruff et al., ICML 2018) trained on pristine-only samples.
Loss: mean(||f(x) - c||²)   (no soft-boundary radius R)

Hyperparameters from the paper (MNIST-scale):
  z_dim        = 32
  lr           = 1e-4,  weight_decay = 1e-6
  epochs       = 150,   LR ×0.1 at epoch 50
  bias=False   in all layers  (prevents hypersphere collapse)
  center_eps   = 1e-3  (avoid trivial c near 0)

Reads from:  data/cyclic/round_R/fold_F/{train.csv, fold_meta.json}
Writes to:   model_para/cyclic/round_R/fold_F/DeepSVDD.pth
             (dict with keys 'state_dict' and 'c')
"""
import json
import time
import numpy as np
import torch
import os
import matplotlib.pyplot as plt

from utlis import per_series_zscore
from models import DeepSVDD1D
from torch.utils.data import DataLoader, TensorDataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using {device} device')

# ── Resume / control ──────────────────────────────────────────────────────────
resume_round      = 1
resume_fold       = 1
continue_training = False   # True: load existing weights + c and keep training
plot_loss         = False   # True: show loss curve after each fold

# ── Hyperparameters ───────────────────────────────────────────────────────────
depth        = 274
z_dim        = 8
batch_size   = 256
epochs       = 150
base_lr      = 1e-4
weight_decay = 1e-6
lr_milestone = 50      # lr multiplied by 0.1 at this epoch
lr_gamma     = 0.1
center_eps   = 1e-3    # minimum |c_i| to avoid trivial solution at origin
epsilon      = 1e-4    # early-stop relative tolerance


def init_center(model, dl, device):
    """One forward pass to initialise the hypersphere centre c."""
    model.eval()
    zs = []
    with torch.no_grad():
        for (xb,) in dl:
            zs.append(model(xb.to(device)))
    c = torch.cat(zs).mean(dim=0)
    # Avoid c_i too close to 0 (would allow trivial mapping to 0)
    c[(c.abs() < center_eps) & (c >= 0)] =  center_eps
    c[(c.abs() < center_eps) & (c <  0)] = -center_eps
    model.train()
    return c


# ── Main loop: round → fold ───────────────────────────────────────────────────
for round_idx in range(1, 4):
    for fold_idx in range(1, 11):
        if (round_idx, fold_idx) < (resume_round, resume_fold):
            print(f'[resume-skip] R{round_idx}F{fold_idx}')
            continue

        ckpt_dir  = os.path.join('model_para', 'cyclic',
                                  f'round_{round_idx}', f'fold_{fold_idx}')
        ckpt_path = os.path.join(ckpt_dir, 'DeepSVDD.pth')

        fold_dir = os.path.join('data', 'cyclic',
                                 f'round_{round_idx}', f'fold_{fold_idx}')
        with open(os.path.join(fold_dir, 'fold_meta.json')) as fj:
            meta = json.load(fj)

        train_raw = np.genfromtxt(os.path.join(fold_dir, 'train.csv'),
                                   delimiter=',').astype('f4')
        X_train = per_series_zscore(
            torch.from_numpy(train_raw[:, :depth]).view(-1, 1, depth)
        ).float().to(device)

        perm    = torch.randperm(X_train.size(0), device=device)
        X_train = X_train[perm]

        ds = TensorDataset(X_train)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

        os.makedirs(ckpt_dir, exist_ok=True)

        model = DeepSVDD1D(in_ch=1, depth=depth, z_dim=z_dim).to(device)

        if continue_training and os.path.exists(ckpt_path):
            saved = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(saved['state_dict'])
            c = saved['c'].to(device)
            print(f'[loaded weights + c] R{round_idx}F{fold_idx}')
        else:
            c = init_center(model, dl, device)

        opt = torch.optim.Adam(model.parameters(),
                               lr=base_lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(
            opt, step_size=lr_milestone, gamma=lr_gamma)

        loss_hist = []
        model.train()
        t_start = time.perf_counter()

        for ep in range(1, epochs + 1):
            run_loss = 0.0
            nsteps   = 0

            for (xb,) in dl:
                xb   = xb.to(device, non_blocking=True)
                z    = model(xb)
                dist = ((z - c) ** 2).sum(dim=1)   # (B,)
                loss = dist.mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                run_loss += loss.item()
                nsteps   += 1

            scheduler.step()
            avg_loss = run_loss / max(1, nsteps)
            loss_hist.append(avg_loss)

            if ep % 20 == 0 or ep == 1:
                elapsed = time.perf_counter() - t_start
                print(f'R{round_idx}F{fold_idx} DeepSVDD '
                      f'ep{ep:04d} [{elapsed:.1f}s] '
                      f'loss={avg_loss:.6f}  '
                      f'lr={scheduler.get_last_lr()[0]:.2e}')
                torch.save({'state_dict': model.state_dict(),
                            'c': c.cpu()}, ckpt_path)

            if ep >= 2:
                rel = abs(loss_hist[-1] - loss_hist[-2]) / (abs(loss_hist[-2]) + 1e-10)
                if rel <= epsilon:
                    print(f'  Early stop at epoch {ep}')
                    break

        torch.save({'state_dict': model.state_dict(), 'c': c.cpu()}, ckpt_path)
        elapsed = time.perf_counter() - t_start
        print(f'  Saved {ckpt_path}  ({elapsed:.1f}s, {ep} epochs)')

        if plot_loss:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.semilogy(range(1, len(loss_hist) + 1), loss_hist,
                        color='tab:purple', linewidth=1.5)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('SVDD Loss (log scale)')
            ax.set_title(f'DeepSVDD  Round {round_idx}  Fold {fold_idx}  ({ep} epochs)')
            plt.tight_layout()
            plt.show()
            plt.close(fig)

print('\nAll DeepSVDD training complete.')
