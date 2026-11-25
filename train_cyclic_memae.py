"""
MemAE cyclic training script.

Memory-Augmented Autoencoder (Gong et al., ICCV 2019) trained on pristine-only
samples from each cyclic fold.  No OOD augmentation or Wasserstein term.

Hyperparameters from the paper (MNIST-scale):
  mem_dim      = 100   (memory slots)
  z_dim        = 64    (latent dimension)
  shrink_thres = 0.005 (1/(2·N))
  alpha_ent    = 0.0002 (entropy-loss weight)
  Adam lr      = 1e-4

Reads from:  data/cyclic/round_R/fold_F/{train.csv, fold_meta.json}
Writes to:   model_para/cyclic/round_R/fold_F/MemAE.pth
"""
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import os
import matplotlib.pyplot as plt

from utlis import per_series_zscore
from models import MemAE1D, memae_entropy_loss

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using {device} device')

# ── Resume / control ──────────────────────────────────────────────────────────
resume_round      = 1
resume_fold       = 1
continue_training = False 
plot_loss         = False

# ── Hyperparameters ───────────────────────────────────────────────────────────
depth        = 274
z_dim        = 8
mem_dim      = 20
shrink_thres = 0.025    # 1 / (2 * mem_dim)
alpha_ent    = 0.0002   # entropy-loss weight (paper default)
batch_size   = 256
epochs       = 1000
epsilon      = 1e-4     # early-stop relative tolerance
base_lr      = 1e-4


# ── Main loop: round → fold ───────────────────────────────────────────────────
for round_idx in range(1, 4):
    for fold_idx in range(1, 11):
        if (round_idx, fold_idx) < (resume_round, resume_fold):
            print(f'[resume-skip] R{round_idx}F{fold_idx}')
            continue

        ckpt_dir  = os.path.join('model_para', 'cyclic',
                                  f'round_{round_idx}', f'fold_{fold_idx}')
        ckpt_path = os.path.join(ckpt_dir, 'MemAE.pth')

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

        model = MemAE1D(in_ch=1, depth=depth, z_dim=z_dim,
                        mem_dim=mem_dim, shrink_thres=shrink_thres).to(device)
        if continue_training and os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f'[loaded weights] R{round_idx}F{fold_idx}')

        opt = torch.optim.Adam(model.parameters(), lr=base_lr)

        recons_hist = []
        model.train()
        t_start = time.perf_counter()

        for ep in range(1, epochs + 1):
            run_recons = 0.0
            run_ent    = 0.0
            nsteps     = 0

            for (xb,) in dl:
                xb = xb.to(device, non_blocking=True)
                x_hat, att = model(xb)
                loss_recons = F.mse_loss(x_hat, xb)
                loss_ent    = memae_entropy_loss(att)
                loss        = loss_recons + alpha_ent * loss_ent

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                run_recons += loss_recons.item()
                run_ent    += loss_ent.item()
                nsteps     += 1

            avg_recons = run_recons / max(1, nsteps)
            avg_ent    = run_ent    / max(1, nsteps)
            recons_hist.append(avg_recons)

            if ep % 20 == 0 or ep == 1:
                elapsed = time.perf_counter() - t_start
                print(f'R{round_idx}F{fold_idx} MemAE '
                      f'ep{ep:04d} [{elapsed:.1f}s] '
                      f'recons={avg_recons:.6f} ent={avg_ent:.6f}')
                torch.save(model.state_dict(), ckpt_path)

            if ep >= 2:
                rel = abs(recons_hist[-1] - recons_hist[-2]) / (abs(recons_hist[-2]) + 1e-10)
                if rel <= epsilon:
                    print(f'  Early stop at epoch {ep}')
                    break

        torch.save(model.state_dict(), ckpt_path)
        elapsed = time.perf_counter() - t_start
        print(f'  Saved {ckpt_path}  ({elapsed:.1f}s, {ep} epochs)')

        if plot_loss:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.semilogy(range(1, len(recons_hist) + 1), recons_hist,
                        color='tab:blue', linewidth=1.5)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Reconstruction Loss (log scale)')
            ax.set_title(f'MemAE  Round {round_idx}  Fold {fold_idx}  ({ep} epochs)')
            plt.tight_layout()
            plt.show()
            plt.close(fig)

print('\nAll MemAE training complete.')
