"""
PINN cyclic training script.

Physics-Informed Neural Network for interfacial stiffness K1 inference.
Trained on pristine-only A-scan signals using the spring-layer reflection
equation as the sole supervision signal:

    loss = MSE( |R_physics(K1_pred)| , R_obs )

where R_obs = max|signal[seg_start:seg_end]| / max|full signal|  (per A-scan)

Anomaly score at test time: 1 / K1_pred   (low K1 → kissing bond → high score)

Reads from:  data/cyclic/round_R/fold_F/{train.csv, fold_meta.json}
Writes to:   model_para/cyclic/round_R/fold_F/PINN.pth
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
from models import PINN1D, compute_R_magnitude

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using {device} device')

# ── Resume / control ──────────────────────────────────────────────────────────
resume_round      = 1
resume_fold       = 1
continue_training = False
plot_loss         = False

# ── R_obs extraction window (same as FFT evaluation) ─────────────────────────
seg_start = 150
seg_end   = 200

# ── Fixed physics parameters — FILL IN BEFORE RUNNING ────────────────────────
import math as _math

# All K values are in MPa/nm  (1 MPa/nm = 1e15 N/m³)
# This keeps Ω = ρcω/K of order 1, avoiding numerical overflow.

# Individual material / geometry parameters (SI units for ρ, c, t_A, f)
rho   = 1530   # kg/m³  — density of adherend
c     = 2820   # m/s    — longitudinal wave speed in adherend
rho_A = 1214   # kg/m³  — density of adhesive
c_A   = 2820   # m/s    — longitudinal wave speed in adhesive
t_A   = 2e-4   # m      — adhesive layer thickness
f     = 7.5e6  # Hz     — centre frequency
K2    = 1.0    # MPa/nm — interfacial stiffness at the second (back) interface

# Derived quantities (computed automatically — do NOT edit)
omega       = 2 * _math.pi * f           if f is not None else None
r           = (rho * c) / (rho_A * c_A)  if all(v is not None for v in (rho, c, rho_A, c_A)) else None
kA_tA       = (omega / c_A) * t_A        if all(v is not None for v in (omega, c_A, t_A))    else None
# Convert ρcω from SI [N/m³ equivalent] to MPa/nm by dividing by 1e15
rho_c_omega = rho * c * omega / 1e15     if all(v is not None for v in (rho, c, omega))      else None

for name, val in [('K2', K2), ('r', r), ('kA_tA', kA_tA), ('rho_c_omega', rho_c_omega)]:
    if val is None:
        raise ValueError(f'Physics parameter "{name}" is not set. '
                         f'Fill in the fixed parameters at the top of this script.')

# ── Network / training hyperparameters ───────────────────────────────────────
depth        = 274
z_dim        = 32
K1_scale     = 1.0    # MPa/nm — typical pristine-bond stiffness (network softplus output ≈ 1)
batch_size   = 256
epochs       = 150
base_lr      = 1e-4
weight_decay = 1e-6
epsilon      = 1e-4    # early-stop relative tolerance


def extract_R_obs(raw_np):
    """Compute per-pixel R_obs from raw (un-normalised) A-scan array.

    Args:
        raw_np : (N, depth) float32 numpy array
    Returns:
        R_obs  : (N,) float32 numpy array, values in [0, 1]
    """
    interface_amp = np.abs(raw_np[:, seg_start:seg_end]).max(axis=1)
    full_amp      = np.abs(raw_np).max(axis=1)
    return interface_amp / (full_amp + 1e-12)


# ── Main loop: round → fold ───────────────────────────────────────────────────
for round_idx in range(1, 4):
    for fold_idx in range(1, 11):
        if (round_idx, fold_idx) < (resume_round, resume_fold):
            print(f'[resume-skip] R{round_idx}F{fold_idx}')
            continue

        ckpt_dir  = os.path.join('model_para', 'cyclic',
                                  f'round_{round_idx}', f'fold_{fold_idx}')
        ckpt_path = os.path.join(ckpt_dir, 'PINN.pth')

        fold_dir = os.path.join('data', 'cyclic',
                                 f'round_{round_idx}', f'fold_{fold_idx}')
        with open(os.path.join(fold_dir, 'fold_meta.json')) as fj:
            meta = json.load(fj)

        # Load raw signals (for R_obs) and normalised (for encoder)
        train_raw_np = np.genfromtxt(os.path.join(fold_dir, 'train.csv'),
                                      delimiter=',').astype('f4')
        R_obs_np = extract_R_obs(train_raw_np[:, :depth])   # (N,) float32
        R_obs    = torch.from_numpy(R_obs_np).float().to(device)

        X_train  = per_series_zscore(
            torch.from_numpy(train_raw_np[:, :depth]).view(-1, 1, depth)
        ).float().to(device)

        perm    = torch.randperm(X_train.size(0), device=device)
        X_train = X_train[perm]
        R_obs   = R_obs[perm]

        ds = TensorDataset(X_train, R_obs)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

        os.makedirs(ckpt_dir, exist_ok=True)

        model = PINN1D(in_ch=1, depth=depth, z_dim=z_dim, K1_scale=K1_scale).to(device)
        if continue_training and os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f'[loaded weights] R{round_idx}F{fold_idx}')

        opt = torch.optim.Adam(model.parameters(),
                               lr=base_lr, weight_decay=weight_decay)

        loss_hist = []
        model.train()
        t_start = time.perf_counter()

        for ep in range(1, epochs + 1):
            run_loss = 0.0
            nsteps   = 0

            for xb, rb in dl:
                xb = xb.to(device, non_blocking=True)
                rb = rb.to(device, non_blocking=True)

                K1_pred = model(xb)                           # (B,) positive
                R_pred  = compute_R_magnitude(K1_pred, K2, r, kA_tA, rho_c_omega)
                loss    = F.mse_loss(R_pred, rb)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                run_loss += loss.item()
                nsteps   += 1

            avg_loss = run_loss / max(1, nsteps)
            loss_hist.append(avg_loss)

            if ep % 20 == 0 or ep == 1:
                elapsed = time.perf_counter() - t_start
                print(f'R{round_idx}F{fold_idx} PINN '
                      f'ep{ep:04d} [{elapsed:.1f}s] '
                      f'loss={avg_loss:.6f}')
                torch.save(model.state_dict(), ckpt_path)

            if ep >= 2:
                rel = abs(loss_hist[-1] - loss_hist[-2]) / (abs(loss_hist[-2]) + 1e-10)
                if rel <= epsilon:
                    print(f'  Early stop at epoch {ep}')
                    break

        torch.save(model.state_dict(), ckpt_path)
        elapsed = time.perf_counter() - t_start
        print(f'  Saved {ckpt_path}  ({elapsed:.1f}s, {ep} epochs)')

        if plot_loss:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.semilogy(range(1, len(loss_hist) + 1), loss_hist,
                        color='tab:red', linewidth=1.5)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Physics Residual Loss (log scale)')
            ax.set_title(f'PINN  Round {round_idx}  Fold {fold_idx}  ({ep} epochs)')
            plt.tight_layout()
            plt.show()
            plt.close(fig)

print('\nAll PINN training complete.')
