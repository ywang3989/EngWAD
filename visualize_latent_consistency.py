from utlis import *
from models import *

device = ('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using {device} device')

# ── Settings ─────────────────────────────────────────────────────────────────
date           = '0710_A_4_10_7'
OOD_sample     = '_OOD_11_17'
wasser_pattern = 'avg'

depth = 274; r = 4; h_dim = 128; p_dim = 128

model_variants = ['EngWAD', 'WAD', 'EngAD', 'AD']

out_dir = os.path.join('results', 'latent_consistency')
os.makedirs(out_dir, exist_ok=True)

# ── Pristine training signals (for variance maps, Row 0) ─────────────────────
X_train_raw = np.genfromtxt(
    os.path.join('data', f'ascan_train_{date}.csv'), delimiter=','
).astype('f4')
X_train = per_series_zscore(
    torch.from_numpy(X_train_raw[:, 0:depth]).view(-1, 1, depth)
).float().to(device)
print(f'Training (pristine) signals: N={X_train_raw.shape[0]}')

# ── All 0710_A signals (for delta_bar, Row 1) ────────────────────────────────
# k = 0..9  → KB (kissing bond / weak),  k = 10..19 → PB (pristine)
#                0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19
nbeam_L_0710 = [48, 49, 49, 49, 46, 42, 48, 45, 46, 50, 49, 49, 52, 51, 53, 49, 43, 53, 46, 43]
heights_0710 = [22, 27, 26, 28, 31, 25, 26, 25, 27, 25, 26, 27, 31, 25, 25, 24, 26, 26, 27, 26]
nbeam_U_0710 = [nbeam_L_0710[i] + heights_0710[i] + 1 for i in range(20)]
nscan_L_0710 = [46, 41, 29, 36, 41, 35, 46, 36, 46, 41, 64, 45, 50, 41, 40, 41, 41, 45, 43, 36]
widths_0710  = [23, 21, 31, 26, 29, 23, 26, 27, 29, 25, 29, 31, 27, 21, 28, 22, 27, 27, 27, 29]
nscan_U_0710 = [nscan_L_0710[i] + widths_0710[i] + 1 for i in range(20)]
counts_0710  = [(nbeam_U_0710[k] - nbeam_L_0710[k]) * (nscan_U_0710[k] - nscan_L_0710[k])
                for k in range(20)]
edges_0710   = np.cumsum([0] + counts_0710)
kb_split     = int(edges_0710[10])   # first kb_split rows are KB, rest are PB

X_0710_raw = np.genfromtxt(
    os.path.join('data', 'ascan_all_0710_A.csv'), delimiter=','
).astype('f4')
X_0710 = per_series_zscore(
    torch.from_numpy(X_0710_raw[:, 0:depth]).view(-1, 1, depth)
).float().to(device)
print(f'0710_A total pixels: {X_0710_raw.shape[0]}  (KB={kb_split}, PB={X_0710_raw.shape[0]-kb_split})')

# ── Encode all models ─────────────────────────────────────────────────────────
z_train = {}   # (N_train, 16, 18) — pristine training, for variance maps
z_0710  = {}   # (N_0710, 16, 18) — all 0710_A, for delta_bar

for model_selection in model_variants:
    model = TransAE(c_in=1, r=r, h_dim=h_dim, p_dim=p_dim).to(device)
    ckpt_path = os.path.join(
        'model_para', wasser_pattern, model_selection,
        f'{model_selection}_{wasser_pattern}_{date+OOD_sample}.pth'
    )
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    with torch.no_grad():
        z_train[model_selection] = model.encode(X_train).cpu().numpy()   # (N_train, 16, 18)
        z_0710[model_selection]  = model.encode(X_0710).cpu().numpy()    # (N_0710,  16, 18)

    print(f'{model_selection}: z_train {z_train[model_selection].shape}, '
          f'z_0710 {z_0710[model_selection].shape}')

# ── Row 0: variance maps  Var_N(z_{:,c,h})  shape (C=16, H=18) ───────────────
var_maps = {m: z_train[m].var(axis=0) for m in model_variants}

# ── Representative channel for commented-out N×H slice row ───────────────────
no_consis_var_r   = (var_maps['WAD'][:, :r]    + var_maps['AD'][:, :r]).mean(axis=1)    / 2
with_consis_var_r = (var_maps['EngWAD'][:, :r] + var_maps['EngAD'][:, :r]).mean(axis=1) / 2
c_rep = int(np.argmax(no_consis_var_r / (with_consis_var_r + 1e-8)))
print(f'Representative channel c_rep={c_rep}')

# ── Row 1: delta_bar(h) = (1/C) * sum_c |mu_P[c,h] - mu_W[c,h]| ─────────────
# mu_P: mean over PB pixels in the training set  (z_train)
# mu_W: mean over all KB test pixels, excluding OOD samples used in training
# OOD_sample = '_OOD_11_17' → reindexed #11, #17 → original k = 0, 6 (KB reindex #n → k = n-11)
ood_reindex = [int(x) for x in OOD_sample.strip('_').split('_')[1:]]   # [11, 17]
ood_k       = set(n - 11 for n in ood_reindex)                          # {0, 6}
kb_test_k   = [k for k in range(10) if k not in ood_k]                  # [1,2,3,4,5,7,8,9]
print(f'KB test samples (original k): {kb_test_k}')

eps = 1e-8
delta_bars = {}
delta_stds = {}
for m in model_variants:
    mu_P  = z_train[m].mean(axis=0)             # (C=16, H=18) — PB training mean
    z_kb  = np.vstack([z_0710[m][edges_0710[k]:edges_0710[k + 1]] for k in kb_test_k])
    mu_W  = z_kb.mean(axis=0)                   # (C=16, H=18) — KB test mean
    var_P = var_maps[m]                          # (C=16, H=18) — already computed
    var_W = z_kb.var(axis=0)                     # (C=16, H=18)
    Delta = np.abs(mu_P - mu_W) / np.sqrt(var_P + var_W + eps)   # (C=16, H=18)
    delta_bars[m] = Delta.mean(axis=0)           # (H=18,) — mean across C
    delta_stds[m] = Delta.std(axis=0)            # (H=18,) — std  across C

delta_ymax = max((delta_bars[m] + delta_stds[m]).max() for m in model_variants)

# ═════════════════════════════════════════════════════════════════════════════
# Combined 2×4 figure
# ═════════════════════════════════════════════════════════════════════════════
plt.style.use('classic')

vmax_var = max(v.max() for v in var_maps.values())

fig, axes = plt.subplots(
    nrows=2, ncols=4, figsize=(18, 9),
    gridspec_kw={'height_ratios': [1, 1]}
)
# fig.suptitle(
#     r'Row 0: $\mathrm{Var}_N(z_{\cdot,c,h})$ over PB training signals   |   '
#     r'Row 1: $\bar{\Delta}(h)$ (SNR),  $\mu^P$ = PB training,  $\mu^W$ = KB test avg (excl. OOD)',
#     fontsize=12
# )

for col, m in enumerate(model_variants):

    # ── Row 0: C×H variance heatmap ─────────────────────────────────────────
    ax0 = axes[0, col]
    im0 = ax0.imshow(
        var_maps[m], aspect='auto',
        cmap='YlOrRd', vmin=0, vmax=vmax_var,
        interpolation='nearest'
    )
    ax0.axvline(r, color='dodgerblue', linewidth=2, linestyle='--')
    ax0.set_title(m, fontsize=20, fontweight='bold')
    ax0.set_xticks(range(0, 18, 2))
    ax0.set_xlabel('H (latent position)', fontsize=16)
    if col == 0:
        ax0.set_ylabel('C (channel)', fontsize=16)
        ax0.set_yticks(range(0, 16, 2))
    else:
        ax0.set_yticks([])
    ax0.tick_params(labelsize=14)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

    # ── Row 1 (commented-out alternative): N×H slice heatmap ─────────────────
    # batch_size_viz = 64
    # slices = z_0710[m][:batch_size_viz, c_rep, :]   # (N_viz, 18)
    # vlim   = max(abs(slices.min()), abs(slices.max()))
    # ax1 = axes[1, col]
    # im1 = ax1.imshow(slices, aspect='auto', cmap='RdBu_r', vmin=-vlim, vmax=vlim,
    #                  interpolation='nearest')
    # ax1.axvline(r, color='black', linewidth=2, linestyle='--')
    # ax1.set_xlabel('H (latent position)', fontsize=10)
    # ax1.set_xticks(range(0, 18, 2))
    # if col == 0:
    #     ax1.set_ylabel('N (sample index)', fontsize=10)
    # else:
    #     ax1.set_yticks([])
    # fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # ── Row 1: delta_bar(h) separation curve ─────────────────────────────────
    ax1 = axes[1, col]
    ax1.fill_between(range(18),
                     delta_bars[m] - delta_stds[m],
                     delta_bars[m] + delta_stds[m],
                     alpha=0.12, color='tab:blue', linewidth=0)
    ax1.plot(range(18), delta_bars[m], color='tab:blue', linewidth=2,
             marker='o', markersize=4)
    ax1.axvline(r, color='black', linewidth=2, linestyle='--',
                label=f'r={r}')
    ax1.set_xlim(-0.5, 17.5)
    ax1.set_ylim(0, delta_ymax * 1.15)
    ax1.set_xticks(range(0, 18, 2))
    ax1.tick_params(labelsize=14)
    ax1.set_xlabel('H (latent position)', fontsize=16)
    if col == 0:
        ax1.set_ylabel(r'$\bar{\Delta}(h)$  (SNR)', fontsize=16)
        # ax1.legend(fontsize=9, loc='upper right')
    ax1.text(0.5, -0.18, f'({chr(ord("a") + col)})',
             transform=ax1.transAxes,
             fontsize=28, ha='center', va='top',
             fontfamily='Times New Roman')

plt.tight_layout()
plt.subplots_adjust(bottom=0.08)

out_path = os.path.join(out_dir, f'latent_consistency.png')
fig.savefig(out_path, bbox_inches='tight', dpi=150)
print(f'Saved → {out_path}')
plt.show()
