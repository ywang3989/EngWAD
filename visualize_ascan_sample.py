from utlis import *

np.random.seed(42)

date  = '0710_A_4_10_7'
depth = 274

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
kb_split     = int(edges_0710[10])

X_raw = np.genfromtxt(
    os.path.join('data', 'ascan_all_0710_A.csv'), delimiter=','
).astype('f4')

kb_idx = np.random.randint(0, kb_split)
pb_idx = np.random.randint(kb_split, X_raw.shape[0])

sig_kb = X_raw[kb_idx, :depth]
sig_pb = X_raw[pb_idx, :depth]
print(f'KB signal index: {kb_idx},  PB signal index: {pb_idx}')

out_dir = os.path.join('results', 'latent_consistency')
os.makedirs(out_dir, exist_ok=True)

plt.style.use('classic')
fig, axes = plt.subplots(1, 2, figsize=(7, 8))

for ax, sig, label, color in zip(
    axes,
    [sig_pb, sig_kb],
    ['Pristine', 'Weak Adhesion'],
    ['tab:blue', 'tab:red']
):
    ax.plot(sig, range(depth), color=color, linewidth=1.2)
    ax.invert_yaxis()
    ax.set_title(label, fontsize=16, fontweight='bold')
    ax.set_xlabel('Amplitude', fontsize=14)
    if ax is axes[0]:
        ax.set_ylabel('Depth (sample index)', fontsize=14)
    ax.tick_params(labelsize=12)

plt.tight_layout()
out_path = os.path.join(out_dir, f'ascan_sample_kb{kb_idx}_pb{pb_idx}.png')
fig.savefig(out_path, bbox_inches='tight', dpi=150)
print(f'Saved → {out_path}')
plt.show()
