# EngWAD

Code for the paper **Engineering-Informed Wasserstein-Augmented Anomaly Detection (EngWAD) for Non-Destructive Inspection** (*IISE Transactions*).

EngWAD detects weak adhesion in adhesively bonded joints from ultrasonic A-scans. A transformer autoencoder is trained on A-scans of pristine bonds with three loss terms:

- a **reconstruction loss**, which learns the normal signal manifold;
- an **engineering-informed consistency loss**, which keeps the latent tokens of the front-wall response consistent across pristine signals; and
- a **Wasserstein loss**, which pushes pristine embeddings away from a few out-of-distribution (OOD) weak-adhesion examples.

At test time, each A-scan (one pixel of the C-scan) is scored by its distance to a memory bank of pristine embeddings. A pixel-level threshold, the 95th percentile of the scores on two held-out pristine specimens, turns each specimen into a binary anomaly map. The fraction of anomalous pixels is then compared with a sample-level threshold to classify the specimen.

## Data availability

The ultrasonic scans and lap-shear test records come from physical experiments on materials provided by member companies of the Composite and Hybrid Materials Interfacing (CHMI) IUCRC. They are confidential under the CHMI Bylaws and are **not included** in this repository. The scripts expect them in `data/`:

| File | Contents | Used for |
|---|---|---|
| `ascan_all_0710_A.csv` | Batch 4: 10 pristine and 10 severe weak-adhesion specimens, one 274-sample A-scan per row | All results except Figure 4 and Table 1 |
| `ascan_test_20260302.csv` | Batch 5: 12 intermediate weak-adhesion specimens (~85% and ~70% strength) | Cross-validation testing |
| `ascan_train_0710_A_4_10_7.csv` | The 7 training pristine specimens of the fixed split used for Figure 7 | Figure 7 |
| `lap_shear_strength.xlsx` | Nominal lap-shear strength per specimen: sheet `Strength` with columns `Group`, `Nominal Strength (MPa)` and `Used in Paper` | Figure 4, Table 1 |

## Synthetic example

Because the measured data cannot be shared, [`examples/synthetic/`](examples/synthetic/README.md) provides a small **synthetic** dataset, the simulator that generates it, and a script that runs the EngWAD workflow on it end to end with the repository scripts (about 5 minutes on a laptop GPU or CPU). It reproduces a saved example result, shows the input format your own data must follow, and lists how the example configuration differs from the paper's. Its inputs and results are synthetic and are not comparable with the paper's.

```bash
python examples/synthetic/run_example.py
```

## Installation

Python 3.10 and an NVIDIA GPU are recommended. Install PyTorch 2.0.1 for your CUDA version ([previous PyTorch versions](https://pytorch.org/get-started/previous-versions/)), then:

```bash
pip install -r requirements.txt
```

The results in the paper were produced on an NVIDIA GeForce RTX 3060 Laptop GPU (PyTorch 2.0.1, CUDA 11.8) and on Google Colab (NVIDIA Tesla T4). Other hardware or library versions can change the results slightly.

## Reproducing the results

Run every script from the repository root. Settings are plain variables at the top of each script, and the values in this repository are the ones used in the paper. Outputs go to `data/cyclic/` (cross-validation folds), `model_para/` (trained models) and `results/` (tables and figures).

`create_cyclic_dataset.py`, `train_cyclic.py`, `test_cyclic.py` and `visualize_cyclic_scores.py` also accept command-line options to read other data or to run only some folds or models (`--help` lists them). Without options they use the paper's settings.

### 1. Cross-validation folds

```bash
python create_cyclic_dataset.py
```

This builds 3 rounds × 10 folds of the cyclic cross-validation in `data/cyclic/round_R/fold_F/`. In each fold, 7 pristine specimens are used for training, 2 for threshold calibration and 1 for testing, and 2 severe weak-adhesion specimens serve as OOD examples. The other 8 severe specimens and all 12 Batch 5 specimens are test specimens. The fixed round seeds reproduce the folds used in the paper.

### 2. Table 3: detection results

```bash
python train_cyclic.py          # EngWAD, WAD, EngAD and AD on all 30 folds
python train_cyclic_svdd.py     # Deep SVDD benchmark
python train_cyclic_memae.py    # MemAE benchmark
python train_cyclic_pinn.py     # PINN benchmark
python test_cyclic.py           # tests all models, including the FFT benchmark
```

`test_cyclic.py` writes `results/cyclic/master_results.csv`. Table 3 is the rows whose `round` is `mean` and `std`, in the columns `all_acc`, `all_prec`, `all_rec`, `all_f1` and `all_far` (accuracy, precision, recall, F1-score and false alarm rate).

### 3. Figure 6: anomaly-score maps

```bash
python visualize_cyclic_scores.py
```

This writes `results/cyclic/vis/scores_R3F2.png` (round 3, fold 2).

### 4. Figure A1: loss histories

Set `plot_loss = True` in `train_cyclic.py` and run it again. Instead of training, it plots the loss histories saved in step 2 to `results/cyclic/loss_history/EngWAD_loss_summary.png`.

### 5. Tables A1–A3: sensitivity to N_P, N_b and N_OOD

```bash
python train_cyclic_sens_N.py
```

Then set `eval_mode = 'sens_N'` in `test_cyclic.py` and run it. The results go to `results/cyclic/master_results_sens_N.csv`. The "Original" columns of Tables A1–A3 are the round-3 EngWAD rows of `results/cyclic/master_results.csv`.

### 6. Figures 7 and 8: latent-space analysis

Train one model per variant on the fixed split used for these figures: run `train_TransAE.py` four times, with `model_selection` set to `'EngWAD'`, `'WAD'`, `'EngAD'` and `'AD'`. Then:

```bash
python visualize_latent_consistency.py   # Figure 7 -> results/latent_consistency/latent_consistency.png
python tsne_plot_TransAE.py              # Figure 8, EngWAD panel -> results/tsne/EngWAD_t-SNE_h.png
```

For the EngAD panel of Figure 8, set `model_selection = 'EngAD'` in `tsne_plot_TransAE.py` and run it again.

### 7. Figures 3 and 4, Table 1

```bash
python visualize_ascan_sample.py   # Figure 3 -> results/latent_consistency/ascan_sample_kb*_pb*.png
python visualize_strength.py       # Figure 4 -> results/strength.png, and prints Table 1
```

### Run times

On an NVIDIA GeForce RTX 3060 Laptop GPU:
- Training EngWAD or WAD takes about 4 h per fold (up to 1,000 epochs). EngAD and AD take much less, because they have no Wasserstein term.
- Each sensitivity run takes 1–2 h per fold.
- The benchmark models, testing and plotting each take minutes.

## Files

| File | Purpose |
|---|---|
| `models.py` | Network definitions: `TransAE` (EngWAD and its ablations), `MemAE1D`, `DeepSVDD1D`, `PINN1D` |
| `utlis.py` | Shared functions: per-signal normalization, consistency and Sinkhorn–Wasserstein losses, memory-bank anomaly scoring, FFT feature |
| `create_cyclic_dataset.py` | Builds the cross-validation folds |
| `train_cyclic.py` | Trains EngWAD, WAD, EngAD and AD on every fold; plots the loss histories |
| `train_cyclic_svdd.py`, `train_cyclic_memae.py`, `train_cyclic_pinn.py` | Train the Deep SVDD, MemAE and PINN benchmarks |
| `train_cyclic_sens_N.py` | Sensitivity runs for N_P, N_b and N_OOD |
| `test_cyclic.py` | Tests all models and writes the result tables |
| `train_TransAE.py` | Trains one model on one fixed split (Figures 7–8) |
| `visualize_cyclic_scores.py` | Figure 6 |
| `visualize_latent_consistency.py` | Figure 7 |
| `tsne_plot_TransAE.py` | Figure 8 |
| `visualize_ascan_sample.py` | Figure 3 |
| `visualize_strength.py` | Figure 4 and Table 1 |
| `examples/synthetic/` | Synthetic example: simulator, synthetic data, run script and expected output |

## Citation

If you use this code, please cite:

Y. Wang, X. Liu, Z. Liu, J. Shi, and C. Zhang, "Engineering-Informed Wasserstein-Augmented Anomaly Detection (EngWAD) for Non-Destructive Inspection," *IISE Transactions*.

## License

The code is released under the [MIT License](LICENSE). The data are not covered by this license and are not distributed (see [Data availability](#data-availability)).
