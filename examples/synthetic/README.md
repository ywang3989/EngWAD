# Synthetic example: running EngWAD end to end

> **All inputs and results in this folder are SYNTHETIC.** They are simulated from scratch by
> `generate_synthetic_data.py`. They contain no measured data and are not the data of the paper.
> The example demonstrates the implementation. It is not designed to reproduce the paper's
> numbers, and its metrics should not be compared with them.

The measured ultrasonic data behind the paper are confidential. This example lets you run the
proposed method with the repository's own scripts (data splitting, EngWAD training, scoring,
thresholding, metrics and anomaly maps) on a small synthetic dataset, reproduce a saved result,
and see the input format your own data must follow.

## Quick start

From the repository root, after installing the requirements (see the main [README](../../README.md)):

```bash
python examples/synthetic/run_example.py
```

This takes about 4–4.5 minutes on an NVIDIA RTX 3060 Laptop GPU, or 3.5 minutes on the CPU (see
[Tested environment](#tested-environment-and-run-time)). To skip training and score with the saved
checkpoint instead (about 25 seconds; on the GPU below this gives exactly the numbers in
`expected_output/`, and on the CPU see [Reproducibility](#reproducibility)):

```bash
python examples/synthetic/run_example.py --skip-training
```

`run_example.py` only runs the commands below in order, writes their output to
`results/run_log.txt`, and finally compares your `master_results.csv` with the saved one.

## Step-by-step commands

Run these from `examples/synthetic/`. The repository scripts read and write `data/`, `model_para/`
and `results/` relative to the current folder, so all outputs stay inside this folder.

```bash
cd examples/synthetic

# 0. Optional: confirm data/ matches a fresh regeneration (or rewrite it: drop --check)
python generate_synthetic_data.py --check

# 1. Build cross-validation fold 1 of round 1 from the two synthetic campaign files
python ../../create_cyclic_dataset.py --campaign-a data/synthetic_campaign_A.csv \
    --campaign-b data/synthetic_campaign_B.csv --layout data/layout.json --rounds 1 --folds 1

# 2. Train EngWAD on that fold (60 epochs, seed 0)
python ../../train_cyclic.py --variants EngWAD --rounds 1 --folds 1 --epochs 60 --seed 0

# 3. Plot its loss history
python ../../train_cyclic.py --plot-loss

# 4. Test EngWAD and the FFT baseline (the FFT baseline needs no training)
python ../../test_cyclic.py --variants EngWAD FFT --rounds 1 --folds 1

# 5. Draw the pixel-level anomaly-score maps
python ../../visualize_cyclic_scores.py --mode all --folds 1:1 --models EngWAD FFT \
    --dpi 200 --title-prefix "SYNTHETIC DATA - "
```

On Windows, write each command on one line (or replace `\` with `` ` `` in PowerShell).

## Outputs

| File (after a run) | Saved copy in `expected_output/` | Contents |
|---|---|---|
| `data/cyclic/round_1/fold_1/` | (not saved; rebuilt by step 1) | `train.csv`, `augment.csv`, `test.csv`, `fold_meta.json` |
| `model_para/cyclic/round_1/fold_1/EngWAD.pth` | `EngWAD.pth` | trained EngWAD weights (280 KB) |
| `results/cyclic/loss_history/EngWAD_r1_f1.npy` | `EngWAD_r1_f1.npy` | per-epoch reconstruction, consistency and Wasserstein losses |
| `results/cyclic/loss_history/EngWAD_r1_f1_loss.png` | `EngWAD_r1_f1_loss.png` | plot of those losses |
| `results/cyclic/master_results.csv` | `master_results.csv` | sample-level metrics and thresholds per model |
| `results/cyclic/vis/scores_R1F1.png` | `scores_R1F1.png` | pixel-level anomaly-score maps |
| `results/run_log.txt` | `run_log.txt` | commands, console output, timings and SHA-256 of the outputs |

The files in `expected_output/` come from one run of `run_example.py` on a clean copy of the
repository, on the GPU listed below.

### The saved result

![Synthetic anomaly-score maps](expected_output/scores_R1F1.png)

Each column is one specimen of the test fold and each row a model. Colours are pixel-level
anomaly scores, and the black contour is the pixel threshold (95th percentile of the two
calibration specimens). The column labels are the ones the plotting script uses for the paper's
data:

| Label | Synthetic specimens |
|---|---|
| `#k (PB-cal)`, `#k (PB)` | pristine specimens of campaign A (`SYN-A-10` to `SYN-A-19`): 2 calibration, 1 held-out test |
| `#k (KB-OOD)` | the 2 defective campaign-A specimens used as OOD examples in training |
| `#k (KB)` | the other 8 defective campaign-A specimens (`defect_high`) |
| `0302#k (KB)` | campaign B (`SYN-B-00` to `SYN-B-11`): `defect_low` (k = 0–5), `defect_medium` (k = 6–11) |

EngWAD marks the simulated weak-bond patch in every defective specimen and leaves the pristine
specimens low. Compare with `data/preview.png`, which shows the simulated defect of every specimen.

Sample-level results in `expected_output/master_results.csv` (one fold, so no spread):

| Model | Campaign A: 8 defective + 1 pristine | Campaign B: 12 defective | All 21 test specimens |
|---|---|---|---|
| EngWAD | all correct | 12 of 12 flagged | accuracy 1.000, recall 1.000, false alarm rate 0.000 |
| FFT baseline | all correct | 5 of 12 flagged | accuracy 0.667, recall 0.650, false alarm rate 0.000 |

## Input format, for your own data

These are the requirements of `create_cyclic_dataset.py` and the scripts after it.

- **Two CSV files**, one A-scan per row, **274 numeric columns**, no header, index or label column.
  The example uses 8-bit integer amplitudes (0–255, offset 127). Any units or offset work, because
  every A-scan is standardized on its own (zero mean, unit variance) before entering the model.
- **Campaign A: 20 specimens**, stacked by index k. k = 0–9 are defective (the 2 OOD examples of
  each fold are drawn from them; the others are test specimens), and k = 10–19 are pristine (7 for
  training, 2 for threshold calibration, 1 held-out test specimen per fold).
- **Campaign B: 12 defective specimens**, used only for testing.
- **Rows of one specimen are beam-major**: row `b * nscan + s` is grid position (b, s), so
  `rows.reshape(nbeam, nscan)` gives the C-scan.
- **A layout file** (`data/layout.json`) gives each specimen's grid size:
  `{"campaign_a": {"nbeam": [20 integers], "nscan": [20 integers]}, "campaign_b": {...12...}}`.
  Other keys are ignored. `create_cyclic_dataset.py` stops with an error if the row counts do not
  match.
- **Labels are per specimen**, given only by the index ranges above. There are no pixel labels.
- **Limits of the current scripts**: the trace length is fixed at 274 samples by the network
  (18 patches of 16 samples), and the specimen counts (10 + 10 + 12) are built into the
  cross-validation design. Other counts or lengths need changes to those scripts.

Run the commands above with your own files in place of the synthetic ones. Drop `--rounds`,
`--folds` and `--epochs` to run all 3 × 10 folds with the paper's training budget.

## The simulation

Each A-scan is a sum of echoes plus noise, sampled at 100 MHz (274 samples = 2.74 µs). The
adherend above the bondline is a 9-ply CFRP laminate, so its ply interfaces add weak echoes
between the front-wall and bondline echoes:

| Feature | How it is simulated | Main parameters |
|---|---|---|
| Transmitted pulse | Gaussian-windowed tone burst | 7.5 MHz centre frequency, envelope SD 5 samples |
| Front-wall echo | strongest echo, at sample 40 | amplitude 95 counts |
| Ply-interface echoes | 9 CFRP plies between the front wall (sample 40) and the bondline (sample 175): one echo from each of the 8 ply-to-ply interfaces, one ply (15 samples, 150 ns) apart, with the polarity of the bondline echo. With the bondline echo they make the trace ring with one cycle per ply, 9 in all | reflection 0.08 per interface; not changed by a weak bond |
| Bondline echo | at sample 175; reflection coefficient 0.22 for a bonded joint (SD 0.02 between specimens, 0.015 within a specimen) | rises toward 0.60 and gains up to 0.8 rad of phase in weak-bond regions |
| Back-wall echo | at sample 250, scaled by the bondline transmission (1 − reflection)² | reflection 0.65 |
| Attenuation | amplitude × exp(−0.0045 × samples travelled after the front wall) | |
| Coupling variation | gain per specimen (log-normal, SD 0.05) and smooth gain field per pixel (SD 0.03) | |
| Thickness / surface variation | smooth arrival-time shifts | SD 0.6 samples (all echoes), +0.4 samples (bondline and back wall; the ply echoes in proportion to their depth) |
| Structural clutter | white noise filtered by the pulse shape | SD 2.5 counts |
| Electronic noise | white Gaussian | SD 1.5 counts |
| Digitizer | rounded and clipped to 0–255, offset 127 | |

Spatial fields are white noise smoothed with a 2-pixel Gaussian. Specimen grids are 13–17 × 13–17
positions. The weak-bond region of a defective specimen is a randomly placed and oriented ellipse
with a smooth edge, whose weight (0 = bonded, 1 = fully weak) scales the bondline change:

| Group | Specimens | Severity | Ellipse area (fraction of specimen) |
|---|---|---|---|
| `defect_high` | campaign A, k = 0–9 | 1.0 | 25–45 % |
| `pristine` | campaign A, k = 10–19 | – | – |
| `defect_low` | campaign B, k = 0–5 | 0.55 | 15–30 % |
| `defect_medium` | campaign B, k = 6–11 | 0.75 | 20–40 % |

All parameters are in `PARAMS` at the top of `generate_synthetic_data.py` and are copied into
`data/layout.json` together with every specimen's synthetic ID (`SYN-A-00` …), grid size and
defect geometry. The centre frequency and sampling rate match the inspection settings reported in
the paper. All other values are illustrative.

**Simplifications.** The model superposes delayed pulses. It has no wave propagation,
diffraction, beam spreading or focusing, no multiple reflections inside the layers, no
transmission losses at the ply interfaces, and no frequency-dependent attenuation. All plies are
equally thick and all ply interfaces reflect equally; the layer between the bondline and the back
wall has no ply structure. A weak bond is represented only by a stronger, phase-shifted
bondline echo and the weaker back-wall echo behind it, not by an interfacial spring model.
Defects are smooth ellipses, specimens have no edge effects or coupling dropouts, and the front
wall never saturates the digitizer. Specimen grids are smaller than in the paper so that the
example runs in minutes.

## Example configuration compared with the paper

The example runs the unmodified training, scoring and thresholding code. Only these settings
differ, all through command-line options:

| Setting | Paper | This example |
|---|---|---|
| Data | measured ultrasonic scans (confidential) | synthetic scans from `generate_synthetic_data.py` |
| Cross-validation folds | 3 rounds × 10 folds | round 1, fold 1 |
| Models | EngWAD, its 3 ablations and 4 benchmarks | EngWAD and the FFT baseline |
| Maximum training epochs | 1000 (with early stopping) | 60 |
| Random seed | not fixed | 0 (`--seed 0`) |
| Specimen grids | 23–32 × 22–36 positions | 13–17 × 13–17 positions |
| Map resolution | 600 dpi | 200 dpi |

The network, loss terms and weights, optimizer and schedule, anomaly scoring, the 95th-percentile
pixel threshold and the sample-level threshold are the same as in the paper.

## Tested environment and run time

- **Software:** Windows 11; Python 3.10.6; PyTorch 2.0.1 (CUDA 11.8); torchvision 0.15.2;
  NumPy 1.26.4; pandas 1.5.1; SciPy 1.11.4; scikit-learn 1.3.2; POT 0.9.6.post1;
  Matplotlib 3.8.2; Pillow 11.1.0; tqdm 4.66.1. These are the versions in `requirements.txt`.
- **Hardware:** AMD Ryzen 9 5900HS (16 GB RAM); NVIDIA GeForce RTX 3060 Laptop GPU (6 GB).

| Run | GPU | CPU only |
|---|---|---|
| Full example (`run_example.py`) | 240–271 s, of which 210–238 s training (two runs) | 198 s, of which 168 s training |
| Without training (`--skip-training`) | 22 s | 24 s |

The CPU is faster for this small example because each training step is tiny.

## Reproducibility

- **Inputs.** `generate_synthetic_data.py` rewrites `data/` byte for byte with NumPy 1.26.4;
  `--check` confirms it. Other NumPy versions may change the random stream.
- **Same machine.** With `--seed 0`, two independent full runs on the GPU above gave
  bit-identical checkpoints, loss histories, results tables and figures.
- **Other hardware or software.** Training then follows a different random path, so the model and
  its thresholds differ, and specimens close to the sample threshold can be decided differently.
  In a CPU-only test, the thresholds changed (pixel threshold 0.961 instead of 0.892, sample
  threshold 0.068 instead of 0.088), but every sample-level decision and metric stayed the same.
  `run_example.py` reports the largest difference from the saved table.
- **Reproduction with the saved model.** `run_example.py --skip-training` scores with the saved
  checkpoint. On the GPU above it reproduced `expected_output/master_results.csv` exactly. On the
  CPU, every metric and the sample threshold were the same, and the pixel threshold came out
  0.0007 higher (0.8922 instead of 0.8915), because the CPU and GPU compute slightly differently.
- Figure files can differ in bytes between Matplotlib versions even when their content is the same.

## Files

| File | Purpose |
|---|---|
| `generate_synthetic_data.py` | simulator; writes `data/` (`--check` compares, `--preview` draws `data/preview.png`) |
| `run_example.py` | runs the commands above and logs them |
| `data/synthetic_campaign_A.csv`, `data/synthetic_campaign_B.csv` | synthetic A-scans (inputs) |
| `data/synthetic_campaign_A_truth.csv`, `data/synthetic_campaign_B_truth.csv` | simulated defect weight of every A-scan row, for checking the maps |
| `data/layout.json` | grid size, group and defect geometry of every specimen, and all simulation parameters |
| `data/preview.png` | example A-scans (full trace and enlarged over the plies) and the simulated defect of every specimen |
| `expected_output/` | outputs of the reference run (see above) |
