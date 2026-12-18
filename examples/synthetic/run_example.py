"""
Run the SYNTHETIC EngWAD example end to end (from any folder):

    python examples/synthetic/run_example.py

The script changes into examples/synthetic/ and runs the commands listed in README.md, in
order, with the repository's own scripts. Those scripts read and write data/, model_para/ and
results/ relative to the current folder, so everything stays inside examples/synthetic/.

Options:
  --epochs N        maximum training epochs (default 60; the paper allowed up to 1000)
  --skip-training   use the saved checkpoint expected_output/EngWAD.pth instead of training

A log with the commands, their output, timings and SHA-256 fingerprints of the outputs is
written to results/run_log.txt. At the end, the numbers in results/cyclic/master_results.csv
are compared with expected_output/master_results.csv.
"""
import argparse
import csv
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join('..', '..')                      # relative to HERE, as in README.md
OUTPUTS = [
    os.path.join('model_para', 'cyclic', 'round_1', 'fold_1', 'EngWAD.pth'),
    os.path.join('results', 'cyclic', 'loss_history', 'EngWAD_r1_f1.npy'),
    os.path.join('results', 'cyclic', 'loss_history', 'EngWAD_r1_f1_loss.png'),
    os.path.join('results', 'cyclic', 'master_results.csv'),
    os.path.join('results', 'cyclic', 'vis', 'scores_R1F1.png'),
]


def sha256(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def compare_results(new_csv, ref_csv):
    """Largest absolute difference between the numeric cells of two master_results.csv files."""
    def rows(p):
        with open(p, newline='') as fh:
            return [r for r in csv.reader(fh) if r]
    a, b = rows(new_csv), rows(ref_csv)
    if len(a) != len(b) or any(x[:3] != y[:3] for x, y in zip(a, b)):
        return None
    diff = 0.0
    for x, y in zip(a[1:], b[1:]):
        for u, v in zip(x[3:], y[3:]):
            if u == v:
                continue
            try:
                diff = max(diff, abs(float(u) - float(v)))
            except ValueError:
                return None
    return diff


def main():
    ap = argparse.ArgumentParser(description='Run the SYNTHETIC EngWAD example end to end.')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--skip-training', action='store_true')
    args = ap.parse_args()
    os.chdir(HERE)
    py = sys.executable
    env = dict(os.environ, PYTHONIOENCODING='utf-8')

    steps = [
        ('check the synthetic data against a fresh regeneration',
         [py, 'generate_synthetic_data.py', '--check']),
        ('build cross-validation fold R1F1',
         [py, os.path.join(REPO, 'create_cyclic_dataset.py'),
          '--campaign-a', 'data/synthetic_campaign_A.csv', '--campaign-b', 'data/synthetic_campaign_B.csv',
          '--layout', 'data/layout.json', '--rounds', '1', '--folds', '1']),
        ('train EngWAD',
         [py, os.path.join(REPO, 'train_cyclic.py'), '--variants', 'EngWAD', '--rounds', '1', '--folds', '1',
          '--epochs', str(args.epochs), '--seed', '0']),
        ('plot the loss history',
         [py, os.path.join(REPO, 'train_cyclic.py'), '--plot-loss']),
        ('test EngWAD and the FFT baseline',
         [py, os.path.join(REPO, 'test_cyclic.py'), '--variants', 'EngWAD', 'FFT', '--rounds', '1', '--folds', '1']),
        ('draw the anomaly-score maps',
         [py, os.path.join(REPO, 'visualize_cyclic_scores.py'), '--mode', 'all', '--folds', '1:1',
          '--models', 'EngWAD', 'FFT', '--dpi', '200', '--title-prefix', 'SYNTHETIC DATA - ']),
    ]
    if args.skip_training:
        ckpt_dir = os.path.dirname(OUTPUTS[0])
        os.makedirs(ckpt_dir, exist_ok=True)
        shutil.copy(os.path.join('expected_output', 'EngWAD.pth'), ckpt_dir)
        steps = [s for s in steps if s[0] not in ('train EngWAD', 'plot the loss history')]

    os.makedirs('results', exist_ok=True)
    log = open(os.path.join('results', 'run_log.txt'), 'w', encoding='utf-8')

    def say(msg=''):
        print(msg, flush=True)
        log.write(msg + '\n')
        log.flush()

    try:
        import torch
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'
        tv = f'torch {torch.__version__} (CUDA {torch.version.cuda})'
    except Exception as exc:                          # torch missing: the steps will fail loudly
        dev, tv = 'unknown', f'torch not importable ({exc})'
    say('SYNTHETIC EngWAD example - all inputs and results are synthetic')
    say(f'python {platform.python_version()} | {tv} | device: {dev} | {platform.platform()}')
    say(f'started {time.strftime("%Y-%m-%d %H:%M:%S")}, epochs={args.epochs}, '
        f'skip_training={args.skip_training}')

    t_all = time.perf_counter()
    for name, cmd in steps:
        shown = ' '.join(['python'] + [c if ' ' not in c else f'"{c}"' for c in cmd[1:]])
        say(f'\n=== {name} ===\n$ {shown}')
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                text=True, encoding='utf-8', errors='replace')
        for line in proc.stdout:
            say(line.rstrip('\n'))
        rc = proc.wait()
        say(f'--- {name}: {time.perf_counter() - t0:.1f} s, exit code {rc}')
        if rc:
            sys.exit(rc)
    say(f'\nTotal run time: {time.perf_counter() - t_all:.1f} s')

    say('\nOutputs (SHA-256):')
    for p in OUTPUTS:
        if os.path.exists(p):
            say(f'  {sha256(p)}  {p}')
    ref = os.path.join('expected_output', 'master_results.csv')
    if os.path.exists(ref):
        d = compare_results(OUTPUTS[3], ref)
        if d is None:
            say('master_results.csv: layout differs from expected_output/master_results.csv')
        elif d == 0:
            say('master_results.csv: identical numbers to expected_output/master_results.csv')
        else:
            say(f'master_results.csv: largest difference from expected_output is {d:.4f} '
                '(expected on other hardware or library versions)')
    log.close()


if __name__ == '__main__':
    main()
