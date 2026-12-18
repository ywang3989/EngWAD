"""
Generate the SYNTHETIC ultrasonic A-scan dataset used by the EngWAD example.

Every value is simulated from the parameters in PARAMS with a fixed random seed. No measured
data is used, read, resampled or normalized here.

The files have the same structure as the inputs of create_cyclic_dataset.py:
  - one A-scan per row, 274 integer samples (8-bit range 0-255, baseline 127), no header;
  - specimens stacked in index order; inside a specimen the rows are beam-major, so
    rows.reshape(nbeam, nscan) gives the C-scan grid;
  - campaign A has 20 specimens: k = 0-9 defective (the OOD examples are drawn from these),
    k = 10-19 pristine; campaign B has 12 defective specimens of two milder severities.

Output (in --out-dir, default ./data):
  synthetic_campaign_A.csv, synthetic_campaign_B.csv              A-scans
  synthetic_campaign_A_truth.csv, synthetic_campaign_B_truth.csv  simulated defect weight
      (0 = bonded, 1 = fully weak) for each row of the A-scan file, for checking the maps
  layout.json   grid size, group and defect geometry of every specimen, and PARAMS

Usage:
  python generate_synthetic_data.py             # write ./data
  python generate_synthetic_data.py --check     # regenerate in memory and compare with ./data
  python generate_synthetic_data.py --preview   # also save ./data/preview.png
"""
import argparse
import hashlib
import io
import json
import math
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

PARAMS = {
    'seed': 20261210,
    'n_samples': 274,                    # fixed by the EngWAD model (18 patches of 16 samples)
    'sampling_rate_MHz': 100.0,
    'centre_frequency_MHz': 7.5,
    'pulse_envelope_sd_samples': 5.0,    # Gaussian envelope of the transmitted pulse
    'baseline_counts': 127.0,            # 8-bit digitizer offset
    'echo_time_samples': {'front_wall': 40.0, 'bondline': 175.0, 'back_wall': 250.0},
    'front_wall_amplitude_counts': 95.0,
    'attenuation_per_sample': 0.0045,    # amplitude factor exp(-a * samples after the front wall)
    'ply_count': 9,                      # CFRP plies between the front wall and the bondline
    'ply_interface_reflection': 0.08,    # each of the ply_count - 1 ply-to-ply interfaces
    'bondline_reflection': {
        'bonded_mean': 0.22,             # well-bonded interface
        'bonded_specimen_sd': 0.02,      # specimen-to-specimen spread
        'bonded_pixel_sd': 0.015,        # smooth within-specimen spread
        'fully_weak': 0.60,              # reflection where the bond is fully weak
    },
    'bondline_phase_shift_rad': 0.8,     # extra bondline phase at full weakness
    'back_wall_reflection': 0.65,        # back-wall echo scales with (1 - bondline reflection)^2
    'gain_sd': {'specimen': 0.05, 'pixel': 0.03},              # coupling variation (log / relative)
    'arrival_jitter_sd_samples': {'front_wall': 0.6, 'bondline': 0.4},
    'spatial_correlation_px': 2.0,       # Gaussian smoothing of the random spatial fields
    'clutter_sd_counts': 2.5,            # band-limited structural noise
    'noise_sd_counts': 1.5,              # white electronic noise
    'grid_size_px': [13, 17],            # nbeam and nscan drawn uniformly from this range
    'defect_edge_width': 0.3,            # taper of the defect patch, fraction of its radius
    'groups': {
        'campaign_a': [
            {'k': list(range(0, 10)), 'group': 'defect_high', 'severity': 1.0, 'area_fraction': [0.25, 0.45]},
            {'k': list(range(10, 20)), 'group': 'pristine', 'severity': 0.0, 'area_fraction': [0.0, 0.0]},
        ],
        'campaign_b': [
            {'k': list(range(0, 6)), 'group': 'defect_low', 'severity': 0.55, 'area_fraction': [0.15, 0.30]},
            {'k': list(range(6, 12)), 'group': 'defect_medium', 'severity': 0.75, 'area_fraction': [0.20, 0.40]},
        ],
    },
}
CAMPAIGNS = {'campaign_a': ('A', 20), 'campaign_b': ('B', 12)}


def pulse(tau, phase, p):
    """Gaussian-windowed tone burst; tau in samples."""
    f = p['centre_frequency_MHz'] / p['sampling_rate_MHz']          # cycles per sample
    s = p['pulse_envelope_sd_samples']
    return np.exp(-0.5 * (tau / s) ** 2) * np.cos(2 * np.pi * f * tau + phase)


def smooth_field(rng, shape, p):
    f = gaussian_filter(rng.standard_normal(shape), sigma=p['spatial_correlation_px'], mode='reflect')
    return f / (f.std() + 1e-12)


def defect_map(rng, nb, ns, area_range, p):
    """Elliptical weak-bond patch with a smooth edge; returns weight map and its geometry."""
    area = rng.uniform(*area_range) * nb * ns
    aspect = rng.uniform(0.7, 1.4)
    a = math.sqrt(area / math.pi * aspect)            # semi-axis along the beam direction
    b = math.sqrt(area / math.pi / aspect)            # semi-axis along the scan direction
    angle = rng.uniform(0.0, math.pi)
    ci = rng.uniform(0.3, 0.7) * (nb - 1)
    cj = rng.uniform(0.3, 0.7) * (ns - 1)
    ii, jj = np.meshgrid(np.arange(nb), np.arange(ns), indexing='ij')
    u = (ii - ci) * math.cos(angle) + (jj - cj) * math.sin(angle)
    v = -(ii - ci) * math.sin(angle) + (jj - cj) * math.cos(angle)
    rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    m = np.clip((1.0 - rho) / p['defect_edge_width'], 0.0, 1.0)
    m = m * m * (3.0 - 2.0 * m)                        # smoothstep edge
    geom = {'centre_px': [round(ci, 3), round(cj, 3)], 'semi_axes_px': [round(a, 3), round(b, 3)],
            'angle_deg': round(math.degrees(angle), 2)}
    return m, geom


def simulate_specimen(rng, nb, ns, severity, area_range, p):
    """Return (A-scans (nb*ns, n_samples) int, defect weight (nb*ns,), geometry or None)."""
    T = p['n_samples']
    t = np.arange(T, dtype=float)
    te = p['echo_time_samples']
    br = p['bondline_reflection']
    att = p['attenuation_per_sample']

    gain = math.exp(rng.normal(0.0, p['gain_sd']['specimen'])) * \
        (1.0 + p['gain_sd']['pixel'] * smooth_field(rng, (nb, ns), p))
    jit_fw = p['arrival_jitter_sd_samples']['front_wall'] * smooth_field(rng, (nb, ns), p)
    jit_bl = jit_fw + p['arrival_jitter_sd_samples']['bondline'] * smooth_field(rng, (nb, ns), p)
    r0 = rng.normal(br['bonded_mean'], br['bonded_specimen_sd']) + \
        br['bonded_pixel_sd'] * smooth_field(rng, (nb, ns), p)
    if severity > 0:
        m, geom = defect_map(rng, nb, ns, area_range, p)
    else:
        m, geom = np.zeros((nb, ns)), None

    r_bl = r0 + (br['fully_weak'] - r0) * severity * m
    phase_bl = math.pi + p['bondline_phase_shift_rad'] * severity * m
    a0 = p['front_wall_amplitude_counts'] * gain
    a_fw = a0
    a_bl = a0 * math.exp(-att * (te['bondline'] - te['front_wall'])) * r_bl
    a_bw = a0 * math.exp(-att * (te['back_wall'] - te['front_wall'])) * p['back_wall_reflection'] * \
        ((1.0 - r_bl) / (1.0 - br['bonded_mean'])) ** 2

    flat = lambda x: x.reshape(-1, 1)                  # beam-major pixel order
    x = (p['baseline_counts']
         + flat(a_fw) * pulse(t - te['front_wall'] - flat(jit_fw), 0.0, p)
         + flat(a_bl) * pulse(t - te['bondline'] - flat(jit_bl), flat(phase_bl), p)
         + flat(a_bw) * pulse(t - te['back_wall'] - flat(jit_bl), math.pi, p))

    # Ply-to-ply interfaces of the CFRP adherend: ply_count - 1 weak echoes, one ply apart between the
    # front wall and the bondline, with the polarity of the bondline echo. Together with the bondline
    # they make the trace ring with one cycle per ply. They follow the local thickness (arrival shifts
    # interpolate between the two jitter fields) and draw no random numbers of their own.
    for i in range(1, p['ply_count']):
        frac = i / p['ply_count']
        t_i = te['front_wall'] + frac * (te['bondline'] - te['front_wall'])
        a_i = a0 * math.exp(-att * (t_i - te['front_wall'])) * p['ply_interface_reflection']
        x += flat(a_i) * pulse(t - t_i - flat(jit_fw + frac * (jit_bl - jit_fw)), math.pi, p)

    kernel = pulse(np.arange(-20, 21, dtype=float), 0.0, p)
    clutter = fftconvolve(rng.standard_normal((nb * ns, T)), kernel[None, :], mode='same', axes=1)
    clutter /= clutter.std() + 1e-12
    envelope = np.where(t < te['front_wall'] - 10, 0.3,
                        0.3 + 0.7 * np.exp(-att * np.maximum(t - te['front_wall'], 0.0)))
    x += p['clutter_sd_counts'] * clutter * envelope
    x += rng.normal(0.0, p['noise_sd_counts'], size=x.shape)
    return np.clip(np.rint(x), 0, 255).astype(np.int16), (severity * m).reshape(-1), geom


def generate(p=PARAMS):
    """Return {filename: bytes} for all output files (deterministic for a given numpy)."""
    rng = np.random.default_rng(p['seed'])
    files, layout = {}, {
        'description': 'SYNTHETIC ultrasonic A-scans for the EngWAD example. Simulated from the '
                       'parameters below; contains no measured data.',
        'generator': 'examples/synthetic/generate_synthetic_data.py',
        'parameters': p,
    }
    for cname, (letter, n_spec) in CAMPAIGNS.items():
        group_of = {k: g for g in p['groups'][cname] for k in g['k']}
        scans, truth, specs, row = [], [], [], 0
        for k in range(n_spec):
            g = group_of[k]
            nb = int(rng.integers(p['grid_size_px'][0], p['grid_size_px'][1] + 1))
            ns = int(rng.integers(p['grid_size_px'][0], p['grid_size_px'][1] + 1))
            x, m, geom = simulate_specimen(rng, nb, ns, g['severity'], g['area_fraction'], p)
            scans.append(x)
            truth.append(m)
            spec = {'k': k, 'id': f'SYN-{letter}-{k:02d}', 'group': g['group'], 'nbeam': nb, 'nscan': ns,
                    'rows': [row, row + nb * ns]}
            if geom:
                spec['defect'] = dict(severity=g['severity'], **geom,
                                      weak_area_fraction=round(float((m > 0.5).mean()), 4))
            specs.append(spec)
            row += nb * ns
        base = f'synthetic_campaign_{letter}'
        files[f'{base}.csv'] = to_csv(np.vstack(scans), '%d')
        files[f'{base}_truth.csv'] = to_csv(np.concatenate(truth).reshape(-1, 1), '%.4f')
        layout[cname] = {'file': f'{base}.csv', 'truth_file': f'{base}_truth.csv',
                         'nbeam': [s['nbeam'] for s in specs], 'nscan': [s['nscan'] for s in specs],
                         'specimens': specs}
    files['layout.json'] = (json.dumps(layout, indent=2) + '\n').encode('ascii')
    return files


def to_csv(arr, fmt):
    buf = io.StringIO()
    np.savetxt(buf, arr, fmt=fmt, delimiter=',')      # '\n' line endings on every platform
    return buf.getvalue().encode('ascii')


def save_preview(out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    layout = json.load(open(os.path.join(out_dir, 'layout.json')))
    a = np.loadtxt(os.path.join(out_dir, layout['campaign_a']['file']), delimiter=',')
    ta = np.loadtxt(os.path.join(out_dir, layout['campaign_a']['truth_file']), delimiter=',')
    tb = np.loadtxt(os.path.join(out_dir, layout['campaign_b']['truth_file']), delimiter=',')
    specs = [('A', s, ta) for s in layout['campaign_a']['specimens']] + \
            [('B', s, tb) for s in layout['campaign_b']['specimens']]
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(5, 8, height_ratios=[2.2, 1, 1, 1, 1], hspace=0.9)
    ax = fig.add_subplot(gs[0, :5])
    axz = fig.add_subplot(gs[0, 5:])
    defect0 = layout['campaign_a']['specimens'][0]
    centre = int(np.argmax(ta[defect0['rows'][0]:defect0['rows'][1]])) + defect0['rows'][0]
    pristine0 = layout['campaign_a']['specimens'][10]['rows'][0]
    te, n_ply = PARAMS['echo_time_samples'], PARAMS['ply_count']
    for axis in (ax, axz):
        axis.plot(a[pristine0], lw=1, label=f"bonded pixel ({layout['campaign_a']['specimens'][10]['id']})")
        axis.plot(a[centre], lw=1, label=f"weak-bond pixel ({defect0['id']})")
    for name, t0 in te.items():
        ax.annotate(name.replace('_', ' '), (t0, 235), ha='center', fontsize=8)
    ax.axvspan(te['front_wall'], te['bondline'], color='0.93', zorder=0)
    ax.annotate(f'{n_ply} CFRP plies', ((te['front_wall'] + te['bondline']) / 2, 178), ha='center', fontsize=8)
    ax.set(xlim=(0, 273), ylim=(0, 255), xlabel='sample (10 ns each)', ylabel='amplitude [counts]',
           title='Example A-scans: bonded vs weak-bond pixel')
    ax.legend(fontsize=8, loc='lower left')
    for i in range(1, n_ply):                              # ply-to-ply interfaces
        axz.axvline(te['front_wall'] + i * (te['bondline'] - te['front_wall']) / n_ply, color='0.7', lw=0.6, ls=':')
    axz.set(xlim=(te['front_wall'] - 5, te['bondline'] + 12), ylim=(90, 160), xlabel='sample (10 ns each)',
            title=f'Zoom: {n_ply} plies, one cycle each (dotted: ply interfaces)')
    axz.title.set_fontsize(9)
    for i, (letter, s, truth) in enumerate(specs):
        axm = fig.add_subplot(gs[1 + i // 8, i % 8])
        axm.imshow(truth[s['rows'][0]:s['rows'][1]].reshape(s['nbeam'], s['nscan']),
                   vmin=0, vmax=1, cmap='viridis', interpolation='nearest')
        axm.set_title(f"{s['id']}\n{s['group']}", fontsize=6)
        axm.set_xticks([]); axm.set_yticks([])
    fig.suptitle('SYNTHETIC DATA. Top: example A-scans. Below: simulated defect weight of every '
                 'specimen (0 = bonded, 1 = fully weak)', fontsize=10, y=0.94)
    out = os.path.join(out_dir, 'preview.png')
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f'Saved {out}')


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='Generate the SYNTHETIC EngWAD example dataset.')
    ap.add_argument('--out-dir', default=os.path.join(here, 'data'))
    ap.add_argument('--check', action='store_true', help='compare with existing files instead of writing')
    ap.add_argument('--preview', action='store_true', help='also save preview.png')
    args = ap.parse_args()

    files = generate()
    if args.check:
        bad = 0
        for name, data in files.items():
            path = os.path.join(args.out_dir, name)
            same = os.path.exists(path) and open(path, 'rb').read() == data
            bad += not same
            print(f"  {'identical' if same else 'DIFFERENT'}  {name}")
        print('All files identical to a fresh regeneration.' if not bad else f'{bad} file(s) differ.')
        sys.exit(1 if bad else 0)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, data in files.items():
        with open(os.path.join(args.out_dir, name), 'wb') as fh:
            fh.write(data)
        print(f'  wrote {name:<34} sha256 {hashlib.sha256(data).hexdigest()[:16]}...')
    lay = json.loads(files['layout.json'])
    print(f"Campaign A: {sum(n * m for n, m in zip(lay['campaign_a']['nbeam'], lay['campaign_a']['nscan']))} "
          f"A-scans; campaign B: {sum(n * m for n, m in zip(lay['campaign_b']['nbeam'], lay['campaign_b']['nscan']))} "
          f"A-scans; {PARAMS['n_samples']} samples each.")
    if args.preview:
        save_preview(args.out_dir)


if __name__ == '__main__':
    main()
