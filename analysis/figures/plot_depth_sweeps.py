"""Appendix A depth-width sweeps (CNN and ESCNN) from the invariant-loss runs.

Depth 4 comes from the main width sweeps (outputs/{ESCNN,CNNaug}_params, 26_09 runs) and
the other depths from outputs/depth_{ESCNN,CNNaug}. Plots the near-wall validation loss
against width and parameter count, one curve per depth, and prints the data. Runs
without eval_results.npy are listed and left out. CPU, seconds.

    uv run python analysis/figures/plot_depth_sweeps.py [--out DIR]
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
                     'font.size': 9, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5})

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARCH = {
    'ESCNN': (['outputs/ESCNN_params/26_09*/', 'outputs/depth_ESCNN/*/'], 'Number of regular representations',
              'escnn_sweep_by_nlayers.pdf'),
    'CNN': (['outputs/CNNaug_params/26_09*/', 'outputs/depth_CNNaug/*/'], 'Number of channels',
            'cnn_sweep_by_depth_width.pdf'),
}


def load(patterns):
    rows = []
    for pat in patterns:
        for d in sorted(glob.glob(os.path.join(REPO, pat))):
            m = yaml.safe_load(open(os.path.join(d, 'config.yaml')))['model']
            depth, width = ((m['n_layers'], m['n_reg_repr']) if m['model_type'] == 'sgsESCNN'
                            else (len(m['hidden_channels']), m['hidden_channels'][0]))
            f = glob.glob(os.path.join(d, '*eval_results.npy'))
            if not f:
                print(f'  missing eval: depth {depth} width {width} ({os.path.basename(d.rstrip("/"))})')
                continue
            e = np.load(f[0], allow_pickle=True).item()
            rows.append((depth, width, e['param_count'], e['Re1000_nearwall_val']['loss']))
    assert rows, f'no runs found for {patterns}'
    assert len({r[:2] for r in rows}) == len(rows), 'duplicate (depth, width) runs'
    return rows


parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--out', default=os.path.join(REPO, 'analysis', 'results', 'figures'))
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

for arch, (patterns, xlabel, fname) in ARCH.items():
    print(arch)
    rows = load(patterns)
    depths = sorted({r[0] for r in rows})
    colors = plt.cm.inferno(np.linspace(0.1, 0.8, len(depths)))
    fig, ax = plt.subplots(1, 2, figsize=(6, 3), sharey=True)
    for depth, color in zip(depths, colors):
        sub = sorted(r for r in rows if r[0] == depth)
        w, n, v = (np.array(c) for c in list(zip(*sub))[1:])
        for a, x in zip(ax, (w, n)):
            a.plot(x, v, 'o-', lw=0.75, ms=3, color=color, label=str(depth))
        for r in sub:
            print(f'  depth {r[0]} width {r[1]:4d} params {r[2]:9d} val loss {r[3]:.4e}')
    ax[0].set_xscale('log', base=2)
    ax[1].set_xscale('log')
    ax[0].set_yscale('log')
    ax[0].set_xlabel(xlabel)
    ax[1].set_xlabel('Number of parameters')
    ax[0].set_ylabel('Validation loss')
    for a, lab in zip(ax, ('(a)', '(b)')):
        a.legend(title=f'{arch} depth', fancybox=False, edgecolor='black', fontsize=7, title_fontsize=7).get_frame().set_linewidth(0.5)
        a.text(0.5, -0.2, lab, transform=a.transAxes, ha='center', va='top')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, fname), bbox_inches='tight')
    fig.savefig(os.path.join(args.out, fname.replace('.pdf', '.png')), bbox_inches='tight', dpi=200)
    plt.close(fig)
