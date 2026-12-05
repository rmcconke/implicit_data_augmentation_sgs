"""PDF of SGS dissipation for the Table 3 models, Clark and the filtered DNS (appendix figure).

Reads analysis/results/backscatter/backscatter.json from analysis/backscatter.py. CPU, seconds.

    uv run python analysis/figures/plot_backscatter.py [--json PATH] [--out DIR]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
                     'font.size': 9, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5})

STYLE = {  # colours as in plots/plot_sweep_results.py
    'sgsPointwiseEigenframeMLP': ('tab:orange', 'Eigenframe MLP'),
    'sgsPointwiseMLP': ('tab:red', 'MLP (augmented)'),
    'sgsESCNN': ('tab:green', 'ESCNN'),
    'sgsCNN': ('tab:blue', 'CNN (augmented)'),
}
REGIONS = {'nearwall': '(a) Near-wall', 'middle': '(b) Channel-center'}

here = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--json', default=os.path.join(here, '..', 'results', 'backscatter', 'backscatter.json'))
parser.add_argument('--out', default=os.path.join(here, '..', 'results', 'figures'))
args = parser.parse_args()

d = json.load(open(args.json))
MERGE = 4  # merge adjacent bins to smooth the tails
edges = np.array(d['bins'])[::MERGE]
x = 0.5 * (edges[1:] + edges[:-1])


def pdf(p):
    return np.array(p).reshape(-1, MERGE).mean(axis=1)


fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
for ax, (region, title) in zip(axes, REGIONS.items()):
    ax.semilogy(x, pdf(d['clark'][region]['dns']['pdf']), color='k', lw=1.25, label='Filtered DNS')
    for r in d['models'].values():
        if r['region'] == region:
            color, label = STYLE[r['model_type']]
            ax.semilogy(x, pdf(r['pred']['pdf']), color=color, lw=1.0, label=label)
    ax.semilogy(x, pdf(d['clark'][region]['pred']['pdf']), color='0.5', lw=1.0, ls='--', label='Clark model')
    ax.axvline(0, color='0.7', lw=0.5)
    ax.set_xlim(-5, 15)
    ax.set_ylim(1e-4, 2)
    ax.set_xlabel(r'$\varepsilon_{\mathrm{SGS}} / \langle \varepsilon_{\mathrm{SGS}} \rangle_{\mathrm{DNS}}$')
    ax.set_title(title, fontsize=9)
axes[0].set_ylabel('PDF')
axes[1].legend(fontsize=7, frameon=False, loc='upper right')
fig.tight_layout()
os.makedirs(args.out, exist_ok=True)
fig.savefig(os.path.join(args.out, 'dissipation_pdf.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(args.out, 'dissipation_pdf.png'), bbox_inches='tight', dpi=200)
