"""Backscatter magnitude and PDF of SGS dissipation for the Table 3 models and Clark.

For each model, on the spatiotemporal test set of its training region, computes the
mean backscatter rate <min(eps, 0)> and the PDF of eps / <eps>_DNS, for the model
and the filtered DNS. Writes analysis/results/backscatter/backscatter.json.

    uv run python analysis/backscatter.py [--device cuda:0]
"""
import argparse
import json
import os

import numpy as np
import torch
import yaml
from box import Box

import _common

BINS = np.linspace(-10, 30, 401)


def stats(eps, eps_true_mean):
    e = eps.flatten().double()
    x = (e / eps_true_mean).cpu().numpy()
    counts, _ = np.histogram(x, bins=BINS)
    return {'mean': e.mean().item(), 'backscatter_mean': e.clamp(max=0).mean().item(),
            'backscatter_fraction': (e < 0).double().mean().item(),
            'pdf': (counts / (x.size * np.diff(BINS))).tolist(),
            'fraction_outside_bins': 1 - counts.sum() / x.size}


def region_block(pred, tau, grad, G, spec):
    delta = DELTA[spec.input_prefix.split('_grad')[0]]
    t = wall_scaled(sgs_dissipation(tau, grad, G, delta), spec.input_prefix)
    p = wall_scaled(sgs_dissipation(pred, grad, G, delta), spec.input_prefix)
    true_mean = t.double().mean().item()
    st, sp = stats(t, true_mean), stats(p, true_mean)
    return {'dns': st, 'pred': sp, 'backscatter_ratio': sp['backscatter_mean'] / st['backscatter_mean']}


def load(spec):
    inputs, targets = get_test_file_lists(spec)
    return (x.to(DEVICE) for x in load_boxes(inputs, targets))


def main(batch_size=25):
    out = {'bins': BINS.tolist(), 'clark': {}, 'models': {}}
    cfg = Box(yaml.safe_load(open(REF_CONFIG)))
    with torch.inference_mode():
        for region in ('nearwall', 'middle'):
            spec = cfg.dataset.eval_datasets[f'Re1000_{region}_test']
            grad, tau, G = load(spec)
            out['clark'][region] = region_block(clark(grad), tau, grad, G, spec)
            print(f"CLARK {region}: ratio={out['clark'][region]['backscatter_ratio']:.3f}", flush=True)
            del grad, tau, G
        for run, region in RUNS:
            config = Box(yaml.safe_load(open(os.path.join(run, 'config.yaml'))))
            model = get_model(config.model).to(DEVICE)
            ck = torch.load(os.path.join(run, f'{config.barcode}_checkpoint.pt'), map_location=DEVICE)
            model.load_state_dict(ck['model'])
            model.eval()
            in_scale, tg_scale = scaling_factors(*get_tv_file_lists(config.dataset)[:2])
            spec = config.dataset.eval_datasets[f'Re1000_{region}_test']
            grad, tau, G = load(spec)
            pred = predict(model, grad / in_scale, config.pointwise, batch_size) * tg_scale
            r = region_block(pred, tau, grad, G, spec)
            r.update(region=region, model_type=config.model.model_type, train_aug_group=config.train_aug_group)
            out['models'][config.barcode] = r
            print(f"{config.model.model_type} aug={config.train_aug_group} {region}: "
                  f"bs frac={100 * r['pred']['backscatter_fraction']:.1f}% (DNS {100 * r['dns']['backscatter_fraction']:.1f}%) "
                  f"ratio={r['backscatter_ratio']:.3f}", flush=True)
            del model, grad, tau, G, pred
            torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(OUT, 'backscatter.json'), 'w'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--device', default=None)
    args = parser.parse_args()

    OUT = _common.results_dir('backscatter')
    os.makedirs(OUT, exist_ok=True)
    _common.setup()
    from analyze_dissipation import load_boxes, scaling_factors, predict, DELTA
    from clark_metrics import clark
    from data import get_test_file_lists, get_tv_file_lists
    from dissipation import sgs_dissipation, wall_scaled
    from models import get_model

    DEVICE = args.device or _common.default_device()
    REF_CONFIG = os.path.join(_common.one(_common.TABLE3_NEARWALL['ESCNN']), 'config.yaml')
    RUNS = ([(_common.one(p), 'nearwall') for p in _common.TABLE3_NEARWALL.values()]
            + [(_common.one(p), 'middle') for p in _common.TABLE3_MIDDLE.values()])
    assert len(RUNS) == 8, RUNS
    main()
