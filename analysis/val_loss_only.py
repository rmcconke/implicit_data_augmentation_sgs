"""Near-wall validation loss and parameter count only, the same way as src/eval_model.py
(which also runs the slow equivariance and timing steps). Writes {barcode}_eval_results.npy
with just these keys, and refuses to overwrite a full one. GPU, minutes.

    cd src && PYTHONPATH=. uv run python ../analysis/val_loss_only.py RUN_DIR
"""
import os
import sys

import numpy as np
import torch

from data import get_tv_file_lists, get_test_file_lists, NumpyTimeSeriesDataset
from deviatoric import invariant_criterion
from eval_model import _load_config_label
from models import get_model
import torch.nn.functional as F

run = sys.argv[1]
config = _load_config_label(run)
out = os.path.join(run, f'{config.barcode}_eval_results.npy')
assert not os.path.exists(out), out
assert config.loss_type == 'L2' and config.task_type == 'sgs'
model = get_model(config.model).to('cuda')
model.load_state_dict(torch.load(os.path.join(run, f'{config.barcode}_checkpoint.pt'), map_location='cuda')['model'])
model.eval()
criterion = invariant_criterion(F.mse_loss)
ti, tt, _, _ = get_tv_file_lists(config.dataset)
train = NumpyTimeSeriesDataset(input_file_list=ti, target_file_list=tt, scaling_factors=None,
                               augmentation_group=config.train_aug_group, pointwise=config.pointwise,
                               precompute_eigenframe_inputs=False, device='cuda')
scale = train.get_scaling_factors()
vi, vt = get_test_file_lists(config.dataset.eval_datasets['Re1000_nearwall_val'])
val = NumpyTimeSeriesDataset(input_file_list=vi, target_file_list=vt, scaling_factors=scale,
                             augmentation_group=config.test_aug_group, pointwise=config.pointwise,
                             precompute_eigenframe_inputs=False, device='cuda')
inputs, targets = val.get_all_data()
total = 0.0
with torch.inference_mode():
    for i in range(0, inputs.shape[0], config.eval_batch_size):
        x, y = inputs[i:i + config.eval_batch_size], targets[i:i + config.eval_batch_size]
        m = scale['target_mean_magnitude']
        total += criterion(model(x) * m, y * m).item() * x.shape[0]
res = {'Re1000_nearwall_val': {'loss': total / inputs.shape[0]},
       'param_count': sum(p.numel() for p in model.parameters() if p.requires_grad)}
print(res)
np.save(out, res)
