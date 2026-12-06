"""Evaluate Diffusion3D checkpoint: print only RL2 and RMSE on success.
Only load trusted params.npy files (NumPy object checkpoints use pickle).
"""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from flax.core import unfreeze
from flax.traverse_util import flatten_dict
from utils.training_utils import setup_networks
from utils.data_generators import generate_test_data
from utils.eval_functions import setup_eval_function


def read_config(path):
    result = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        key, sep, value = line.partition(':')
        if sep:
            try:
                result[key.strip()] = ast.literal_eval(value.strip())
            except (ValueError, SyntaxError):
                result[key.strip()] = value.strip()
    return SimpleNamespace(**result)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--data-dir', type=Path, help='Override the saved diffusion reference data directory.')
    cli = parser.parse_args()
    weights = cli.weights.resolve()
    cfg = (cli.config or weights.parent / 'configs.txt').resolve()
    args = read_config(cfg)
    if args.equation != 'diffusion3d':
        raise ValueError('This diagnostic is for Diffusion3D only.')
    if args.model not in ('tucker', 'spinn', 'copinn', 'tt'):
        raise ValueError('Expected a factorized model.')
    # Identical key, nc and setup call to diffusion3d.py; no nc=1 override.
    key = jax.random.PRNGKey(args.seed)
    key, subkey = jax.random.split(key, 2)
    raw_apply_fn, initial = setup_networks(args, subkey)

    # Restore the original serialized object without altering container type.
    params = np.load(weights, allow_pickle=True).item()
    expected = flatten_dict(unfreeze(initial))
    actual = flatten_dict(unfreeze(params))
    if expected.keys() != actual.keys():
        raise ValueError(f'Parameter names differ: missing={expected.keys()-actual.keys()}, extra={actual.keys()-expected.keys()}')
    mismatches = [(k, expected[k].shape, actual[k].shape) for k in expected if expected[k].shape != actual[k].shape]
    if mismatches:
        raise ValueError(f'Parameter shapes differ: {mismatches}')
    # Keep validation silent unless the checkpoint is invalid.
    count = sum(np.asarray(v).size for v in actual.values())
    if hasattr(args, 'total_params') and count != args.total_params:
        raise ValueError(f'Saved total_params={args.total_params} differs from loaded count={count}')
    bad = ['/'.join(k) for k, v in actual.items() if not np.isfinite(np.asarray(v)).all()]
    if bad:
        raise ValueError(f'Nonfinite parameter leaves: {bad}')

    # Exactly the output selection used during original training.
    def apply_fn(params, t, x, y):
        pred = raw_apply_fn(params, t, x, y)
        if isinstance(pred, (tuple, list)):
            return pred[0]
        return pred

    if cli.data_dir is not None:
        args.data_dir = str(cli.data_dir.resolve())
    data_dir = Path(args.data_dir)
    if not (data_dir / 'heat_gaussian_0.00.npy').is_file():
        raise FileNotFoundError(f'Diffusion reference data not found in {data_dir}. Use --data-dir.')
    test_data = generate_test_data(args, str(weights.parent))
    eval_fn = setup_eval_function(args.model, args.equation)
    u_gt = test_data[-1]
    pred = apply_fn(params, *test_data[:-1])
    if pred.shape != u_gt.shape:
        raise ValueError(f'Prediction shape {pred.shape} != target {u_gt.shape}')
    rl2, rmse = eval_fn(apply_fn, params, *test_data)
    if not (np.isfinite(float(rl2)) and np.isfinite(float(rmse))):
        raise ValueError('Nonfinite evaluation metrics.')
    print(f'RL2  = {float(rl2):.10e}\nRMSE = {float(rmse):.10e}', flush=True)


if __name__ == '__main__':
    main()
