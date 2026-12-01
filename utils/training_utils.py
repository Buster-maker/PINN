import os
import pdb
from functools import partial

import jax
import jax.numpy as jnp
import optax
import scipy.io
from networks.physics_informed_neural_networks import *
from utils.vorticity import (velocity_to_vorticity_fwd,
                             velocity_to_vorticity_rev)


def setup_networks(args, key):
    # build network
    dim = args.equation[-2:] # 3d

    # helper: safely read optional args
    def _get(name, default):
        v = getattr(args, name, default)
        try:
            if isinstance(v, int) and v == -1:
                return default
        except Exception:
            pass
        return v

    if args.model == 'pinn':
        feat_sizes = tuple([args.features for _ in range(args.n_layers - 1)] + [args.out_dim])
        if dim == '2d':
            model = PINN2d(feat_sizes)
        elif dim == '3d':
            model = PINN3d(feat_sizes, args.out_dim, args.pos_enc)
        elif dim == '4d':
            model = PINN4d(feat_sizes)
        else:
            raise NotImplementedError

    elif args.model in ('spinn', 'copinn'):
        feat_sizes = tuple([args.features for _ in range(args.n_layers)])
        if dim == '2d':
            model = SPINN2d(feat_sizes, args.r, args.mlp)
        elif dim == '3d':
            model = SPINN3d(feat_sizes, args.r, args.out_dim, args.pos_enc, args.mlp)
        elif dim == '4d':
            model = SPINN4d(feat_sizes, args.r, args.out_dim, args.mlp)
        else:
            raise NotImplementedError

    elif args.model == 'tucker':
        # Tucker ranks (defaults chosen to avoid core explosion)
        # Use args.tucker_r1..r4 if provided (>0), else derive from args.r
        r_base = int(args.r)
        r1 = int(_get('tucker_r1', max(4, r_base // 4)))
        r2 = int(_get('tucker_r2', max(8, r_base // 2)))
        r3 = int(_get('tucker_r3', max(8, r_base // 2)))
        r4 = int(_get('tucker_r4', max(8, r_base // 2)))

        feat_sizes = tuple([args.features for _ in range(args.n_layers)])
        if dim == '2d':
            # no dedicated Tucker2d here: fall back to CP SPINN2d
            model = SPINN2d(feat_sizes, args.r, args.mlp)
        elif dim == '3d': 
            model = TuckerSPINN3d(feat_sizes, r1, r2, r3, args.out_dim, args.pos_enc, args.mlp)
        elif dim == '4d':
            model = TuckerSPINN4d(feat_sizes, r1, r2, r3, r4, args.out_dim,args.pos_enc, args.mlp)
        else:
            raise NotImplementedError

    elif args.model == 'tt':
        # TT basis sizes: use args.r on each axis by default
        n_base = int(args.r)
        n1 = int(_get('tt_n1', n_base))
        n2 = int(_get('tt_n2', n_base))
        n3 = int(_get('tt_n3', n_base))
        n4 = int(_get('tt_n4', n_base))
        # TT ranks (defaults)
        tt_r1 = int(_get('tt_r1', max(8, n_base // 2)))
        tt_r2 = int(_get('tt_r2', max(8, n_base // 2)))
        tt_r3 = int(_get('tt_r3', max(8, n_base // 2)))

        feat_sizes = tuple([args.features for _ in range(args.n_layers)])
        if dim == '2d':
            model = SPINN2d(feat_sizes, args.r, args.mlp)
        elif dim == '3d':
            model = TTSPINN3d(feat_sizes, n1, n2, n3, tt_r1, tt_r2, args.out_dim, args.pos_enc, args.mlp)
        elif dim == '4d':
            model = TTSPINN4d(feat_sizes, n1, n2, n3, n4, tt_r1, tt_r2, tt_r3, args.out_dim, args.mlp)
        else:
            raise NotImplementedError

    else:
        raise NotImplementedError

    # initialize params (dummy inputs)
    if dim == '2d':
        params = model.init(key, jnp.ones((args.nc, 1)), jnp.ones((args.nc, 1)))
    elif dim == '3d':
        if args.equation == 'navier_stokes3d':
            params = model.init(key, jnp.ones((args.nt, 1)), jnp.ones((args.nxy, 1)), jnp.ones((args.nxy, 1)))
        else:
            params = model.init(key, jnp.ones((args.nc, 1)), jnp.ones((args.nc, 1)), jnp.ones((args.nc, 1)))
    elif dim == '4d':
        params = model.init(key,
                            jnp.ones((args.nc, 1)),
                            jnp.ones((args.nc, 1)),
                            jnp.ones((args.nc, 1)),
                            jnp.ones((args.nc, 1)))
    else:
        raise NotImplementedError

    return jax.jit(model.apply), params


def name_model(args):
    # base
    name = [
        f'nl{args.n_layers}',
        f'fs{args.features}',
        f'lr{args.lr}',
        f's{args.seed}',
    ]

    # data size
    if args.equation != 'navier_stokes3d':
        name.insert(0, f'nc{args.nc}')
    else:
        name.insert(0, f'nxy{args.nxy}')
        name.insert(0, f'nt{args.nt}')

    # model-specific ranks
    if args.model in ('spinn', 'copinn'):
        name.append(f'r{args.r}')
    elif args.model == 'tucker':
        r1 = getattr(args, 'tucker_r1', None)
        r2 = getattr(args, 'tucker_r2', None)
        r3 = getattr(args, 'tucker_r3', None)
        r4 = getattr(args, 'tucker_r4', None)
        # if not explicitly provided, still record derived defaults via args.r
        name.append(f'tucker_r{r1}_{r2}_{r3}_{r4}')
        name.append(f'base{args.r}')
    elif args.model == 'tt':
        tt_r1 = getattr(args, 'tt_r1', None)
        tt_r2 = getattr(args, 'tt_r2', None)
        tt_r3 = getattr(args, 'tt_r3', None)
        name.append(f'tt_base{args.r}')
        name.append(f'tt_r{tt_r1}_{tt_r2}_{tt_r3}')

    # equation-specific identifiers (keep original)
    if args.equation == 'navier_stokes3d':
        name.append(f'on{args.offset_num}')
        name.append(f'oi{args.offset_iter}')
        name.append(f'lc{args.lbda_c}')
        name.append(f'lic{args.lbda_ic}')
    if args.equation == 'navier_stokes4d':
        name.append(f'lc{args.lbda_c}')
        name.append(f'li{args.lbda_ic}')
    if args.equation == 'helmholtz3d':
        name.append(f'a{args.a1}{args.a2}{args.a3}')
    if args.equation == 'klein_gordon3d':
        name.append(f'k{args.k}')

    # mlp type (if present)
    if hasattr(args, 'mlp'):
        name.append(f'{args.mlp}')

    return '_'.join(name)


def save_config(args, result_dir):
    with open(os.path.join(result_dir, 'configs.txt'), 'w') as f:
        for arg in vars(args):
            f.write(f'{arg}: {getattr(args, arg)}\n')


# single update function
@partial(jax.jit, static_argnums=(0,))
def update_model(optim, gradient, params, state):
    updates, state = optim.update(gradient, state)
    params = optax.apply_updates(params, updates)
    return params, state


# save next initial condition for time-marching
def save_next_IC(root_dir, name, apply_fn, params, test_data, step_idx, e):
    os.makedirs(os.path.join(root_dir, name, 'IC_pred'), exist_ok=True)

    w_pred = velocity_to_vorticity_fwd(apply_fn, params, jnp.expand_dims(test_data[0][-1], axis=1), test_data[1], test_data[2])
    w_pred = w_pred.reshape(-1, test_data[1].shape[0], test_data[2].shape[0])[0]
    u0_pred, v0_pred = apply_fn(params, jnp.expand_dims(test_data[0][-1], axis=1), test_data[1], test_data[2])
    u0_pred, v0_pred = jnp.squeeze(u0_pred), jnp.squeeze(v0_pred)
    
    scipy.io.savemat(os.path.join(root_dir, name, f'IC_pred/w0_{step_idx+1}.mat'), mdict={'w0': w_pred, 'u0': u0_pred, 'v0': v0_pred, 't': jnp.expand_dims(test_data[0][-1], axis=1)})