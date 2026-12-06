import pdb
from typing import Sequence

import jax.numpy as jnp
from flax import linen as nn

def _navier_stokes4d_exact_w(t, x, y, z, nu):
    # analytic form of vortcity
    w_x = -3*jnp.exp(-9*nu*t)*jnp.sin(2*x)*jnp.cos(2*y)*jnp.cos(z)
    w_y = 6*jnp.exp(-9*nu*t)*jnp.cos(2*x)*jnp.sin(2*y)*jnp.cos(z)
    w_z = -6*jnp.exp(-9*nu*t)*jnp.cos(2*x)*jnp.cos(2*y)*jnp.sin(z)
    return w_x, w_y, w_z

def _navier_stokes4d_exact_u(t, x, y, z, nu=0.05):
    # analytic form of velocity
    u_x = 2*jnp.exp(-9*nu*t)*jnp.cos(2*x)*jnp.sin(2*y)*jnp.sin(z)
    u_y = -1*jnp.exp(-9*nu*t)*jnp.sin(2*x)*jnp.cos(2*y)*jnp.sin(z)
    u_z = -2*jnp.exp(-9*nu*t)*jnp.sin(2*x)*jnp.sin(2*y)*jnp.cos(z)
    return u_x, u_y, u_z


class NS_exact(nn.Module):
    @nn.compact
    def __call__(self, t, x, y, z):
        # pdb.set_trace()
        if jnp.ndim(t) > 1:
            t = jnp.squeeze(t, axis=1)
        if jnp.ndim(x) > 1:
            x = jnp.squeeze(x, axis=1)
        if jnp.ndim(y) > 1:
            y = jnp.squeeze(y, axis=1)
        if jnp.ndim(z) > 1:
            z = jnp.squeeze(z, axis=1)
        t, x, y, z = jnp.meshgrid(t, x, y, z, indexing='ij')
        u_x, u_y, u_z = _navier_stokes4d_exact_u(t, x, y, z)
        # pdb.set_trace()
        return u_x, u_y, u_z



class PINN2d(nn.Module):
    features: Sequence[int]

    @nn.compact
    def __call__(self, x, y):
        X = jnp.concatenate([x, y], axis=1)
        init = nn.initializers.glorot_normal()
        for fs in self.features[:-1]:
            X = nn.Dense(fs, kernel_init=init)(X)
            X = nn.activation.tanh(X)
        X = nn.Dense(self.features[-1], kernel_init=init)(X)
        return X
    

class PINN3d(nn.Module):
    features: Sequence[int]
    out_dim: int
    pos_enc: int

    @nn.compact
    def __call__(self, x, y, z):
        if self.pos_enc != 0:
            # freq = jnp.array([[2**k for k in range(int(-(self.pos_enc-1)/2), int((self.pos_enc+1)/2))]]) * jnp.pi
            freq = jnp.array([[2**k for k in range(int(-(self.pos_enc-1)/2), int((self.pos_enc+1)/2))]])
            x = jnp.concatenate((jnp.sin(x@freq), jnp.cos(x@freq)), 1)
            y = jnp.concatenate((jnp.sin(y@freq), jnp.cos(y@freq)), 1)
            z = jnp.concatenate((jnp.sin(z@freq), jnp.cos(z@freq)), 1)
        X = jnp.concatenate([x, y, z], axis=1)
        
        init = nn.initializers.glorot_normal()
        for fs in self.features[:-1]:
            X = nn.Dense(fs, kernel_init=init)(X)
            X = nn.activation.tanh(X)
        X = nn.Dense(self.features[-1], kernel_init=init)(X)

        return X


class PINN4d(nn.Module):
    features: Sequence[int]

    @nn.compact
    def __call__(self, t, x, y, z):
        X = jnp.concatenate([t, x, y, z], axis=1)
        init = nn.initializers.glorot_normal()
        for fs in self.features[:-1]:
            X = nn.Dense(fs, kernel_init=init)(X)
            X = nn.activation.tanh(X)
        X = nn.Dense(self.features[-1], kernel_init=init)(X)
        return X


class SPINN2d(nn.Module):
    features: Sequence[int]
    r: int
    mlp: str

    @nn.compact
    def __call__(self, x, y):
        inputs, outputs = [x, y], []
        init = nn.initializers.glorot_normal()
        if self.mlp == 'mlp':
            for X in inputs:
                for fs in self.features[:-1]:
                    X = nn.Dense(fs, kernel_init=init)(X)
                    X = nn.activation.tanh(X)
                X = nn.Dense(self.r, kernel_init=init)(X)
                outputs += [X]
        else:
            for X in inputs:
                U = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                V = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                H = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                for fs in self.features[:-1]:
                    Z = nn.Dense(fs, kernel_init=init)(H)
                    Z = nn.activation.tanh(Z)
                    H = (jnp.ones_like(Z)-Z)*U + Z*V
                H = nn.Dense(self.r, kernel_init=init)(H)
                outputs += [H]

        return jnp.dot(outputs[0], outputs[-1].T)


class SPINN3d(nn.Module):
    features: Sequence[int]
    r: int
    out_dim: int
    pos_enc: int
    mlp: str

    @nn.compact
    def __call__(self, x, y, z):
        '''
        inputs: input factorized coordinates
        outputs: feature output of each body network
        xy: intermediate tensor for feature merge btw. x and y axis
        pred: final model prediction (e.g. for 2d output, pred=[u, v])
        '''
        if self.pos_enc != 0:
            # positional encoding only to spatial coordinates
            freq = jnp.expand_dims(jnp.arange(1, self.pos_enc+1, 1), 0)
            y = jnp.concatenate((jnp.ones((y.shape[0], 1)), jnp.sin(y@freq), jnp.cos(y@freq)), 1)
            z = jnp.concatenate((jnp.ones((z.shape[0], 1)), jnp.sin(z@freq), jnp.cos(z@freq)), 1)

            # causal PINN version (also on time axis)
            #  freq_x = jnp.expand_dims(jnp.power(10.0, jnp.arange(0, 3)), 0)
            # x = x@freq_x
            
        inputs, outputs, xy, pred = [x, y, z], [], [], []
        init = nn.initializers.glorot_normal()

        if self.mlp == 'mlp':
            for X in inputs:
                for fs in self.features[:-1]:
                    X = nn.Dense(fs, kernel_init=init)(X)
                    X = nn.activation.tanh(X)
                X = nn.Dense(self.r*self.out_dim, kernel_init=init)(X)
                outputs += [jnp.transpose(X, (1, 0))]

        elif self.mlp == 'modified_mlp':
            for X in inputs:
                U = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                V = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                H = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                for fs in self.features[:-1]:
                    Z = nn.Dense(fs, kernel_init=init)(H)
                    Z = nn.activation.tanh(Z)
                    H = (jnp.ones_like(Z)-Z)*U + Z*V
                H = nn.Dense(self.r*self.out_dim, kernel_init=init)(H)
                outputs += [jnp.transpose(H, (1, 0))]
        
        for i in range(self.out_dim):
            xy += [jnp.einsum('fx, fy->fxy', outputs[0][self.r*i:self.r*(i+1)], outputs[1][self.r*i:self.r*(i+1)])]
            pred += [jnp.einsum('fxy, fz->xyz', xy[i], outputs[-1][self.r*i:self.r*(i+1)])]

        if len(pred) == 1:
            # 1-dimensional output
            return pred[0]
        else:
            # n-dimensional output
            return pred


class SPINN4d(nn.Module):
    features: Sequence[int]
    r: int
    out_dim: int
    mlp: str

    @nn.compact
    def __call__(self, t, x, y, z):
        inputs, outputs, tx, txy, pred = [t, x, y, z], [], [], [], []
        # inputs, outputs = [t, x, y, z], []
        init = nn.initializers.glorot_normal()
        for X in inputs:
            for fs in self.features[:-1]:
                X = nn.Dense(fs, kernel_init=init)(X)
                X = nn.activation.tanh(X)
            X = nn.Dense(self.r*self.out_dim, kernel_init=init)(X)
            outputs += [jnp.transpose(X, (1, 0))]

        for i in range(self.out_dim):
            tx += [jnp.einsum('ft, fx->ftx', 
            outputs[0][self.r*i:self.r*(i+1)], 
            outputs[1][self.r*i:self.r*(i+1)])]

            txy += [jnp.einsum('ftx, fy->ftxy', 
            tx[i], 
            outputs[2][self.r*i:self.r*(i+1)])]

            pred += [jnp.einsum('ftxy, fz->txyz', 
            txy[i], 
            outputs[3][self.r*i:self.r*(i+1)])]


        if len(pred) == 1:
            # 1-dimensional output
            return pred[0]
        else:
            # n-dimensional output
            return pred



# ===================== Tucker / TT decomposed SPINNs ===================== #
# from typing import Sequence
# import jax
# import jax.numpy as jnp
# from flax import linen as nn


# class FourierFeatures(nn.Module):
#     """Random Fourier Features for coordinate encoding."""
#     in_dim: int
#     out_dim: int
#     scale: float = 10.0
#     trainable: bool = False

#     @nn.compact
#     def __call__(self, X):
#         assert self.out_dim % 2 == 0, "out_dim must be even."
#         half_dim = self.out_dim // 2

#         init = jax.nn.initializers.normal(stddev=self.scale)

#         if self.trainable:
#             B = self.param("fourier_basis", init, (self.in_dim, half_dim))
#         else:
#             B = self.variable(
#                 "constants",
#                 "fourier_basis",
#                 lambda: init(jax.random.PRNGKey(0), (self.in_dim, half_dim))
#             ).value

#         X_proj = 2.0 * jnp.pi * (X @ B)   # (N, half_dim)
#         return jnp.concatenate([jnp.sin(X_proj), jnp.cos(X_proj)], axis=-1)


# class TuckerSPINN3d(nn.Module):
#     """Tucker-SPINN with optional Fourier feature encoding on each axis."""
#     features: Sequence[int]
#     r1: int
#     r2: int
#     r3: int
#     out_dim: int
#     pos_enc: int = 0
#     mlp: str = "mlp"

#     # Fourier feature parameters
#     use_fourier: bool = True
#     fourier_dim: int = 64          # must be even
#     fourier_scale: float = 10.0
#     fourier_trainable: bool = False

#     @nn.compact
#     def __call__(self, x, y, z):
#         """
#         x: (Nx, 1)
#         y: (Ny, 1)
#         z: (Nz, 1)
#         """

#         # -----------------------------
#         # Optional original positional encoding
#         # -----------------------------
#         if self.pos_enc != 0:
#             freq = jnp.arange(1, self.pos_enc + 1, dtype=x.dtype)[None, :]  # (1, pos_enc)

#             x = jnp.concatenate(
#                 [jnp.ones((x.shape[0], 1), dtype=x.dtype),
#                  jnp.sin(x @ freq),
#                  jnp.cos(x @ freq)],
#                 axis=1
#             )
#             y = jnp.concatenate(
#                 [jnp.ones((y.shape[0], 1), dtype=y.dtype),
#                  jnp.sin(y @ freq),
#                  jnp.cos(y @ freq)],
#                 axis=1
#             )
#             z = jnp.concatenate(
#                 [jnp.ones((z.shape[0], 1), dtype=z.dtype),
#                  jnp.sin(z @ freq),
#                  jnp.cos(z @ freq)],
#                 axis=1
#             )

#         init = nn.initializers.glorot_normal()

#         def axis_net(X, r_axis, axis_name: str):
#             """
#             X: (N, input_dim)
#             return: (r_axis*out_dim, N)
#             """
#             H = X

#             # -----------------------------
#             # Optional Fourier feature encoding
#             # -----------------------------
#             if self.use_fourier:
#                 H = FourierFeatures(
#                     in_dim=H.shape[-1],
#                     out_dim=self.fourier_dim,
#                     scale=self.fourier_scale,
#                     trainable=self.fourier_trainable,
#                     name=f"{axis_name}_fourier"
#                 )(H)

#             # -----------------------------
#             # MLP backbone
#             # -----------------------------
#             if self.mlp == 'mlp':
#                 for i, fs in enumerate(self.features[:-1]):
#                     H = nn.Dense(fs, kernel_init=init, name=f"{axis_name}_dense_{i}")(H)
#                     H = jnp.tanh(H)

#                 H = nn.Dense(
#                     r_axis * self.out_dim,
#                     kernel_init=init,
#                     name=f"{axis_name}_out"
#                 )(H)

#             else:
#                 # modified gated MLP branch
#                 U = jnp.tanh(nn.Dense(self.features[0], kernel_init=init, name=f"{axis_name}_U")(H))
#                 V = jnp.tanh(nn.Dense(self.features[0], kernel_init=init, name=f"{axis_name}_V")(H))
#                 H = jnp.tanh(nn.Dense(self.features[0], kernel_init=init, name=f"{axis_name}_H0")(H))

#                 for i, fs in enumerate(self.features[:-1]):
#                     Z = nn.Dense(fs, kernel_init=init, name=f"{axis_name}_Z_{i}")(H)
#                     Z = jnp.tanh(Z)
#                     H = (jnp.ones_like(Z) - Z) * U + Z * V

#                 H = nn.Dense(
#                     r_axis * self.out_dim,
#                     kernel_init=init,
#                     name=f"{axis_name}_out"
#                 )(H)

#             return jnp.transpose(H, (1, 0))   # (r_axis*out_dim, N)

#         # axis factors
#         A = axis_net(x, self.r1, "x")   # (r1*out_dim, Nx)
#         B = axis_net(y, self.r2, "y")   # (r2*out_dim, Ny)
#         C = axis_net(z, self.r3, "z")   # (r3*out_dim, Nz)

#         # Tucker core: (out_dim, r1, r2, r3)
#         core = self.param(
#             "core",
#             nn.initializers.normal(stddev=1e-2),
#             (self.out_dim, self.r1, self.r2, self.r3)
#         )

#         preds = []
#         for i in range(self.out_dim):
#             Ai = A[self.r1 * i:self.r1 * (i + 1)]   # (r1, Nx)
#             Bi = B[self.r2 * i:self.r2 * (i + 1)]   # (r2, Ny)
#             Ci = C[self.r3 * i:self.r3 * (i + 1)]   # (r3, Nz)
#             Gi = core[i]                            # (r1, r2, r3)

#             # ui shape: (Nx, Ny, Nz)
#             ui = jnp.einsum("ax,by,cz,abc->xyz", Ai, Bi, Ci, Gi)
#             preds.append(ui)

#         return preds[0] if len(preds) == 1 else preds


from flax import linen as nn
import jax.numpy as jnp


class FourierFFN(nn.Module):
    """
    FFM-inspired Fourier fusion block for 2D input (N, d).

    Structure (adapted from your figure):
        x -> Dense -> spatial branch s
                    -> FFT(s) -> frequency branch
        fuse: s + freq
        ifft -> back to spatial domain
        output: (1-alpha) * s + alpha * ifft_feat
    """
    features: int

    @nn.compact
    def __call__(self, x):
        # x: (N, d)

        # replace 1x1 DW by Dense
        s = nn.Dense(self.features, name="fc_proj")(x)   # spatial branch, real

        # FFT along sequence dimension
        f = jnp.fft.fft(s, axis=0)   # complex, shape (N, features)

        # process frequency branch
        # Since Dense does not naturally handle complex weights in a stable/simple way,
        # process real and imag parts separately
        f_real = nn.Dense(self.features, name="freq_real")(jnp.real(f))
        f_imag = nn.Dense(self.features, name="freq_imag")(jnp.imag(f))
        f_processed = f_real + 1j * f_imag

        # fuse frequency branch with spatial branch (convert s to complex)
        fused = f_processed + s.astype(f_processed.dtype)

        # IFFT back to spatial domain
        ifft_feat = jnp.fft.ifft(fused, axis=0)
        ifft_feat = jnp.real(ifft_feat)   # final real-valued feature

        # learnable fusion scalar alpha
        alpha_logit = self.param(
            "alpha_logit",
            nn.initializers.zeros,
            (1,)
        )
        alpha = nn.sigmoid(alpha_logit)[0]

        out = (1.0 - alpha) * s + alpha * ifft_feat
        return out
class TinyAttn(nn.Module):
    features: int
    attn_features: int

    @nn.compact
    def __call__(self, x):
        # x: (N, d)
        out = FourierFFN(features=self.features, name="fourier_ffm")(x)
        qkv = nn.Dense(self.attn_features * 3)(out)   # (N, 3*attn_features)
        q, k, v = jnp.split(qkv, 3, axis=-1)        # each: (N, attn_features)

        # attention along sequence dimension N
        w = jnp.einsum("nd,md->nm", q, k)           # (N, N)
        a = nn.softmax(w * (self.attn_features ** -0.5), axis=-1)
        out = jnp.einsum("nm,md->nd", a, v)         # (N, attn_features)
        out = nn.Dense(self.features, name="attn_proj")(out)
        # Fourier fusion module
        return out         # (N, features)
    
class TuckerSPINN3d(nn.Module):
    """Tucker decomposition version for 3 inputs (generic axes).

    u ≈ sum_{a,b,c} G_{a b c} A_a(axis1) B_b(axis2) C_c(axis3)
    """
    features: Sequence[int]
    r1: int
    r2: int
    r3: int
    out_dim: int
    pos_enc: int
    mlp: str

    @nn.compact
    def __call__(self, x, y, z):
        # optional positional encoding (same style as PINN3d; kept simple & symmetric)
        if self.pos_enc != 0:
            freq = jnp.expand_dims(jnp.arange(1, self.pos_enc + 1, 1), 0)
            x = jnp.concatenate((jnp.ones((x.shape[0], 1)), jnp.sin(x @ freq), jnp.cos(x @ freq)), 1)
            y = jnp.concatenate((jnp.ones((y.shape[0], 1)), jnp.sin(y @ freq), jnp.cos(y @ freq)), 1)
            z = jnp.concatenate((jnp.ones((z.shape[0], 1)), jnp.sin(z @ freq), jnp.cos(z @ freq)), 1)

        init = nn.initializers.glorot_normal()

        def axis_net(X, r_axis):
            if self.mlp == 'mlp':
                H = X
                for fs in self.features[:-1]:
                    H = nn.Dense(fs, kernel_init=init)(H)
                    H = nn.activation.tanh(H)
                H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)   # (N, r_axis*out_dim)
            else:
                
                attn = nn.activation.tanh(TinyAttn(features=X.shape[-1],attn_features=max(X.shape[-1] // 4, 8))(X))
                X_attn = X + attn
                U = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X_attn))
                V = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X_attn))
                H = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X_attn))
                for fs in self.features[:-1]:
                    Z = nn.Dense(fs, kernel_init=init)(H)
                    Z = nn.activation.tanh(Z)
                    H = (jnp.ones_like(Z) - Z) * U + Z * V
                H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)
            return jnp.transpose(H, (1, 0))  # (r_axis*out_dim, N)

        A = axis_net(x, self.r1)  # (r1*out_dim, Nx)
        B = axis_net(y, self.r2)  # (r2*out_dim, Ny)
        C = axis_net(z, self.r3)  # (r3*out_dim, Nz)

        # core: (out_dim, r1, r2, r3)
        core = self.param("core", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.r1, self.r2, self.r3))

        preds = []
        for i in range(self.out_dim):
            Ai = A[self.r1 * i:self.r1 * (i + 1)]  # (r1, Nx)
            Bi = B[self.r2 * i:self.r2 * (i + 1)]  # (r2, Ny)
            Ci = C[self.r3 * i:self.r3 * (i + 1)]  # (r3, Nz)
            Gi = core[i]                           # (r1, r2, r3)
            # -> (Nx, Ny, Nz)
            ui = jnp.einsum("ax,by,cz,abc->xyz", Ai, Bi, Ci, Gi)
            preds.append(ui)
        return preds[0] if len(preds) == 1 else preds

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Sequence


# class TuckerSPINN4d_FF(nn.Module):
#     """Tucker decomposition + Fourier features for 4 inputs.

#     u ≈ sum_{a,b,c,d} G_{a b c d} A_a(t) B_b(x) C_c(y) D_d(z)

#     Fourier feature mapping is applied before each axis_net.
#     """
#     features: Sequence[int]
#     r1: int
#     r2: int
#     r3: int
#     r4: int
#     out_dim: int
#     mlp: str = "mlp"

#     # Fourier feature settings
#     use_fourier: bool = True
#     fourier_dim: int = 32         # number of frequencies per axis
#     fourier_scale: float = 10.0   # sigma / scale of random Fourier matrix
#     trainable_fourier: bool = False  # whether B is trainable

#     @nn.compact
#     def __call__(self, t, x, y, z):
#         init = nn.initializers.glorot_normal()

#         def fourier_features(X, name):
#             """
#             X: (N, in_dim) or (N,)
#             return: (N, 2 * fourier_dim)
#             """
#             if X.ndim == 1:
#                 X_in = X[:, None]
#             else:
#                 X_in = X

#             in_dim = X_in.shape[-1]

#             if self.trainable_fourier:
#                 B = self.param(
#                     f"{name}_fourier_B",
#                     nn.initializers.normal(stddev=self.fourier_scale),
#                     (in_dim, self.fourier_dim)
#                 )
#             else:
#                 B = self.variable(
#                     "constants",
#                     f"{name}_fourier_B",
#                     lambda: jax.random.normal(
#                         self.make_rng("params"), (in_dim, self.fourier_dim)
#                     ) * self.fourier_scale
#                 ).value

#             proj = 2.0 * jnp.pi * (X_in @ B)   # (N, fourier_dim)
#             return jnp.concatenate([jnp.sin(proj), jnp.cos(proj)], axis=-1)

#         def axis_net(X, r_axis, name):
#             # Step 1: Fourier embedding
#             if self.use_fourier:
#                 H = fourier_features(X, name)
#             else:
#                 H = X[:, None] if X.ndim == 1 else X

#             # Step 2: MLP / modified MLP
#             if self.mlp == 'mlp':
#                 for fs in self.features[:-1]:
#                     H = nn.Dense(fs, kernel_init=init)(H)
#                     H = jnp.tanh(H)
#                 H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)
#             else:
#                 U = jnp.tanh(nn.Dense(self.features[0], kernel_init=init)(H))
#                 V = jnp.tanh(nn.Dense(self.features[0], kernel_init=init)(H))
#                 H = jnp.tanh(nn.Dense(self.features[0], kernel_init=init)(H))
#                 for fs in self.features[:-1]:
#                     Z = nn.Dense(fs, kernel_init=init)(H)
#                     Z = jnp.tanh(Z)
#                     H = (jnp.ones_like(Z) - Z) * U + Z * V
#                 H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)

#             return jnp.transpose(H, (1, 0))  # (r_axis*out_dim, N)

#         # factor matrices
#         A = axis_net(t, self.r1, "t")  # (r1*out_dim, Nt)
#         B = axis_net(x, self.r2, "x")  # (r2*out_dim, Nx)
#         C = axis_net(y, self.r3, "y")  # (r3*out_dim, Ny)
#         D = axis_net(z, self.r4, "z")  # (r4*out_dim, Nz)

#         # Tucker core
#         core = self.param(
#             "core",
#             nn.initializers.normal(stddev=1e-2),
#             (self.out_dim, self.r1, self.r2, self.r3, self.r4)
#         )

#         preds = []
#         for i in range(self.out_dim):
#             Ai = A[self.r1 * i:self.r1 * (i + 1)]  # (r1, Nt)
#             Bi = B[self.r2 * i:self.r2 * (i + 1)]  # (r2, Nx)
#             Ci = C[self.r3 * i:self.r3 * (i + 1)]  # (r3, Ny)
#             Di = D[self.r4 * i:self.r4 * (i + 1)]  # (r4, Nz)
#             Gi = core[i]                           # (r1, r2, r3, r4)

#             ui = jnp.einsum("at,bx,cy,dz,abcd->txyz", Ai, Bi, Ci, Di, Gi)
#             preds.append(ui)

#         return preds[0] if len(preds) == 1 else preds

# class TuckerSPINN4d(nn.Module):
#     """Tucker decomposition version for 4 inputs (generic axes).

#     u ≈ sum_{a,b,c,d} G_{a b c d} A_a(axis1) B_b(axis2) C_c(axis3) D_d(axis4)
#     """
#     features: Sequence[int]
#     r1: int
#     r2: int
#     r3: int
#     r4: int
#     out_dim: int
#     mlp: str

#     @nn.compact
#     def __call__(self, t, x, y, z):
#         init = nn.initializers.glorot_normal()

#         def axis_net(X, r_axis):
#             if self.mlp == 'mlp':
#                 H = X
#                 for fs in self.features[:-1]:
#                     H = nn.Dense(fs, kernel_init=init)(H)
#                     H = nn.activation.tanh(H)
#                 H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)
#             else:
#                 U = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
#                 V = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
#                 H = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
#                 for fs in self.features[:-1]:
#                     Z = nn.Dense(fs, kernel_init=init)(H)
#                     Z = nn.activation.tanh(Z)
#                     H = (jnp.ones_like(Z) - Z) * U + Z * V
#                 H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)
#             return jnp.transpose(H, (1, 0))  # (r_axis*out_dim, N)

#         A = axis_net(t, self.r1)  # (r1*out_dim, Nt)
#         B = axis_net(x, self.r2)  # (r2*out_dim, Nx)
#         C = axis_net(y, self.r3)  # (r3*out_dim, Ny)
#         D = axis_net(z, self.r4)  # (r4*out_dim, Nz)

#         core = self.param("core", nn.initializers.normal(stddev=1e-2),
#                           (self.out_dim, self.r1, self.r2, self.r3, self.r4))

#         preds = []
#         for i in range(self.out_dim):
#             Ai = A[self.r1 * i:self.r1 * (i + 1)]
#             Bi = B[self.r2 * i:self.r2 * (i + 1)]
#             Ci = C[self.r3 * i:self.r3 * (i + 1)]
#             Di = D[self.r4 * i:self.r4 * (i + 1)]
#             Gi = core[i]
#             ui = jnp.einsum("at,bx,cy,dz,abcd->txyz", Ai, Bi, Ci, Di, Gi)
#             preds.append(ui)
#         return preds[0] if len(preds) == 1 else preds


class TTSPINN3d(nn.Module):
    """Tensor-Train (TT) decomposition for 3 inputs.

    Uses basis sizes (n1,n2,n3) and TT ranks (r1,r2):
        core1: (n1, r1)
        core2: (r1, n2, r2)
        core3: (r2, n3)
    """
    features: Sequence[int]
    n1: int
    n2: int
    n3: int
    tt_r1: int
    tt_r2: int
    out_dim: int
    pos_enc: int
    mlp: str

    @nn.compact
    def __call__(self, x, y, z):
        if self.pos_enc != 0:
            freq = jnp.expand_dims(jnp.arange(1, self.pos_enc + 1, 1), 0)
            x = jnp.concatenate((jnp.ones((x.shape[0], 1)), jnp.sin(x @ freq), jnp.cos(x @ freq)), 1)
            y = jnp.concatenate((jnp.ones((y.shape[0], 1)), jnp.sin(y @ freq), jnp.cos(y @ freq)), 1)
            z = jnp.concatenate((jnp.ones((z.shape[0], 1)), jnp.sin(z @ freq), jnp.cos(z @ freq)), 1)

        init = nn.initializers.glorot_normal()

        def axis_net(X, n_basis):
            if self.mlp == 'mlp':
                H = X
                for fs in self.features[:-1]:
                    H = nn.Dense(fs, kernel_init=init)(H)
                    H = nn.activation.tanh(H)
                H = nn.Dense(n_basis * self.out_dim, kernel_init=init)(H)
            else:
                U = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                V = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                H = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                for fs in self.features[:-1]:
                    Z = nn.Dense(fs, kernel_init=init)(H)
                    Z = nn.activation.tanh(Z)
                    H = (jnp.ones_like(Z) - Z) * U + Z * V
                H = nn.Dense(n_basis * self.out_dim, kernel_init=init)(H)
            return jnp.transpose(H, (1, 0))  # (n_basis*out_dim, N)

        A = axis_net(x, self.n1)  # (n1*out_dim, Nx)
        B = axis_net(y, self.n2)  # (n2*out_dim, Ny)
        C = axis_net(z, self.n3)  # (n3*out_dim, Nz)

        # TT cores per output dim
        G1 = self.param("G1", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.n1, self.tt_r1))
        G2 = self.param("G2", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.tt_r1, self.n2, self.tt_r2))
        G3 = self.param("G3", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.tt_r2, self.n3))

        preds = []
        for i in range(self.out_dim):
            Ai = A[self.n1*i:self.n1*(i+1)]  # (n1, Nx)
            Bi = B[self.n2*i:self.n2*(i+1)]  # (n2, Ny)
            Ci = C[self.n3*i:self.n3*(i+1)]  # (n3, Nz)

            # Step 1: (r1, Nx) = G1^T @ Ai
            A1 = jnp.einsum("ar,ax->rx", G1[i], Ai)                           # (r1, Nx)
            # Step 2: (r2, Nx, Ny) = sum_{r1,n2} A1(r1,x) * G2(r1,n2,r2) * Bi(n2,y)            # Avoid placeholder: explicit einsum with correct indices
            A2 = jnp.einsum("rx, rbs, by->sxy", A1, G2[i], Bi)               # (r2, Nx, Ny)
            # Step 3: (Nx, Ny, Nz) = sum_{r2,n3} A2(r2,x,y) * G3(r2,n3) * Ci(n3,z)
            out = jnp.einsum("sxy,sc,cz->xyz", A2, G3[i], Ci)              # (Nx, Ny, Nz)
            preds.append(out)
        return preds[0] if len(preds) == 1 else preds


class TTSPINN4d(nn.Module):
    """Tensor-Train (TT) decomposition for 4 inputs.

    Basis sizes (n1,n2,n3,n4) with TT ranks (r1,r2,r3):
        G1: (n1, r1)
        G2: (r1, n2, r2)
        G3: (r2, n3, r3)
        G4: (r3, n4)
    """
    features: Sequence[int]
    n1: int
    n2: int
    n3: int
    n4: int
    tt_r1: int
    tt_r2: int
    tt_r3: int
    out_dim: int
    mlp: str

    @nn.compact
    def __call__(self, t, x, y, z):
        init = nn.initializers.glorot_normal()

        def axis_net(X, n_basis):
            if self.mlp == 'mlp':
                H = X
                for fs in self.features[:-1]:
                    H = nn.Dense(fs, kernel_init=init)(H)
                    H = nn.activation.tanh(H)
                H = nn.Dense(n_basis * self.out_dim, kernel_init=init)(H)
            else:
                U = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                V = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                H = nn.activation.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                for fs in self.features[:-1]:
                    Z = nn.Dense(fs, kernel_init=init)(H)
                    Z = nn.activation.tanh(Z)
                    H = (jnp.ones_like(Z) - Z) * U + Z * V
                H = nn.Dense(n_basis * self.out_dim, kernel_init=init)(H)
            return jnp.transpose(H, (1, 0))  # (n_basis*out_dim, N)

        A = axis_net(t, self.n1)  # (n1*out_dim, Nt)
        B = axis_net(x, self.n2)  # (n2*out_dim, Nx)
        C = axis_net(y, self.n3)  # (n3*out_dim, Ny)
        D = axis_net(z, self.n4)  # (n4*out_dim, Nz)

        G1 = self.param("G1", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.n1, self.tt_r1))
        G2 = self.param("G2", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.tt_r1, self.n2, self.tt_r2))
        G3 = self.param("G3", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.tt_r2, self.n3, self.tt_r3))
        G4 = self.param("G4", nn.initializers.normal(stddev=1e-2), (self.out_dim, self.tt_r3, self.n4))

        preds = []
        for i in range(self.out_dim):
            Ai = A[self.n1*i:self.n1*(i+1)]  # (n1, Nt)
            Bi = B[self.n2*i:self.n2*(i+1)]  # (n2, Nx)
            Ci = C[self.n3*i:self.n3*(i+1)]  # (n3, Ny)
            Di = D[self.n4*i:self.n4*(i+1)]  # (n4, Nz)

            # Step 1: (r1, Nt) = G1^T @ Ai
            A1 = jnp.einsum("ar,at->rt", G1[i], Ai)                          # (r1, Nt)
            # Step 2: (r2, Nt, Nx) = sum_{r1,n2} A1(r1,t) * G2(r1,n2,r2) * Bi(n2,x)
            A2 = jnp.einsum("rt, rbs, bx->stx", A1, G2[i], Bi)               # (r2, Nt, Nx)
            # Step 3: (r3, Nt, Nx, Ny) = sum_{r2,n3} A2(r2,t,x) * G3(r2,n3,r3) * Ci(n3,y)
            A3 = jnp.einsum("stx,scq,cy->qtxy", A2, G3[i], Ci)          # (r3, Nt, Nx, Ny)
            # Step 4: (Nt, Nx, Ny, Nz) = sum_{r3,n4} A3(r3,t,x,y) * G4(r3,n4) * Di(n4,z)
            out = jnp.einsum("qtxy,qd,dz->txyz", A3, G4[i], Di)         # (Nt, Nx, Ny, Nz)
            preds.append(out)

        return preds[0] if len(preds) == 1 else preds


class SPINNnd(nn.Module):
    features: Sequence[int]
    r: int

    @nn.compact
    def __call__(self, t, *x):
        inputs = [t, *x]
        dim = len(inputs)
        # inputs, outputs, tx, txy, pred = [t, x, y, z], [], [], [], []
        # inputs, outputs = [t, x, y, z], []
        outputs = []
        init = nn.initializers.glorot_normal()
        for X in inputs:
            for fs in self.features[:-1]:
                X = nn.Dense(fs, kernel_init=init)(X)
                X = nn.activation.tanh(X)
            X = nn.Dense(self.r, kernel_init=init)(X)
            outputs += [jnp.transpose(X, (1, 0))]

        # einsum(a,b->c)
        a = 'za'
        b = 'zb'
        c = 'zab'
        pred = jnp.einsum(f'{a}, {b}->{c}', outputs[0], outputs[1])
        for i in range(dim-2):
            a = c
            b = f'z{chr(97+i+2)}'
            c = c+chr(97+i+2)
            if i == dim-3:
                c = c[1:]
            pred = jnp.einsum(f'{a}, {b}->{c}', pred, outputs[i+2])
            # pred = jnp.einsum('fab, fc->fabc', pred, outputs[i+2])

        return pred