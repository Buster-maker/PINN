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
            for X in inputs:
                for fs in self.features[:-1]:
                    X = nn.Dense(fs, kernel_init=init)(X)
                    X = nn.activation.tanh(X)
                X = nn.Dense(self.r, kernel_init=init)(X)
                outputs += [X]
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

            pred += [jnp.einsum('ftxy, fz->txyz', txy[i], 
            outputs[3][self.r*i:self.r*(i+1)])]


        if len(pred) == 1:
            # 1-dimensional output
            return pred[0]
        else:
            # n-dimensional output
            return pred



class Mlp(nn.Module):
    in_features: int
    hidden_features: int = None
    out_features: int = None
    drop: float = 0.0

    @nn.compact
    def __call__(self, x, deterministic: bool = True):
        init = nn.initializers.glorot_normal()

        hidden_features = self.hidden_features or self.in_features
        out_features = self.out_features or self.in_features
        gate = jnp.tanh(nn.Dense(hidden_features,kernel_init=init,use_bias=False,name="gate_proj")(x))
        up = nn.Dense(hidden_features,kernel_init=init,use_bias=False,name="up_proj")(x)
        x = gate * up
        x = nn.Dropout(rate=self.drop,name="drop1")(x, deterministic=deterministic)
        x = nn.Dense(out_features,kernel_init=init,use_bias=False,name="down_proj")(x)
        x = nn.Dropout(rate=self.drop,name="drop2")(x, deterministic=deterministic)
        return x


class ResidualGatedGMLPBlock(nn.Module):
    dim: int
    drop_rate: float = 0.0
    alpha_init: float = 1e-2

    @nn.compact
    def __call__(self, X, H=None, deterministic: bool = True):
        init = nn.initializers.glorot_normal()

        # 当前层输入，保证多层网络能够逐层传递特征
        X = H if H is not None else X

        # QKV feature projections
        Q = jnp.tanh(nn.Dense(self.dim, kernel_init=init, name="Q")(X))
        K = jnp.tanh(nn.Dense(self.dim, kernel_init=init, name="K")(X))
        V = jnp.tanh(nn.Dense(self.dim, kernel_init=init, name="V")(X))

        # Element-wise gated attention
        scores = Q * K
        A = nn.sigmoid(scores)
        attn = A * V

        # Attention-enhanced feature transformation
        mlp = Mlp(
            in_features=self.dim,
            hidden_features=self.dim * 2,
            out_features=self.dim,
            drop=self.drop_rate,
            name="proj_mlp"
        )(attn, deterministic=deterministic)

        # Learnable gate
        gate_bias = jnp.log(self.alpha_init / (1.0 - self.alpha_init))
        G = nn.sigmoid(nn.Dense(
            self.dim,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.constant(gate_bias),
            name="G"
        )(X))

        # Match residual feature dimensions
        if X.shape[-1] != self.dim:
            X = nn.Dense(
                self.dim, kernel_init=init, name="res_proj"
            )(X)

        # Gated residual fusion
        H = G * mlp + (1.0 - G) * X

        return H


class TuckerSPINN3d(nn.Module):
    """
    Tucker decomposition version for 3 inputs.

    u ≈ sum_{a,b,c} G_{a b c} A_a(axis1) B_b(axis2) C_c(axis3)
    """
    features: Sequence[int]
    r1: int
    r2: int
    r3: int
    out_dim: int
    pos_enc: int
    mlp: str


    # Residual-gMLP parameters
    rg_depth: int = 3
    drop_rate: float = 0.0
    alpha_init: float = 1e-2

    @nn.compact
    def __call__(self, x, y, z, deterministic: bool = True):
        init = nn.initializers.glorot_normal()

        def add_pos_enc(X):
            """
            X: (N, d) or (N,)
            return: (N, d * (1 + 2 * pos_enc))
            """
            if X.ndim == 1:
                X = X[:, None]
            if self.pos_enc <= 0:
                return X
            # frequencies: [1, 2, 4, ..., 2^(pos_enc-1)]
            freqs = 2.0 ** jnp.arange(self.pos_enc)  # (P,)
            freqs = freqs[None, None, :]             # (1, 1, P)
            X_expand = X[..., None]                  # (N, d, 1)
            X_scaled = jnp.pi * X_expand * freqs     # (N, d, P)
            sin_feat = jnp.sin(X_scaled)             # (N, d, P)
            cos_feat = jnp.cos(X_scaled)             # (N, d, P)
            sin_feat = sin_feat.reshape(X.shape[0], -1)
            cos_feat = cos_feat.reshape(X.shape[0], -1)
            return jnp.concatenate([X, sin_feat, cos_feat], axis=-1)

        # ---------------------------
        # Axis Network
        # ---------------------------
        def axis_net(X, r_axis, axis_name):
            hidden_dim = self.features[0]

            # ---------------------------
            # Standard MLP
            # ---------------------------
            if self.mlp == "mlp":
                H = X
                for fs in self.features[:-1]:
                    H = nn.Dense(fs, kernel_init=init)(H)
                    H = jax.nn.tanh(H)

                H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)

            # ---------------------------
            # Modified MLP
            # ---------------------------
            # elif self.mlp == "modified_mlp":
            #     Q = jax.nn.tanh(nn.Dense(hidden_dim, kernel_init=init)(X))
            #     K = jax.nn.tanh(nn.Dense(hidden_dim, kernel_init=init)(X))
            #     V = jax.nn.tanh(nn.Dense(hidden_dim, kernel_init=init)(X))

            #     # Feature-wise attention
            #     A = jax.nn.softmax((Q * K) / jnp.sqrt(hidden_dim), axis=-1)
            #     H = V

            #     for i in range(self.rg_depth):
            #         H_prev = H

            #         # Attention-enhanced features
            #         H_tilde = nn.Dense(hidden_dim, kernel_init=init)(A * H_prev)

            #         # Learnable gate
            #         G = jax.nn.sigmoid(
            #             nn.Dense(hidden_dim, kernel_init=init)(H_prev)
            #         )

            #         # Gated residual fusion
            #         H = G * H_prev + (1.0 - G) * H_tilde

            #     H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)
            elif self.mlp == "modified_mlp":
                Q = jax.nn.tanh(nn.Dense(hidden_dim, kernel_init=init)(X))
                K = jax.nn.tanh(nn.Dense(hidden_dim, kernel_init=init)(X))
                V = jax.nn.tanh(nn.Dense(hidden_dim, kernel_init=init)(X))

                # Feature-wise scaled dot-product attention
                Q = Q[..., :, None]
                K = K[..., :, None]

                A = jax.nn.softmax(
                    jnp.matmul(Q, jnp.swapaxes(K, -1, -2))
                    / jnp.sqrt(hidden_dim),
                    axis=-1
                )

                H = V

                for i in range(self.rg_depth):
                    H_prev = H

                    # Attention-enhanced features
                    H_attn = jnp.matmul(A, H_prev[..., None]).squeeze(-1)
                    H_tilde = nn.Dense(hidden_dim, kernel_init=init)(H_attn)

                    # Learnable gate
                    G = jax.nn.sigmoid(
                        nn.Dense(hidden_dim, kernel_init=init)(H_prev)
                    )

                    # Gated residual fusion
                    H = G * H_prev + (1.0 - G) * H_tilde

                H = nn.Dense(r_axis * self.out_dim, kernel_init=init)(H)
            # ---------------------------
            # Residual Gated gMLP
            # ---------------------------
            elif self.mlp == "residual_gmlp":
                H = jnp.tanh(nn.Dense(
                    hidden_dim, kernel_init=init,
                    name=f"{axis_name}_input_proj"
                )(X))

                for i in range(self.rg_depth):
                    H = ResidualGatedGMLPBlock(
                        dim=hidden_dim,
                        drop_rate=self.drop_rate,
                        alpha_init=self.alpha_init,
                        name=f"{axis_name}_residual_gmlp_block_{i}"
                    )(X, H, deterministic=deterministic)

                H = nn.Dense(
                    r_axis * self.out_dim, kernel_init=init,
                    name=f"{axis_name}_residual_gmlp_output"
                )(H)

            else:
                raise ValueError(f"Unsupported MLP type: {self.mlp}")

            return jnp.transpose(H, (1, 0))
        def axis_net(X, r_axis, axis_name):
            hidden_dim = self.features[0]

            if self.mlp == "mlp":
                hidden_dim = self.features[0]

                if hidden_dim % 2 != 0:
                    hidden_dim = hidden_dim + 1

                U = jax.nn.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                V = jax.nn.tanh(nn.Dense(self.features[0], kernel_init=init)(X))
                H = jax.nn.tanh(nn.Dense(self.features[0], kernel_init=init)(X))

                for i, fs in enumerate(self.features[:-1]):
                    H_prev = H
                    Z_mix = nn.Dense(hidden_dim,kernel_init=init,)(H_prev)
                    Z_mix = jax.nn.tanh(Z_mix)
                    H_tilde = (jnp.ones_like(Z_mix) - Z_mix) * U + Z_mix * V
                    a_t = nn.Dense(hidden_dim,kernel_init=init,)(jnp.concatenate([H_prev, H_tilde], axis=-1))
                    u_hat = a_t * Z_mix
                    H = (jnp.ones_like(u_hat) - u_hat) * H_prev + u_hat * H_tilde
                H = nn.Dense(r_axis * self.out_dim,kernel_init=init)(H)
                return jnp.transpose(H, (1, 0))  # (r_axis * out_dim, N)
                
            else:
                H = jnp.tanh(nn.Dense(hidden_dim,kernel_init=init,name=f"{axis_name}_input_proj")(X))
                for i in range(self.rg_depth):
                    H = ResidualGatedGMLPBlock(
                        dim=hidden_dim,
                        drop_rate=self.drop_rate,
                        alpha_init=self.alpha_init,
                        name=f"{axis_name}_residual_gmlp_block_{i}"
                    )(X, H, deterministic=deterministic)
                
                H = nn.Dense(r_axis * self.out_dim,kernel_init=init,name=f"{axis_name}_residual_gmlp_output")(H)
            return jnp.transpose(H, (1, 0))  # (r_axis * out_dim, N)

        # x = add_pos_enc(x)
        # y = add_pos_enc(y)
        # z = add_pos_enc(z)

        A = axis_net(x, self.r1, "x")
        B = axis_net(y, self.r2, "y")
        C = axis_net(z, self.r3, "z")

        core = self.param(
            "core",
            nn.initializers.normal(stddev=1e-2),
            (self.out_dim, self.r1, self.r2, self.r3)
        )
        preds = []
        for i in range(self.out_dim):
            Ai = A[self.r1 * i:self.r1 * (i + 1)]
            Bi = B[self.r2 * i:self.r2 * (i + 1)]
            Ci = C[self.r3 * i:self.r3 * (i + 1)]

            Gi = core[i]

            ui = jnp.einsum("ax,by,cz,abc->xyz",Ai,Bi,Ci,Gi)
            preds.append(ui)
        return preds[0] if len(preds) == 1 else preds

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Sequence

class TuckerSPINN4d(nn.Module):
    """Tucker decomposition version for 4 inputs (generic axes).

    u ≈ sum_{a,b,c,d} G_{a b c d} A_a(axis1) B_b(axis2) C_c(axis3) D_d(axis4)
    """
    features: Sequence[int]
    r1: int
    r2: int
    r3: int
    r4: int
    out_dim: int
    pos_enc: int
    mlp: str

    # Keep this parameter for compatibility
    tiny_attn_dim: int = 128

    # Residual-gMLP parameters
    rg_depth: int = 2
    drop_rate: float = 0.0

    alpha_init: float = 1e-2

    @nn.compact
    def __call__(self, t, x, y, z, deterministic: bool = True):
        init = nn.initializers.glorot_normal()

        # ---------------------------
        # Positional Encoding
        # ---------------------------
        def add_pos_enc(X):
            """
            X: (N, d) or (N,)
            return: (N, d * (1 + 2 * pos_enc))
            """
            if X.ndim == 1:
                X = X[:, None]
            if self.pos_enc <= 0:
                return X
            # frequencies: [1, 2, 4, ..., 2^(pos_enc-1)]
            freqs = 2.0 ** jnp.arange(self.pos_enc)  # (P,)
            freqs = freqs[None, None, :]             # (1, 1, P)
            X_expand = X[..., None]                  # (N, d, 1)
            X_scaled = jnp.pi * X_expand * freqs     # (N, d, P)
            sin_feat = jnp.sin(X_scaled)             # (N, d, P)
            cos_feat = jnp.cos(X_scaled)             # (N, d, P)
            sin_feat = sin_feat.reshape(X.shape[0], -1)
            cos_feat = cos_feat.reshape(X.shape[0], -1)
            return jnp.concatenate([X, sin_feat, cos_feat], axis=-1)

        def axis_net(X, r_axis, axis_name):
            hidden_dim = self.features[0]
            if self.mlp == "mlp":
                
                hidden_dim = self.features[0]
                if hidden_dim % 2 != 0:
                    hidden_dim = hidden_dim + 1
                U = jax.nn.tanh(nn.Dense(hidden_dim,kernel_init=init,name=f"{axis_name}_U")(X))
                V = jax.nn.tanh(nn.Dense(hidden_dim,kernel_init=init,name=f"{axis_name}_V")(X))
                H = jax.nn.tanh(nn.Dense(hidden_dim,kernel_init=init,name=f"{axis_name}_H_init")(X))
                for i, fs in enumerate(self.features[:-1]):
                    H_prev = H
                    Z_mix = nn.Dense(hidden_dim,kernel_init=init,)(H_prev)
                    Z_mix = jax.nn.tanh(Z_mix)
                    H = (jnp.ones_like(Z_mix) - Z_mix) * U + Z_mix * V
                    
                    # u_t = nn.Dense(hidden_dim,kernel_init=init,)(H_prev)
                    # u_t = jax.nn.tanh(u_t)
                    
                    # a_t = nn.Dense(hidden_dim,kernel_init=init,)(jnp.concatenate([H_prev, H_tilde], axis=-1))
                    # # a_t = jax.nn.tanh(a_t)
                    # u_hat = a_t * Z_mix
                    # H = (jnp.ones_like(u_hat) - u_hat) * H_prev + u_hat * H_tilde
                H = nn.Dense(r_axis * self.out_dim,kernel_init=init)(H)
                return jnp.transpose(H, (1, 0))  # (r_axis * out_dim, N)

            else:
                H = jnp.tanh(nn.Dense(hidden_dim,kernel_init=init,name=f"{axis_name}_input_proj")(X))

                for i in range(self.rg_depth):
                    H = ResidualGatedGMLPBlock(
                        dim=hidden_dim,
                        drop_rate=self.drop_rate,
                  
                        alpha_init=self.alpha_init,
                        name=f"{axis_name}_residual_gmlp_block_{i}"
                    )(X, H, deterministic=deterministic)

                H = nn.Dense(r_axis * self.out_dim,kernel_init=init,name=f"{axis_name}_residual_gmlp_output")(H)
                return jnp.transpose(H, (1, 0))  # (r_axis*out_dim, N)


        t = add_pos_enc(t)
        x = add_pos_enc(x)
        y = add_pos_enc(y)
        z = add_pos_enc(z)

        A = axis_net(t, self.r1, "t")  # (r1*out_dim, Nt)
        B = axis_net(x, self.r2, "x")  # (r2*out_dim, Nx)
        C = axis_net(y, self.r3, "y")  # (r3*out_dim, Ny)
        D = axis_net(z, self.r4, "z")  # (r4*out_dim, Nz)

        core = self.param(
            "core",
            nn.initializers.normal(stddev=1e-2),
            (self.out_dim, self.r1, self.r2, self.r3, self.r4)
        )

        preds = []
        for i in range(self.out_dim):
            Ai = A[self.r1 * i:self.r1 * (i + 1)]
            Bi = B[self.r2 * i:self.r2 * (i + 1)]
            Ci = C[self.r3 * i:self.r3 * (i + 1)]
            Di = D[self.r4 * i:self.r4 * (i + 1)]

            Gi = core[i]

            ui = jnp.einsum(
                "at,bx,cy,dz,abcd->txyz",
                Ai,
                Bi,
                Ci,
                Di,
                Gi
            )

            preds.append(ui)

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