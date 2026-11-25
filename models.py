from utlis import *
import math
from torch import nn
from torch.nn import functional as F
from torch.nn.parameter import Parameter


class MemoryUnit(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres):
        super(MemoryUnit, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.weight = Parameter(torch.Tensor(self.mem_dim, self.fea_dim))  # Mem: MxC
        self.bias = None
        self.shrink_thres = shrink_thres
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input):
        att_weight = F.linear(input, self.weight)  # Fea x Mem^T: (TxC) x (CxM) = TxM
        att_weight = F.softmax(att_weight, dim=1)  # TxM
        # ReLU based shrinkage, hard shrinkage for positive value
        if self.shrink_thres > 0:
            att_weight = hard_shrink_relu(att_weight, lambd=self.shrink_thres)
            att_weight = F.normalize(att_weight, p=1, dim=1)
        mem_trans = self.weight.permute(1, 0)  # Mem^T: C x M
        output = F.linear(att_weight, mem_trans)  # AttWeight x (Mem^T)^T: (TxM) x (MxC) = TxC
        return {'output': output, 'att': att_weight}  # output, att_weight

    def extra_repr(self):
        return 'mem_dim={}, fea_dim={}'.format(
            self.mem_dim, self.fea_dim is not None
        )


# NxCxL -> (NxL)xC -> addressing Mem, (NxL)xC -> NxCxL
class MemModule(nn.Module):
    def __init__(self, mem_dim, fea_dim, shrink_thres):
        super(MemModule, self).__init__()
        self.mem_dim = mem_dim
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.memory = MemoryUnit(self.mem_dim, self.fea_dim, self.shrink_thres)

    def forward(self, input):
        s = input.data.shape
        l = len(s)

        if l == 3:
            x = input.permute(0, 2, 1)
        elif l == 4:
            x = input.permute(0, 2, 3, 1)
        elif l == 5:
            x = input.permute(0, 2, 3, 4, 1)
        else:
            x = []
            print('wrong feature map size')
        
        x = x.contiguous()
        x = x.view(-1, s[1])
        y_and = self.memory(x)
        y = y_and['output']
        att = y_and['att']

        if l == 3:
            y = y.view(s[0], s[2], s[1])
            y = y.permute(0, 2, 1)
            att = att.view(s[0], s[2], self.mem_dim)
            att = att.permute(0, 2, 1)
        elif l == 4:
            y = y.view(s[0], s[2], s[3], s[1])
            y = y.permute(0, 3, 1, 2)
            att = att.view(s[0], s[2], s[3], self.mem_dim)
            att = att.permute(0, 3, 1, 2)
        elif l == 5:
            y = y.view(s[0], s[2], s[3], s[4], s[1])
            y = y.permute(0, 4, 1, 2, 3)
            att = att.view(s[0], s[2], s[3], s[4], self.mem_dim)
            att = att.permute(0, 4, 1, 2, 3)
        else:
            y = x
            att = att
            print('wrong feature map size')

        return {'output': y, 'att': att}


class Autoencoder(nn.Module):
    def __init__(self, c_in, r):
        super().__init__()
        self.c_in = c_in
        self.r = r
        f1, f2, f3, f4 = 2, 4, 8, 16
        self.encoder = nn.Sequential(
            nn.Conv1d(c_in, f1, 3, stride=2, padding=1),
            nn.BatchNorm1d(f1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(f1, f2, 3, stride=2, padding=1),
            nn.BatchNorm1d(f2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(f2, f3, 3, stride=2, padding=1),
            nn.BatchNorm1d(f3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(f3, f4, 3, stride=2, padding=1),
            nn.BatchNorm1d(f4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(f4, f3, 3, stride=2, padding=1, output_padding=0),
            nn.BatchNorm1d(f3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(f3, f2, 3, stride=2, padding=1, output_padding=0),
            nn.BatchNorm1d(f2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(f2, f1, 3, stride=2, padding=1, output_padding=0),
            nn.BatchNorm1d(f1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(f1, c_in, 3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        z = self.encoder(x)             # (B, 16, 18)
        out = self.decoder(z)           # (B, 1, 274)
        return out, z


class ProjectionHead(nn.Module):
    def __init__(self, c_in=16, h_dim=128, p_dim=128):
        super().__init__()
        c_mid1 = 32
        c_mid2 = 64
        self.feat = nn.Sequential(
            nn.Conv1d(c_in, c_mid1, 3, stride=2, padding=1),
            nn.BatchNorm1d(c_mid1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c_mid1, c_mid2, 3, stride=2, padding=1),
            nn.BatchNorm1d(c_mid2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(c_mid2, h_dim, 3, stride=2, padding=1),
            nn.BatchNorm1d(h_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool1d(1)     # (B, h_dim, 1)
        )
        self.proj = nn.Sequential(
            nn.Linear(h_dim, p_dim, bias=False),
            nn.BatchNorm1d(p_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, z):
        h = self.feat(z).squeeze(-1)    # (B, h_dim)
        p = self.proj(h)                # (B, p_dim)
        return F.normalize(h, dim=-1), F.normalize(p, dim=-1)


class ContraAE(nn.Module):
    def __init__(self, c_in=1, r=4, h_dim=64, p_dim=128):
        super().__init__()
        self.ae   = Autoencoder(c_in=c_in, r=r)
        self.head = ProjectionHead(c_in=16, h_dim=h_dim, p_dim=p_dim)

    def reconstruct(self, x):
        """Decode full AE path (use for reconstruction loss or inference)."""
        out, _ = self.ae(x)
        return out

    def encode(self, x):
        """Encoder only: returns z (B,16,18)."""
        return self.ae.encoder(x)

    def encode_to_proj(self, x, return_fw: bool = False, decode: bool = False):
        """
        Returns z, h, p. Optionally also z_fw and/or reconstruction.
        - z:   (B, 16, 18)   encoder latent
        - h:   (B, h_dim)    normalized feature (downstream)
        - p:   (B, proj_dim) normalized projection (VICReg/contrastive)
        - z_fw (optional):  (B, 16*r)  first r columns flattened (consistency loss)
        - out  (optional):  (B, 1, 274) reconstruction if decode=True
        """
        z = self.ae.encoder(x)
        h, p = self.head(z)
        ret = (z, h, p)

        if return_fw:
            z_fw = z[:, :, :self.ae.r].contiguous()
            ret = ret + (z_fw,)

        if decode:
            out = self.ae.decoder(z)
            ret = ret + (out,)

        return ret


# ------------------------------
# Transformer encoder block (LayerNorm-only)
# ------------------------------
class TransformerBlock1D(nn.Module):
    def __init__(self, d_model=16, n_heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: (B, T, d)
        # Self-attention with pre-norm
        x_norm = self.ln1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + attn_out
        # MLP with pre-norm
        x = x + self.mlp(self.ln2(x))
        return x


# ------------------------------
# Transformer-style AE (LayerNorm, no BatchNorm)
#   - Keeps z as (B, 16, 18)
#   - Reconstructs to (B, 1, 274)
# ------------------------------
class TransformerAE(nn.Module):
    """
    Patchify (Conv1d) -> Positional Embedding -> Transformer Encoder (LayerNorm) -> 
    latent tokens -> (permute to B, 16, 18) as z
    Decode: ConvTranspose1d to 274
    """
    def __init__(
        self,
        c_in=1,
        r=4,
        d_model=16,      # feature (channel) dim == 16 to match your head
        n_tokens=18,     # number of patches/tokens
        n_layers=4,
        n_heads=4,
        mlp_ratio=4.0,
        dropout=0.0,
        patch_kernel=16,
        patch_stride=16,
        patch_pad=7,
        recon_kernel=16,
        recon_stride=16,
        recon_pad=7,
        recon_outpad=0,
    ):
        super().__init__()
        self.c_in = c_in
        self.r = r
        self.d_model = d_model
        self.n_tokens = n_tokens

        # --- Patchify: (B,1,274) -> (B, d_model, 18)
        self.patch_embed = nn.Conv1d(
            in_channels=c_in, out_channels=d_model,
            kernel_size=patch_kernel, stride=patch_stride, padding=patch_pad, bias=True
        )

        # --- Positional embeddings for 18 tokens (learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, d_model))

        # --- Transformer encoder (LayerNorm only)
        self.blocks = nn.ModuleList([
            TransformerBlock1D(d_model=d_model, n_heads=n_heads,
                               mlp_ratio=mlp_ratio, dropout=dropout)
        for _ in range(n_layers)])
        self.ln_final = nn.LayerNorm(d_model)

        # --- Reconstruction: (B, d_model, 18) -> (B, 1, 274)
        self.decoder = nn.ConvTranspose1d(
            in_channels=d_model, out_channels=c_in,
            kernel_size=recon_kernel, stride=recon_stride,
            padding=recon_pad, output_padding=recon_outpad, bias=True
        )

        # init (Xavier is fine; pos_embed zeros is OK)
        nn.init.xavier_uniform_(self.patch_embed.weight)
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def encoder_tokens(self, x):
        """
        x: (B,1,274) -> tokens: (B, 18, d_model)
        """
        # Patchify to (B, d_model, 18)
        x = self.patch_embed(x)
        # Permute to (B, 18, d_model)
        x = x.transpose(1, 2)
        # Add positional embeddings
        x = x + self.pos_embed
        # Transformer blocks (pre-norm)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_final(x)
        return x  # (B, 18, d_model)

    def encoder(self, x):
        """
        Return z shaped as (B, 16, 18) for compatibility with your head.
        """
        tok = self.encoder_tokens(x)          # (B, 18, 16)
        z = tok.transpose(1, 2).contiguous()  # (B, 16, 18)
        return z

    def forward(self, x):
        """
        Return: out (B,1,274), z (B,16,18)
        """
        z = self.encoder(x)                   # (B,16,18)
        out = self.decoder(z)                 # (B,1,274)
        return out, z


# ------------------------------
# Wrapper matching your previous ContraAE API
# ------------------------------
class TransAE(nn.Module):
    def __init__(self, c_in=1, r=4, h_dim=128, p_dim=128,
                 # transformer hyperparams
                 n_layers=4, n_heads=4, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        # Replace Autoencoder with TransformerAE
        self.ae = TransformerAE(
            c_in=c_in, r=r, d_model=16, n_tokens=18,
            n_layers=n_layers, n_heads=n_heads, mlp_ratio=mlp_ratio, dropout=dropout,
            # patchify & invert chosen so z is (B,16,18) and out is length 274
            patch_kernel=16, patch_stride=16, patch_pad=7,
            recon_kernel=16, recon_stride=16, recon_pad=7, recon_outpad=0,
        )
        self.head = ProjectionHead(c_in=16, h_dim=h_dim, p_dim=p_dim)

    def reconstruct(self, x):
        out, _ = self.ae(x)
        return out

    def encode(self, x):
        return self.ae.encoder(x)  # (B,16,18)

    def encode_to_proj(self, x, return_fw: bool = False, decode: bool = False):
        """
        Returns z, h, p. Optionally z_fw and/or reconstruction.
        - z:   (B, 16, 18)
        - h:   (B, h_dim)
        - p:   (B, p_dim)
        - z_fw (optional): first r columns of z, shape (B,16,r)
        - out  (optional): (B,1,274)
        """
        z = self.encode(x)              # (B,16,18)
        h, p = self.head(z)             # normalized
        ret = (z, h, p)

        if return_fw:
            z_fw = z[:, :, :self.ae.r].contiguous()
            ret = ret + (z_fw,)

        if decode:
            out = self.ae.decoder(z)
            ret = ret + (out,)

        return ret


# ── Memory-Augmented Autoencoder (Gong et al., ICCV 2019) ─────────────────────

def memae_entropy_loss(att, eps=1e-12):
    """Entropy of attention weights — minimise to encourage sparse addressing."""
    return (-att * torch.log(att + eps)).sum(dim=-1).mean()


class MemAE1D(nn.Module):
    """1-D Memory-Augmented Autoencoder for A-scan signals.

    Follows the MNIST-scale variant in Gong et al. (ICCV 2019),
    adapted to 1-D convolutional layers.

    Args:
        in_ch        : input channels (1 for A-scan)
        depth        : signal length (274)
        z_dim        : latent dimension (64)
        mem_dim      : number of memory slots N (100)
        shrink_thres : hard-shrinkage threshold 1/(2N) = 0.005
    """
    def __init__(self, in_ch=1, depth=274, z_dim=64,
                 mem_dim=50, shrink_thres=0.01):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 16, 3, stride=2, padding=1),
            nn.BatchNorm1d(16), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(16, 32,  3, stride=2, padding=1),
            nn.BatchNorm1d(32), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(32, 64,  3, stride=2, padding=1),
            nn.BatchNorm1d(64), nn.LeakyReLU(0.2, inplace=True),
        )

        def _conv_out(l):
            return math.floor((l + 2 - 3) / 2 + 1)
        h = _conv_out(_conv_out(_conv_out(depth)))
        self._enc_h   = h
        self._enc_len = 64 * h

        self.enc_fc = nn.Linear(self._enc_len, z_dim)
        self.mem    = MemoryUnit(mem_dim=mem_dim, fea_dim=z_dim,
                                 shrink_thres=shrink_thres)
        self.dec_fc = nn.Linear(z_dim, self._enc_len)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(32), nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm1d(16), nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose1d(16, in_ch, 3, stride=2, padding=1, output_padding=1),
        )
        self._depth = depth

    def forward(self, x):
        B = x.shape[0]
        z_conv = self.encoder(x)                          # (B, 64, h)
        z      = self.enc_fc(z_conv.view(B, -1))          # (B, z_dim)
        mem    = self.mem(z)
        z_hat  = mem['output']                             # (B, z_dim)
        att    = mem['att']                                # (B, mem_dim)
        dec_in = self.dec_fc(z_hat).view(B, 64, self._enc_h)
        x_hat  = self.decoder(dec_in)[:, :, :self._depth] # trim to depth
        return x_hat, att


# ── Deep One-Class SVDD (Ruff et al., ICML 2018) ──────────────────────────────

class DeepSVDD1D(nn.Module):
    """1-D encoder for Deep One-Class SVDD (Ruff et al., ICML 2018).

    All layers use bias=False to prevent hypersphere collapse.
    Input: (B, 1, depth) → output: (B, z_dim)

    Args:
        in_ch  : input channels (1 for A-scan)
        depth  : signal length (274)
        z_dim  : latent dimension (32, per paper MNIST setting)
    """
    def __init__(self, in_ch=1, depth=274, z_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 8, 5, padding=2, bias=False),
            nn.BatchNorm1d(8), nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool1d(2),                              # depth → depth//2
            nn.Conv1d(8, 4, 5, padding=2, bias=False),
            nn.BatchNorm1d(4), nn.LeakyReLU(0.2, inplace=True),
            nn.MaxPool1d(2),                              # depth//2 → depth//4
        )
        flat = 4 * math.floor(math.floor(depth / 2) / 2)
        self.fc = nn.Linear(flat, z_dim, bias=False)

    def forward(self, x):
        h = self.net(x)
        return self.fc(h.view(h.shape[0], -1))            # (B, z_dim)


# ── Physics-Informed Neural Network for K1 inference ──────────────────────────

def compute_R_magnitude(K1, K2, r, kA_tA, rho_c_omega):
    """Compute |R| from the spring-layer model given predicted K1.

    Args:
        K1          : (B,) real tensor — predicted interfacial stiffness [N/m³]
        K2          : float — second interfacial stiffness [N/m³] (fixed)
        r           : float — acoustic impedance ratio ρc/(ρ_A c_A) (fixed)
        kA_tA       : float — k_A · t_A (fixed)
        rho_c_omega : float — ρ · c · ω (fixed)

    Returns:
        |R| : (B,) real tensor
    """
    # Use float64 throughout to avoid overflow from large rho_c_omega / small K1
    j  = torch.tensor(1j, dtype=torch.complex128, device=K1.device)
    O1 = (rho_c_omega / K1.double()).to(torch.complex128)   # (B,) Ω1 = ρcω/K1
    O2 = float(rho_c_omega / K2)                             # scalar Ω2 = ρcω/K2
    ck = float(torch.cos(torch.tensor(float(kA_tA))))
    sk = float(torch.sin(torch.tensor(float(kA_tA))))
    r2 = float(r) ** 2

    N = (-j * (O1 + O2) / 2 * ck
         - j * r / 2 * (1 + j * (O2 - O1) / r2 - O1 * O2 / r2 - 1/r2) * sk)
    D = ((1 - j * (O1 + O2) / 2) * ck
         - j * r / 2 * (1 - j * (O1 + O2) / r2 - O1 * O2 / r2 + 1/r2) * sk)
    return torch.abs(N / D).float()    # (B,) float32


class PINN1D(nn.Module):
    """Physics-Informed encoder: A-scan (B,1,depth) → K1 (B,) positive scalar.

    The encoder maps raw A-scan signals to interfacial stiffness K1.
    Training minimises |R_physics(K1)| − R_obs| on pristine samples.
    At inference, 1/K1 serves as the anomaly score (low K1 → kissing bond).

    Args:
        in_ch  : input channels (1 for A-scan)
        depth  : signal length (274)
        z_dim  : intermediate latent dimension (32)
    """
    def __init__(self, in_ch=1, depth=274, z_dim=32, K1_scale=1e13):
        super().__init__()
        self.K1_scale = K1_scale   # typical pristine-bond stiffness [N/m³]
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 8, 5, padding=2, bias=False),
            nn.BatchNorm1d(8), nn.LeakyReLU(0.2, inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(8, 4, 5, padding=2, bias=False),
            nn.BatchNorm1d(4), nn.LeakyReLU(0.2, inplace=True), nn.MaxPool1d(2),
        )
        flat = 4 * math.floor(math.floor(depth / 2) / 2)
        self.fc   = nn.Linear(flat, z_dim, bias=False)
        self.head = nn.Linear(z_dim, 1)

    def forward(self, x):
        h  = self.net(x)
        z  = self.fc(h.view(h.shape[0], -1))
        # softplus output ≈ 1 at init; multiply by K1_scale to put K1 in [N/m³]
        K1 = F.softplus(self.head(z)).squeeze(-1) * self.K1_scale
        return K1   # (B,) positive, units N/m³
