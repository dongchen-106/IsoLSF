from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


def _disable_cuda_autocast(tensor: torch.Tensor):
    """Disable AMP autocast cleanly when running on CUDA while remaining safe on CPU."""
    if tensor.device.type == "cuda":
        return torch.amp.autocast("cuda", enabled=False)
    return nullcontext()


class LayerNorm2d(nn.Module):
    """Channel-wise layer normalization over 2D spatial feature maps."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=1, keepdim=True)
        y = (xf - mean) * torch.rsqrt(var + self.eps)
        y = y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return y.to(orig_dtype)


class LKBlock(nn.Module):
    """Multi-scale isotropic large-kernel block with parallel depth-wise convolutions."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.dw3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.dw5_d2 = nn.Conv2d(
            channels, channels, kernel_size=5, padding=4, dilation=2, groups=channels
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(2 * channels, channels, kernel_size=1),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        d = self.dw3(h) + self.dw5_d2(h)
        return x + self.ffn(d) * self.gamma


class NormBoundedCrossPANFiLM(nn.Module):
    """Pre-normalized bounded PAN-guided feature modulation (NB-FiLM)."""

    def __init__(self, pan_ch: int, target_ch: int, eta_gamma: float = 1.5, eta_beta: float = 4.0):
        super().__init__()
        self.eta_gamma = eta_gamma
        self.eta_beta = eta_beta
        self.norm_p = LayerNorm2d(pan_ch)
        self.norm_x = LayerNorm2d(target_ch)
        self.mod = nn.Sequential(
            nn.Conv2d(pan_ch + target_ch, target_ch, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(target_ch, 2 * target_ch, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x: torch.Tensor, pan_feat: torch.Tensor, return_mod: bool = False):
        xn = self.norm_x(x)
        pn = self.norm_p(pan_feat)
        with _disable_cuda_autocast(x):
            gamma, beta = self.mod(torch.cat([pn.float(), xn.float()], dim=1)).chunk(2, dim=1)
            gamma_f = self.eta_gamma * torch.tanh(gamma / self.eta_gamma)
            beta_f = self.eta_beta * torch.tanh(beta / self.eta_beta)
            out = x.float() + xn.float() * gamma_f + beta_f
        out = out.to(x.dtype)
        if return_mod:
            return out, gamma_f.to(x.dtype), beta_f.to(x.dtype)
        return out


NBFiLM = NormBoundedCrossPANFiLM


class LearnedBlindDegradation(nn.Module):
    """Learned convex per-band spatial degradation operator and normalized back-projection."""

    def __init__(self, bands: int, kernel_size: int = 12, ratio: int = 4, rho: float = 0.85):
        super().__init__()
        self.bands = bands
        self.kernel_size = kernel_size
        self.ratio = ratio
        self.rho = rho
        self.pad = (kernel_size - ratio) // 2

        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        init_logits = -((yy * yy + xx * xx) / (2.0 * (2.0 ** 2)))
        self.kernel_logits = nn.Parameter(
            init_logits.view(1, 1, kernel_size, kernel_size).repeat(bands, 1, 1, 1).clone()
        )
        gauss = torch.softmax(init_logits.view(-1), dim=0).view(1, 1, kernel_size, kernel_size)
        self.register_buffer("gauss_kernel", gauss)

    def get_kernel(self) -> torch.Tensor:
        logits = self.kernel_logits.float().clamp(-15.0, 15.0)
        w = F.softmax(logits.view(self.bands, -1), dim=-1)
        return w.view(self.bands, 1, self.kernel_size, self.kernel_size)

    def forward_degrade(self, x: torch.Tensor, detach_kernel: bool = False) -> torch.Tensor:
        with _disable_cuda_autocast(x):
            w = self.get_kernel()
            if detach_kernel:
                w = w.detach()
            xp = F.pad(x.float(), (self.pad, self.pad, self.pad, self.pad), mode="replicate")
            return F.conv2d(xp, w, stride=self.ratio, padding=0, groups=self.bands)

    def backproject(self, e_lr: torch.Tensor, detach_kernel: bool = True) -> torch.Tensor:
        with _disable_cuda_autocast(e_lr):
            w = self.get_kernel()
            if detach_kernel:
                w = w.detach()
            w_bp = self.rho * w + (1.0 - self.rho) * self.gauss_kernel.to(w.dtype)
            ef = e_lr.float()
            num = F.conv_transpose2d(
                ef, w_bp, stride=self.ratio, padding=self.pad, groups=self.bands
            )
            ones = torch.ones(
                (1, self.bands, ef.shape[-2], ef.shape[-1]),
                dtype=torch.float32,
                device=ef.device,
            )
            den = F.conv_transpose2d(
                ones, w_bp, stride=self.ratio, padding=self.pad, groups=self.bands
            ).clamp_min(1e-3)
            return (num / den).clamp(-2.0, 2.0).to(e_lr.dtype)


class IsoLSF(nn.Module):
    """IsoLSF: Isotropic Large-Kernel Network with Blind Spectral Feedback."""

    def __init__(
        self,
        bands: int = 8,
        c: int = 48,
        use_lsf: bool = True,
        detach_stage1: bool = True,
    ):
        super().__init__()
        self.bands = bands
        self.c = c
        self.use_lsf = use_lsf
        self.detach_stage1 = detach_stage1

        self.pan_stem = nn.Conv2d(1, c, kernel_size=3, padding=1)
        self.pan_enc = nn.Sequential(LKBlock(c), LKBlock(c))

        self.ms_stem = nn.Conv2d(2 * bands + 1, c, kernel_size=3, padding=1)
        self.body1 = nn.Sequential(LKBlock(c), LKBlock(c))
        self.film1 = NormBoundedCrossPANFiLM(c, c)
        self.body2 = nn.Sequential(LKBlock(c), LKBlock(c))
        self.film2 = NormBoundedCrossPANFiLM(c, c)
        self.body3 = nn.Sequential(LKBlock(c), LKBlock(c))
        self.tail = nn.Conv2d(c, bands, kernel_size=3, padding=1)

        if use_lsf:
            self.deg = LearnedBlindDegradation(bands=bands, kernel_size=12, ratio=4)
            self.corr_stem = nn.Conv2d(2 * bands + 1, c, kernel_size=3, padding=1)
            self.corr_film = NormBoundedCrossPANFiLM(c, c)
            self.corr_blocks = nn.Sequential(LKBlock(c), LKBlock(c))
            self.corr_tail = nn.Conv2d(c, bands, kernel_size=3, padding=1)
            nn.init.zeros_(self.corr_tail.weight)
            nn.init.zeros_(self.corr_tail.bias)
            self.alpha_logit = nn.Parameter(torch.full((1, bands, 1, 1), -0.8473))

    def forward_features(
        self, pan: torch.Tensor, ms: torch.Tensor, lms: torch.Tensor, collect_mods: bool = False
    ):
        with _disable_cuda_autocast(pan):
            diff = (pan.float().expand(-1, lms.shape[1], -1, -1) - lms.float()).to(lms.dtype)
        p1 = self.pan_enc(self.pan_stem(pan))

        x = self.body1(self.ms_stem(torch.cat([lms, diff, pan], dim=1)))
        mods = None
        if collect_mods:
            x, g1, b1 = self.film1(x, p1, return_mod=True)
            mods = {"g1": g1, "b1": b1}
        else:
            x = self.film1(x, p1)
        x = self.body2(x)

        if collect_mods:
            x, g2, b2 = self.film2(x, p1, return_mod=True)
            mods["g2"] = g2
            mods["b2"] = b2
        else:
            x = self.film2(x, p1)
        x = self.body3(x)
        y0 = lms + self.tail(x)

        if not self.use_lsf:
            return y0, None, mods

        with _disable_cuda_autocast(y0):
            y0_in = y0.detach() if self.detach_stage1 else y0
            p1_in = p1.detach() if self.detach_stage1 else p1
            y0_s2 = y0_in.float().clamp(-0.5, 2.0)
            p1_f = p1_in.float()
            e_lr = ms.float() - self.deg.forward_degrade(y0_s2, detach_kernel=True)
            e_hr = self.deg.backproject(e_lr, detach_kernel=True).float()
            s = self.corr_stem(torch.cat([y0_s2, e_hr, pan.float()], dim=1))
            if collect_mods:
                h, g_corr, b_corr = self.corr_film(s, p1_f, return_mod=True)
                mods["g_corr"] = g_corr
                mods["b_corr"] = b_corr
            else:
                h = self.corr_film(s, p1_f)
            h = self.corr_blocks(h)
            y1 = y0_s2 + torch.sigmoid(self.alpha_logit.float()) * e_hr + self.corr_tail(h)
        return y1, y0, mods

    def forward_with_mods(self, pan: torch.Tensor, ms: torch.Tensor, lms: torch.Tensor):
        return self.forward_features(pan, ms, lms, collect_mods=True)

    def forward(self, pan: torch.Tensor, ms: torch.Tensor, lms: torch.Tensor):
        out, y0, _ = self.forward_features(pan, ms, lms, collect_mods=False)
        return out, y0


PureIsoLKLSFNet = IsoLSF
