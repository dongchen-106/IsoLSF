import torch
import torch.nn as nn
import torch.nn.functional as F

from .isolsf import LKBlock, LearnedBlindDegradation, _disable_cuda_autocast


def high_pass_box5(x: torch.Tensor) -> torch.Tensor:
    """Scale-invariant 5x5 replicate-padded box high-pass filter."""
    with _disable_cuda_autocast(x):
        xf = x.float()
        lp = F.avg_pool2d(F.pad(xf, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        return (xf - lp).to(x.dtype)


class CrossPANFiLM(nn.Module):
    """Zero-initialized PAN-guided spatial-spectral affine modulation."""

    def __init__(self, pan_ch: int, target_ch: int):
        super().__init__()
        self.mod = nn.Sequential(
            nn.Conv2d(pan_ch + target_ch, target_ch, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(target_ch, 2 * target_ch, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x: torch.Tensor, pan_feat: torch.Tensor, return_mod: bool = False):
        gamma, beta = self.mod(torch.cat([pan_feat, x], dim=1)).chunk(2, dim=1)
        out = x * (1.0 + gamma) + beta
        if return_mod:
            return out, gamma, beta
        return out


class BoundedCrossPANFiLM(nn.Module):
    """Zero-initialized bounded PAN-guided spatial-spectral FiLM."""

    def __init__(self, pan_ch: int, target_ch: int):
        super().__init__()
        self.mod = nn.Sequential(
            nn.Conv2d(pan_ch + target_ch, target_ch, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(target_ch, 2 * target_ch, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self, x: torch.Tensor, pan_feat: torch.Tensor, return_mod: bool = False):
        gamma, beta = self.mod(torch.cat([pan_feat, x], dim=1)).chunk(2, dim=1)
        with _disable_cuda_autocast(x):
            gamma_f = 2.0 * torch.tanh(gamma.float() / 2.0)
            out = (x.float() * (1.0 + gamma_f) + beta.float()).to(x.dtype)
        if return_mod:
            return out, gamma_f.to(x.dtype), beta
        return out


class FullCGCrossFiLM(nn.Module):
    """Coherence-gated PAN-guided FiLM preserving 3x3 affine capacity."""

    def __init__(self, pan_ch: int, target_ch: int):
        super().__init__()
        self.ctx_proj = nn.Sequential(
            nn.Conv2d(pan_ch + target_ch, target_ch, kernel_size=1),
            nn.GELU(),
        )
        self.gate_head = nn.Sequential(
            nn.Conv2d(target_ch, target_ch, kernel_size=3, padding=1, groups=target_ch),
            nn.Conv2d(target_ch, target_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        nn.init.constant_(self.gate_head[1].bias, 1.0)
        self.affine_head = nn.Conv2d(target_ch, 2 * target_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.affine_head.weight)
        nn.init.zeros_(self.affine_head.bias)

    def forward(self, x: torch.Tensor, pan_feat: torch.Tensor, return_mod: bool = False):
        h = self.ctx_proj(torch.cat([pan_feat, x], dim=1))
        g = self.gate_head(h)
        gamma, beta = self.affine_head(h * g).chunk(2, dim=1)
        gamma = 2.0 * torch.tanh(gamma / 2.0)
        out = x * (1.0 + gamma) + beta
        if return_mod:
            return out, gamma, beta, g
        return out


class PureAsymLKCGNet(nn.Module):
    """1/4-bottleneck U-Net ablation backbone matching PureU-Net-Base/CGFiLM/LSF."""

    def __init__(
        self,
        bands: int = 8,
        c1: int = 48,
        c2: int = 64,
        c3: int = 96,
        use_cg_film: bool = True,
        use_lsf: bool = True,
        bounded_film: bool = False,
        detach_stage1: bool = False,
        use_hp_inject: bool = False,
    ):
        super().__init__()
        self.use_cg_film = use_cg_film
        self.use_lsf = use_lsf
        self.detach_stage1 = detach_stage1
        self.use_hp_inject = use_hp_inject
        film_cls = (
            FullCGCrossFiLM
            if use_cg_film
            else (BoundedCrossPANFiLM if bounded_film else CrossPANFiLM)
        )

        self.pan_stem = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.pan_enc1 = nn.Sequential(LKBlock(c1), LKBlock(c1))
        self.down1 = nn.Conv2d(c1, c2, kernel_size=2, stride=2)
        self.pan_enc2 = nn.Sequential(LKBlock(c2), LKBlock(c2))
        self.down2 = nn.Conv2d(c2, c3, kernel_size=2, stride=2)
        self.pan_enc3 = nn.Sequential(LKBlock(c3), LKBlock(c3))

        self.ms_enc = nn.Conv2d(bands, c3, kernel_size=3, padding=1)
        self.bot_proj = nn.Conv2d(2 * c3, c3, kernel_size=1)
        self.bot_blocks = nn.Sequential(*(LKBlock(c3) for _ in range(4)))

        self.up1 = nn.Sequential(nn.Conv2d(c3, c2 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.lms_enc2 = nn.Conv2d(bands, c2, kernel_size=3, padding=1)
        self.merge32 = nn.Conv2d(2 * c2, c2, kernel_size=1)
        self.film32 = film_cls(c2, c2)
        self.dec2 = nn.Sequential(*(LKBlock(c2) for _ in range(3)))

        self.up2 = nn.Sequential(nn.Conv2d(c2, c1 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.lms_enc = nn.Conv2d(bands, c1, kernel_size=3, padding=1)
        self.merge64 = nn.Conv2d(2 * c1, c1, kernel_size=1)
        self.film64 = film_cls(c1, c1)
        self.dec1 = nn.Sequential(*(LKBlock(c1) for _ in range(3)))
        self.tail = nn.Conv2d(c1, bands, kernel_size=3, padding=1)

        if use_hp_inject:
            self.hp_gain = nn.Conv2d(c1, bands, kernel_size=3, padding=1)
            nn.init.zeros_(self.hp_gain.weight)
            nn.init.constant_(self.hp_gain.bias, -1.0986)
            nn.init.zeros_(self.tail.weight)
            nn.init.zeros_(self.tail.bias)

        if use_lsf:
            self.deg = LearnedBlindDegradation(bands=bands, kernel_size=12, ratio=4)
            self.corr_stem = nn.Conv2d(2 * bands + 1, c1, kernel_size=3, padding=1)
            self.corr_film = film_cls(c1, c1)
            self.corr_blocks = nn.Sequential(LKBlock(c1), LKBlock(c1))
            self.corr_tail = nn.Conv2d(c1, bands, kernel_size=3, padding=1)
            nn.init.zeros_(self.corr_tail.weight)
            nn.init.zeros_(self.corr_tail.bias)
            self.alpha_logit = nn.Parameter(torch.full((1, bands, 1, 1), -0.8473))

    def _forward_stage1(
        self, pan: torch.Tensor, ms: torch.Tensor, lms: torch.Tensor, collect_mods: bool
    ):
        p1 = self.pan_enc1(self.pan_stem(pan))
        p2 = self.pan_enc2(self.down1(p1))
        p3 = self.pan_enc3(self.down2(p2))

        m3 = self.ms_enc(ms)
        f3 = self.bot_blocks(self.bot_proj(torch.cat([m3, p3], dim=1)))

        u2 = self.up1(f3)
        l2 = self.lms_enc2(F.avg_pool2d(lms, kernel_size=2, stride=2))
        m2_in = self.merge32(torch.cat([u2, l2], dim=1))
        mods = None
        if collect_mods:
            r2 = self.film32(m2_in, p2, return_mod=True)
            m2, g2, b2 = r2[0], r2[1], r2[2]
            mods = {"g2": g2, "b2": b2}
            if len(r2) > 3:
                mods["gate2"] = r2[3]
        else:
            m2 = self.film32(m2_in, p2)
        f2 = self.dec2(m2)

        u1 = self.up2(f2)
        l1 = self.lms_enc(lms)
        m1_in = self.merge64(torch.cat([u1, l1], dim=1))
        if collect_mods:
            r1 = self.film64(m1_in, p1, return_mod=True)
            m1, g1, b1 = r1[0], r1[1], r1[2]
            mods["g1"] = g1
            mods["b1"] = b1
            if len(r1) > 3:
                mods["gate1"] = r1[3]
        else:
            m1 = self.film64(m1_in, p1)
        f1 = self.dec1(m1)

        if self.use_hp_inject:
            pan_hp = high_pass_box5(pan.float())
            gain = 2.0 * torch.sigmoid(self.hp_gain(f1).float())
            y0 = (lms.float() + gain * pan_hp + self.tail(f1).float()).to(lms.dtype)
        else:
            y0 = lms + self.tail(f1)
        return y0, p1, mods

    def forward_features(
        self, pan: torch.Tensor, ms: torch.Tensor, lms: torch.Tensor, collect_mods: bool = False
    ):
        y0, p1, mods = self._forward_stage1(pan, ms, lms, collect_mods=collect_mods)
        if not self.use_lsf:
            return y0, None, mods

        with _disable_cuda_autocast(y0):
            y0_in = y0.detach() if self.detach_stage1 else y0
            p1_in = p1.detach() if self.detach_stage1 else p1
            y0_s2 = y0_in.float().clamp(-0.5, 2.0)
            p1_f = p1_in.float()
            pan_f = pan.float()
            e_lr = ms.float() - self.deg.forward_degrade(y0_s2, detach_kernel=True)
            e_hr = self.deg.backproject(e_lr, detach_kernel=True).float()
            s = self.corr_stem(torch.cat([y0_s2, e_hr, pan_f], dim=1))
            if collect_mods:
                rc = self.corr_film(s, p1_f, return_mod=True)
                h, g_corr, b_corr = rc[0], rc[1], rc[2]
                mods["g_corr"] = g_corr
                mods["b_corr"] = b_corr
                if len(rc) > 3:
                    mods["gate_corr"] = rc[3]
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
