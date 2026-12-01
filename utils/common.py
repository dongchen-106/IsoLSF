import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def update_ema(ema_model: nn.Module, model: nn.Module, step: int, max_decay: float = 0.999) -> None:
    decay = min(max_decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            if p_ema.is_floating_point():
                p_ema.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def count_all_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict_batch(model: nn.Module, test_data: dict, device: torch.device) -> list[torch.Tensor]:
    """Run evaluation inference across a list of (pan, ms, lms) test samples."""
    model.eval()
    preds: list[torch.Tensor] = []
    use_amp = device.type == "cuda"
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        if use_amp
        else nullcontext()
    )
    for pan, ms, lms in zip(test_data["pan"], test_data["ms"], test_data["lms"]):
        pan_d = pan.to(device)
        ms_d = ms.to(device)
        lms_d = lms.to(device)
        with amp_ctx:
            out, _ = model(pan_d, ms_d, lms_d)
        preds.append(torch.clamp(out.float(), 0.0, 1.0).cpu())
    return preds


@torch.no_grad()
def measure_gmacs(model: nn.Module, bands: int, device: torch.device, h: int = 512, w: int = 512) -> float:
    """Measure forward MACs (in GMACs) including Blind LSF forward & back-projection conv ops."""
    model.eval()
    pan = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)
    ms = torch.zeros((1, bands, h // 4, w // 4), dtype=torch.float32, device=device)
    lms = torch.zeros((1, bands, h, w), dtype=torch.float32, device=device)

    conv_macs = 0
    handles = []

    def _hook(mod: nn.Conv2d, _inp, out):
        nonlocal conv_macs
        oh, ow = out.shape[-2], out.shape[-1]
        conv_macs += (
            oh
            * ow
            * (mod.in_channels // mod.groups)
            * mod.out_channels
            * mod.kernel_size[0]
            * mod.kernel_size[1]
        )

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_hook))
    try:
        _ = model(pan, ms, lms)
    finally:
        for hd in handles:
            hd.remove()

    lsf_macs = 0
    if hasattr(model, "deg"):
        r = model.deg.ratio
        k = model.deg.kernel_size
        lsf_macs = 2 * (h // r) * (w // r) * bands * k * k

    return round((conv_macs + lsf_macs) / 1e9, 3)


@torch.no_grad()
def analyze_blind_kernels(model: nn.Module, band_names: list[str] | None = None) -> dict:
    """Compute blur width sigma, sub-pixel centroid shift (dy, dx), and feedback gain alpha."""
    if not hasattr(model, "deg") or not hasattr(model, "alpha_logit"):
        return {}
    kernels = model.deg.get_kernel().detach().cpu().numpy()[:, 0]
    alphas = torch.sigmoid(model.alpha_logit.detach()).cpu().view(-1).numpy()
    bands, kh, kw = kernels.shape
    yy, xx = np.meshgrid(np.arange(kh, dtype=np.float64), np.arange(kw, dtype=np.float64), indexing="ij")
    c0_y = (kh - 1) / 2.0
    c0_x = (kw - 1) / 2.0

    sigmas, dys, dxs = [], [], []
    per_band = []
    for b in range(bands):
        k = kernels[b].astype(np.float64)
        ks = max(float(k.sum()), 1e-12)
        cy = float((k * yy).sum() / ks)
        cx = float((k * xx).sum() / ks)
        var = float((k * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum() / ks)
        sig = float(np.sqrt(max(var / 2.0, 0.0)))
        dy = cy - c0_y
        dx = cx - c0_x
        sigmas.append(sig)
        dys.append(dy)
        dxs.append(dx)
        bname = band_names[b] if band_names is not None and b < len(band_names) else f"B{b}"
        per_band.append(
            {
                "band": bname,
                "sigma": round(sig, 4),
                "centroid_yx": [round(dy, 3), round(dx, 3)],
                "alpha": round(float(alphas[b]), 4),
            }
        )

    return {
        "mean_sigma": round(float(np.mean(sigmas)), 2),
        "sigma_range": [round(float(np.min(sigmas)), 2), round(float(np.max(sigmas)), 2)],
        "mean_centroid_yx": [round(float(np.mean(dys)), 2), round(float(np.mean(dxs)), 2)],
        "mean_alpha": round(float(np.mean(alphas)), 3),
        "alpha_range": [round(float(np.min(alphas)), 3), round(float(np.max(alphas)), 3)],
        "per_band": per_band,
    }
