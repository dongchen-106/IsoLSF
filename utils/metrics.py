import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


def effective_mtf_sensor(sensor: str) -> str:
    """Sensor MTF mapping matching standard PanCollection full-resolution evaluation."""
    if sensor in {"QB", "GF2"}:
        return "IKONOS"
    return sensor


def gen_mtf_kernels(ratio: int, sensor: str, nbands: int) -> np.ndarray:
    """Generate 41x41 Gaussian-Kaiser MTF low-pass kernels from published sensor Nyquist gains."""
    n = 41
    if sensor == "QB":
        gnyq = np.asarray([0.34, 0.32, 0.30, 0.22], dtype=np.float64)
    elif sensor == "IKONOS":
        gnyq = np.asarray([0.26, 0.28, 0.29, 0.28], dtype=np.float64)
    elif sensor in {"GeoEye1", "WV4"}:
        gnyq = np.asarray([0.23, 0.23, 0.23, 0.23], dtype=np.float64)
    elif sensor == "WV3":
        gnyq = np.asarray(
            [0.325, 0.355, 0.360, 0.350, 0.365, 0.360, 0.335, 0.315], dtype=np.float64
        )
    else:
        gnyq = np.full(nbands, 0.3, dtype=np.float64)

    fcut = 1.0 / float(ratio)
    grid = np.arange(-(n - 1) / 2.0, (n + 1) / 2.0, dtype=np.float64)
    gx, gy = np.meshgrid(grid, grid)

    t_norm = grid / float(n - 1)
    r_norm = np.sqrt(
        np.meshgrid(t_norm, t_norm)[0] ** 2 + np.meshgrid(t_norm, t_norm)[1] ** 2
    )
    w1d = np.kaiser(n, 0.5)
    kaiser_2d = np.interp(r_norm, t_norm, w1d, left=0.0, right=0.0)

    kernels = np.zeros((n, n, nbands), dtype=np.float64)
    for b in range(nbands):
        alpha = np.sqrt(((n - 1) * (fcut / 2.0)) ** 2 / (-2.0 * np.log(gnyq[b])))
        freq_resp = np.exp(-0.5 * (gx / alpha) ** 2) * np.exp(-0.5 * (gy / alpha) ** 2)
        freq_resp /= np.max(freq_resp)
        freq_shift = np.rot90(np.fft.fftshift(np.rot90(freq_resp, 2)), 2)
        spatial = np.fft.fftshift(np.fft.ifft2(freq_shift))
        kernels[:, :, b] = np.real(np.rot90(spatial, 2) * kaiser_2d)
    return kernels


def _cubic_kernel(x: np.ndarray) -> np.ndarray:
    absx = np.abs(x)
    absx2 = absx * absx
    absx3 = absx2 * absx
    return (1.5 * absx3 - 2.5 * absx2 + 1.0) * (absx <= 1.0) + (
        -0.5 * absx3 + 2.5 * absx2 - 4.0 * absx + 2.0
    ) * ((absx > 1.0) & (absx <= 2.0))


def imresize_bicubic(img: np.ndarray, scale: float) -> np.ndarray:
    """Antialiased bicubic resize matching standard satellite pansharpening downsampling."""
    arr = np.asarray(img, dtype=np.float64)
    squeeze_after = False
    if arr.ndim == 2:
        arr = arr[:, :, None]
        squeeze_after = True

    k_width = 4.0
    out = arr
    dims = [0, 1]
    for dim in dims:
        in_len = out.shape[dim]
        out_len = int(math.ceil(scale * in_len))
        if scale < 1.0:
            filt_w = k_width / scale
            h_fn = lambda u: scale * _cubic_kernel(scale * u)
        else:
            filt_w = k_width
            h_fn = _cubic_kernel

        coords = np.arange(1, out_len + 1, dtype=np.float64)
        u = coords / scale + 0.5 * (1.0 - 1.0 / scale)
        left = np.floor(u - filt_w / 2.0)
        p_taps = int(math.ceil(filt_w)) + 2
        idx = np.expand_dims(left, axis=1) + np.arange(p_taps) - 1
        idx_i = idx.astype(np.int32)
        weights = h_fn(np.expand_dims(u, axis=1) - idx_i - 1)
        weights /= np.sum(weights, axis=1, keepdims=True)
        sym_map = np.concatenate(
            (np.arange(in_len), np.arange(in_len - 1, -1, -1))
        ).astype(np.int32)
        idx_i = sym_map[np.mod(idx_i, sym_map.size)]
        keep = np.any(weights != 0.0, axis=0)
        weights = weights[:, keep]
        idx_i = idx_i[:, keep]

        if dim == 0:
            out = np.einsum("ok,okc->oc", weights, out[idx_i]) if out.ndim == 2 else np.einsum(
                "ok,okwc->owc", weights, out[idx_i]
            )
        else:
            out = np.einsum("wk,hwkc->hwc", weights, out[:, idx_i])

    if squeeze_after:
        out = out[:, :, 0]
    return out


def interp23_upsample(img: np.ndarray, ratio: int = 4) -> np.ndarray:
    """23-tap polynomial interpolation upsampling by power-of-two factor `ratio`."""
    half = 2.0 * np.array(
        [
            0.5,
            0.305334091185,
            0.0,
            -0.072698593239,
            0.0,
            0.021809577942,
            0.0,
            -0.005192756653,
            0.0,
            0.000807762146,
            0.0,
            -0.000060081482,
        ],
        dtype=np.float64,
    )
    coeff = np.concatenate([half[:0:-1], half])
    cur = np.asarray(img, dtype=np.float64)
    stages = int(round(math.log2(ratio)))
    if (2 ** stages) != ratio:
        raise ValueError(f"ratio must be power of 2, got {ratio}")

    for stage in range(1, stages + 1):
        h, w = cur.shape[:2]
        out_shape = (2 * h, 2 * w) if cur.ndim == 2 else (2 * h, 2 * w, cur.shape[2])
        up = np.zeros(out_shape, dtype=np.float64)
        if stage == 1:
            up[1::2, 1::2] = cur
        else:
            up[0::2, 0::2] = cur

        if up.ndim == 2:
            up = ndimage.correlate1d(up, coeff, axis=1, mode="wrap")
            up = ndimage.correlate1d(up, coeff, axis=0, mode="wrap")
        else:
            for b in range(up.shape[2]):
                up[:, :, b] = ndimage.correlate1d(up[:, :, b], coeff, axis=1, mode="wrap")
                up[:, :, b] = ndimage.correlate1d(up[:, :, b], coeff, axis=0, mode="wrap")
        cur = up
    return cur


def _cayley_dickson_mult(o1: torch.Tensor, o2: torch.Tensor) -> torch.Tensor:
    n = o1.shape[-1]
    if n <= 1:
        return o1 * o2
    half = n // 2
    a = o1[..., :half]
    b = torch.cat([o1[..., half : half + 1], -o1[..., half + 1 :]], dim=-1)
    c = o2[..., :half]
    d = torch.cat([o2[..., half : half + 1], -o2[..., half + 1 :]], dim=-1)
    if n == 2:
        return torch.cat([a * c - d * b, a * d + c * b], dim=-1)
    bc = torch.cat([b[..., :1], -b[..., 1:]], dim=-1)
    ac = torch.cat([a[..., :1], -a[..., 1:]], dim=-1)
    return torch.cat(
        [
            _cayley_dickson_mult(a, c) - _cayley_dickson_mult(d, bc),
            _cayley_dickson_mult(ac, d) + _cayley_dickson_mult(c, b),
        ],
        dim=-1,
    )


@torch.no_grad()
def q2n_exact(
    ref_chw_f64: torch.Tensor,
    pred_chw_f64: torch.Tensor,
    block_size: int = 32,
    unbiased_std: bool = True,
) -> float:
    """Hypercomplex Q2n quality index computed in double precision."""
    _, nc, h, w = ref_chw_f64.shape
    ref_u = torch.floor(ref_chw_f64.clamp(0.0, 65535.0) + 0.5)
    pred_u = torch.floor(pred_chw_f64.clamp(0.0, 65535.0) + 0.5)
    if (math.ceil(math.log2(nc)) - math.log2(nc)) != 0.0:
        ndif = (2 ** math.ceil(math.log2(nc))) - nc
        pad = torch.zeros((1, ndif, h, w), dtype=torch.float64, device=ref_u.device)
        ref_u = torch.cat([ref_u, pad], dim=1)
        pred_u = torch.cat([pred_u, pad], dim=1)
        nc = ref_u.shape[1]

    b_blk = (h // block_size) * (w // block_size)
    d1 = (
        ref_u[0]
        .permute(1, 2, 0)
        .reshape(h // block_size, block_size, w // block_size, block_size, nc)
        .permute(0, 2, 1, 3, 4)
        .reshape(b_blk, block_size * block_size, nc)
        .clone()
    )
    d2 = (
        pred_u[0]
        .permute(1, 2, 0)
        .reshape(h // block_size, block_size, w // block_size, block_size, nc)
        .permute(0, 2, 1, 3, 4)
        .reshape(b_blk, block_size * block_size, nc)
        .clone()
    )
    d2[:, :, 1:] = -d2[:, :, 1:]

    a = d1.mean(dim=1, keepdim=True)
    c = d1.std(dim=1, unbiased=unbiased_std, keepdim=True)
    eps = float(np.finfo(np.float64).eps)
    c = torch.where(c == 0.0, torch.full_like(c, eps), c)
    d1 = (d1 - a) / c + 1.0

    s0 = a == 0.0
    d2_b0 = torch.where(
        s0[:, :, :1],
        d2[:, :, :1] - a[:, :, :1] + 1.0,
        (d2[:, :, :1] - a[:, :, :1]) / c[:, :, :1] + 1.0,
    )
    d2_rest = torch.where(
        s0[:, :, 1:],
        -(-d2[:, :, 1:] - a[:, :, 1:] + 1.0),
        -(((-d2[:, :, 1:] - a[:, :, 1:]) / c[:, :, 1:]) + 1.0),
    )
    d2 = torch.cat([d2_b0, d2_rest], dim=2)

    m1 = d1.mean(dim=1)
    m2 = d2.mean(dim=1)
    mq1m = torch.sqrt(torch.sum(m1 * m1, dim=1))
    mq2m = torch.sqrt(torch.sum(m2 * m2, dim=1))
    t2 = mq1m * mq2m
    t4 = mq1m * mq1m + mq2m * mq2m
    scale = (block_size * block_size) / (block_size * block_size - 1.0)
    int1 = scale * torch.mean(torch.sum(d1 * d1, dim=2), dim=1)
    int2 = scale * torch.mean(torch.sum(d2 * d2, dim=2), dim=1)
    t3 = int1 + int2 - scale * t4
    mb = torch.where(
        t4 != 0.0,
        2.0 * t2 / torch.where(t4 != 0.0, t4, torch.ones_like(t4)),
        torch.zeros_like(t4),
    )

    qu = _cayley_dickson_mult(d1, d2)
    qm = _cayley_dickson_mult(m1, m2)
    qv = scale * qu.mean(dim=1)
    q = (qv - scale * qm) * (
        mb * (2.0 / torch.where(t3 != 0.0, t3, torch.ones_like(t3)))
    ).unsqueeze(1)
    z = t3 == 0.0
    if z.any():
        q[z] = 0.0
        q[z, -1] = mb[z]
    return float(torch.mean(torch.sqrt(torch.sum(q * q, dim=1))).item())


def _psnr_torch(pred: torch.Tensor, gt: torch.Tensor, max_val: float) -> float:
    mse = torch.mean((pred.float() - gt.float()) ** 2)
    if mse == 0:
        return 100.0
    return float((10.0 * torch.log10((max_val ** 2) / mse)).item())


def _ssim_torch(pred: torch.Tensor, gt: torch.Tensor, window_size: int = 11) -> float:
    p = pred.float()
    g = gt.float()
    scale = max(float(p.max().item()), float(g.max().item()))
    if scale > 0.0:
        p = p / scale
        g = g / scale
    coords = torch.arange(window_size, dtype=torch.float32, device=p.device)
    gauss = torch.exp(-((coords - window_size // 2) ** 2) / (2.0 * (1.5 ** 2)))
    gauss = gauss / gauss.sum()
    win1d = gauss.unsqueeze(1)
    win2d = win1d.mm(win1d.t()).unsqueeze(0).unsqueeze(0).expand(p.shape[1], 1, window_size, window_size)

    pad = window_size // 2
    mu1 = F.conv2d(p, win2d, padding=pad, groups=p.shape[1])
    mu2 = F.conv2d(g, win2d, padding=pad, groups=p.shape[1])
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(p * p, win2d, padding=pad, groups=p.shape[1]) - mu1_sq
    sigma2_sq = F.conv2d(g * g, win2d, padding=pad, groups=p.shape[1]) - mu2_sq
    sigma12 = F.conv2d(p * g, win2d, padding=pad, groups=p.shape[1]) - mu1_mu2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def _sam_torch(pred: torch.Tensor, gt: torch.Tensor) -> float:
    c = pred.shape[1]
    vp = pred.float().permute(0, 2, 3, 1).reshape(-1, c)
    vg = gt.float().permute(0, 2, 3, 1).reshape(-1, c)
    dot = torch.sum(vg * vp, dim=1)
    cos = torch.clamp(dot / (torch.norm(vg, dim=1) * torch.norm(vp, dim=1) + 1e-8), -1.0, 1.0)
    return float(torch.mean(torch.acos(cos) * (180.0 / math.pi)).item())


def _ergas_torch(pred: torch.Tensor, gt: torch.Tensor, ratio: float = 4.0) -> float:
    p = pred.float()
    g = gt.float()
    inner = 0.0
    c = p.shape[1]
    for b in range(c):
        rmse = torch.sqrt(torch.mean((p[:, b] - g[:, b]) ** 2))
        mean_val = torch.mean(g[:, b])
        inner = inner + (rmse / (mean_val + 1e-8)) ** 2
    return float(((100.0 / ratio) * torch.sqrt(inner / c)).item())


@torch.no_grad()
def eval_reduced_resolution(pred_list: list[torch.Tensor], rr_test: dict, cfg: dict) -> dict:
    """Evaluate reduced-resolution metrics (MPSNR, SSIM, SAM, ERGAS, Q2n) across test scenes."""
    max_val = cfg["max_val"]
    bands = cfg["bands"]
    q_name = cfg["q_name"]
    vals = {"MPSNR": [], "Global_PSNR": [], "SSIM": [], "SAM": [], "ERGAS": [], q_name: []}

    for idx, (pred_01, gt_01) in enumerate(zip(pred_list, rr_test["gt"])):
        pred_raw = torch.clamp(pred_01, 0.0, 1.0) * max_val
        gt_raw = gt_01 * max_val
        vals["Global_PSNR"].append(_psnr_torch(pred_raw, gt_raw, max_val))
        vals["SSIM"].append(_ssim_torch(pred_raw, gt_raw))
        vals["SAM"].append(_sam_torch(pred_raw, gt_raw))
        vals["ERGAS"].append(_ergas_torch(pred_raw, gt_raw, ratio=4.0))
        vals["MPSNR"].append(
            float(
                np.mean(
                    [_psnr_torch(pred_raw[:, b : b + 1], gt_raw[:, b : b + 1], max_val) for b in range(bands)]
                )
            )
        )
        gt_f64 = torch.from_numpy(rr_test["gt_raw_hwc"][idx]).permute(2, 0, 1)[None].to(torch.float64)
        pred_f64 = pred_raw.to(torch.float64)
        vals[q_name].append(q2n_exact(gt_f64, pred_f64, block_size=32, unbiased_std=False))

    return {k: {"mean": float(np.mean(arr)), "std": float(np.std(arr))} for k, arr in vals.items()}


def prepare_fr_eval_cache(fr_test: dict, cfg: dict, device: torch.device) -> dict:
    """Precompute MTF filter kernels and low-pass PAN references in IEEE FP64."""
    eff_sensor = effective_mtf_sensor(cfg["sensor"])
    k_np = gen_mtf_kernels(4, eff_sensor, cfg["bands"])
    k_t = torch.from_numpy(k_np.transpose(2, 0, 1)).unsqueeze(1).to(device=device, dtype=torch.float64)
    pfilts = []
    for pan_hwc in fr_test["pan_raw_hwc"]:
        pan_2d = pan_hwc[..., 0].astype(np.float64)
        pf = interp23_upsample(imresize_bicubic(pan_2d, 0.25), ratio=4)
        pfilts.append(torch.from_numpy(pf)[None, None].to(device=device, dtype=torch.float64))
    return {
        "eff_sensor": eff_sensor,
        "k_t": k_t,
        "pad": k_np.shape[0] // 2,
        "bands": cfg["bands"],
        "pfilts": pfilts,
    }


@torch.no_grad()
def _ds_exact(
    sr_chw: torch.Tensor,
    lms_chw: torch.Tensor,
    pan_1hw: torch.Tensor,
    pan_filt_1hw: torch.Tensor,
    s: int = 32,
) -> float:
    _, nb, h, w = sr_chw.shape
    b_blk = (h // s) * (w // s)

    def _uqi(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mx = x.mean(dim=1)
        my = y.mean(dim=1)
        dx = x - mx.unsqueeze(1)
        dy = y - my.unsqueeze(1)
        n1 = float(s * s - 1)
        vx = (dx * dx).sum(dim=1) / n1
        vy = (dy * dy).sum(dim=1) / n1
        cxy = (dx * dy).sum(dim=1) / n1
        den = (vx + vy) * (mx * mx + my * my)
        out = torch.where(
            den != 0.0,
            4.0 * cxy * mx * my / torch.where(den != 0.0, den, torch.ones_like(den)),
            torch.zeros_like(den),
        )
        return out.mean(dim=0)

    xh = (
        sr_chw[0]
        .permute(1, 2, 0)
        .reshape(h // s, s, w // s, s, nb)
        .permute(0, 2, 1, 3, 4)
        .reshape(b_blk, s * s, nb)
    )
    yh = (
        pan_1hw[0]
        .permute(1, 2, 0)
        .reshape(h // s, s, w // s, s, 1)
        .permute(0, 2, 1, 3, 4)
        .reshape(b_blk, s * s, 1)
    )
    xl = (
        lms_chw[0]
        .permute(1, 2, 0)
        .reshape(h // s, s, w // s, s, nb)
        .permute(0, 2, 1, 3, 4)
        .reshape(b_blk, s * s, nb)
    )
    yl = (
        pan_filt_1hw[0]
        .permute(1, 2, 0)
        .reshape(h // s, s, w // s, s, 1)
        .permute(0, 2, 1, 3, 4)
        .reshape(b_blk, s * s, 1)
    )
    return float(torch.mean(torch.abs(_uqi(xh, yh) - _uqi(xl, yl))).item())


@torch.no_grad()
def eval_full_resolution(
    pred_list_01: list[torch.Tensor], fr_test: dict, cache: dict, cfg: dict, device: torch.device
) -> dict:
    """Evaluate full-resolution D_lambda, D_S, and HQNR in IEEE FP64."""
    max_val = cfg["max_val"]
    pad = cache["pad"]
    k_t = cache["k_t"]
    bands = cache["bands"]

    dls, dss, hqs = [], [], []
    for i, pred_01 in enumerate(pred_list_01):
        sr_d = (pred_01.clamp(0.0, 1.0) * max_val).to(device=device, dtype=torch.float64)
        lms_d = (
            torch.from_numpy(fr_test["lms_raw_hwc"][i].astype(np.float32))
            .permute(2, 0, 1)[None]
            .to(device=device, dtype=torch.float64)
        )
        pan_d = torch.from_numpy(fr_test["pan_raw_hwc"][i][..., 0].astype(np.float32))[
            None, None
        ].to(device=device, dtype=torch.float64)
        pf_d = cache["pfilts"][i]

        sr_m = F.conv2d(F.pad(sr_d, (pad, pad, pad, pad), mode="replicate"), k_t, groups=bands)
        dl = 1.0 - q2n_exact(lms_d, sr_m, block_size=32, unbiased_std=True)
        ds_v = _ds_exact(sr_d, lms_d, pan_d, pf_d, s=32)
        hq = (1.0 - dl) * (1.0 - ds_v)
        dls.append(dl)
        dss.append(ds_v)
        hqs.append(hq)

    dls_a, dss_a, hqs_a = np.array(dls), np.array(dss), np.array(hqs)
    ddof = 1 if len(dls_a) > 1 else 0
    return {
        "D_lambda": {"mean": float(dls_a.mean()), "std": float(dls_a.std(ddof=ddof))},
        "D_S": {"mean": float(dss_a.mean()), "std": float(dss_a.std(ddof=ddof))},
        "HQNR": {"mean": float(hqs_a.mean()), "std": float(hqs_a.std(ddof=ddof))},
    }
