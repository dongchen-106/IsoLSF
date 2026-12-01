from pathlib import Path

import h5py
import torch

DATASET_CFG = {
    "wv3": {
        "sensor": "WV3",
        "bands": 8,
        "max_val": 2047.0,
        "rgb_idx": [4, 2, 1],
        "band_names": ["Coastal", "Blue", "Green", "Yellow", "Red", "RedEdge", "NIR1", "NIR2"],
        "q_name": "Q8",
        "train_file": "train_wv3.h5",
        "rr_file": "test_wv3_multiExm1.h5",
        "fr_file": "test_wv3_OrigScale_multiExm1.h5",
    },
    "qb": {
        "sensor": "QB",
        "bands": 4,
        "max_val": 2047.0,
        "rgb_idx": [2, 1, 0],
        "band_names": ["Blue", "Green", "Red", "NIR"],
        "q_name": "Q4",
        "train_file": "train_qb.h5",
        "rr_file": "test_qb_multiExm1.h5",
        "fr_file": "test_qb_OrigScale_multiExm1.h5",
    },
    "gf2": {
        "sensor": "GF2",
        "bands": 4,
        "max_val": 1023.0,
        "rgb_idx": [2, 1, 0],
        "band_names": ["Blue", "Green", "Red", "NIR"],
        "q_name": "Q4",
        "train_file": "train_gf2.h5",
        "rr_file": "test_gf2_multiExm1.h5",
        "fr_file": "test_gf2_OrigScale_multiExm1.h5",
    },
}


def resolve_data_dir(dataset: str, data_root: str | Path) -> Path:
    """Resolve sensor directory under `data_root` (supports root/{dataset}/ or direct sensor dir)."""
    key = dataset.lower()
    if key not in DATASET_CFG:
        raise ValueError(f"Unsupported dataset: {dataset}. Choose from {list(DATASET_CFG.keys())}")
    root = Path(data_root)
    if (root / key).is_dir():
        return root / key
    return root


def _detect_nchw(shape: tuple[int, ...], expected_c: int) -> bool:
    if len(shape) != 4:
        raise ValueError(f"Expected 4D tensor in .h5, got shape {shape}")
    if shape[1] == expected_c:
        return True
    if shape[-1] == expected_c:
        return False
    raise ValueError(f"Cannot align NCHW layout for shape {shape} with expected_c={expected_c}")


def _load_h5_to_tensor(ds, expected_c: int, device: torch.device, divisor: float, chunk_n: int = 8) -> torch.Tensor:
    is_nchw = _detect_nchw(ds.shape, expected_c)
    if is_nchw:
        n, c, h, w = ds.shape
    else:
        n, h, w, c = ds.shape
    out = torch.empty((n, c, h, w), dtype=torch.float32, device=device)
    for s in range(0, n, chunk_n):
        e = min(s + chunk_n, n)
        t = torch.from_numpy(ds[s:e])
        if not is_nchw:
            t = t.permute(0, 3, 1, 2)
        out[s:e] = t.to(device=device, dtype=torch.float32) / divisor
    return out


def _load_h5_to_cpu_list(ds, expected_c: int, band_split: bool = False) -> list[torch.Tensor]:
    is_nchw = _detect_nchw(ds.shape, expected_c)
    if is_nchw:
        n, c, h, w = ds.shape
    else:
        n, h, w, c = ds.shape
    items: list[torch.Tensor] = []
    for i in range(n):
        t = torch.empty((1, c, h, w), dtype=torch.float32)
        if band_split and c >= 4:
            mid = c // 2
            if is_nchw:
                t[:, :mid] = torch.from_numpy(ds[i : i + 1, :mid]).float()
                t[:, mid:] = torch.from_numpy(ds[i : i + 1, mid:]).float()
            else:
                t[:, :mid] = torch.from_numpy(ds[i : i + 1, :, :, :mid]).permute(0, 3, 1, 2).float()
                t[:, mid:] = torch.from_numpy(ds[i : i + 1, :, :, mid:]).permute(0, 3, 1, 2).float()
        else:
            ti = torch.from_numpy(ds[i : i + 1])
            if not is_nchw:
                ti = ti.permute(0, 3, 1, 2)
            t.copy_(ti.float())
        items.append(t)
    return items


def load_train_data(dataset: str, data_root: str | Path, device: torch.device) -> dict[str, torch.Tensor]:
    cfg = DATASET_CFG[dataset.lower()]
    data_dir = resolve_data_dir(dataset, data_root)
    bands = cfg["bands"]
    max_val = cfg["max_val"]
    train_path = data_dir / cfg["train_file"]
    if not train_path.is_file():
        raise FileNotFoundError(f"Training file not found: {train_path}")
    with h5py.File(train_path, "r") as f:
        return {
            "gt": _load_h5_to_tensor(f["gt"], bands, device, max_val, chunk_n=8),
            "lms": _load_h5_to_tensor(f["lms"], bands, device, max_val, chunk_n=8),
            "ms": _load_h5_to_tensor(f["ms"], bands, device, max_val, chunk_n=64),
            "pan": _load_h5_to_tensor(f["pan"], 1, device, max_val, chunk_n=64),
        }


def load_rr_test(dataset: str, data_root: str | Path) -> dict:
    cfg = DATASET_CFG[dataset.lower()]
    data_dir = resolve_data_dir(dataset, data_root)
    bands = cfg["bands"]
    max_val = cfg["max_val"]
    rr_path = data_dir / cfg["rr_file"]
    if not rr_path.is_file():
        raise FileNotFoundError(f"Reduced-resolution test file not found: {rr_path}")
    with h5py.File(rr_path, "r") as f:
        rr_gt_raw = _load_h5_to_cpu_list(f["gt"], bands)
        rr_lms_raw = _load_h5_to_cpu_list(f["lms"], bands)
        rr_ms_raw = _load_h5_to_cpu_list(f["ms"], bands)
        rr_pan_raw = _load_h5_to_cpu_list(f["pan"], 1)
    return {
        "gt": [x / max_val for x in rr_gt_raw],
        "lms": [x / max_val for x in rr_lms_raw],
        "ms": [x / max_val for x in rr_ms_raw],
        "pan": [x / max_val for x in rr_pan_raw],
        "gt_raw_hwc": [x.squeeze(0).permute(1, 2, 0).numpy().copy() for x in rr_gt_raw],
    }


def load_fr_test(dataset: str, data_root: str | Path) -> dict:
    cfg = DATASET_CFG[dataset.lower()]
    data_dir = resolve_data_dir(dataset, data_root)
    bands = cfg["bands"]
    max_val = cfg["max_val"]
    fr_path = data_dir / cfg["fr_file"]
    if not fr_path.is_file():
        raise FileNotFoundError(f"Full-resolution test file not found: {fr_path}")
    with h5py.File(fr_path, "r") as f:
        fr_lms_raw = _load_h5_to_cpu_list(f["lms"], bands, band_split=True)
        fr_ms_raw = _load_h5_to_cpu_list(f["ms"], bands)
        fr_pan_raw = _load_h5_to_cpu_list(f["pan"], 1)
    return {
        "lms": [x / max_val for x in fr_lms_raw],
        "ms": [x / max_val for x in fr_ms_raw],
        "pan": [x / max_val for x in fr_pan_raw],
        "lms_raw_hwc": [x.squeeze(0).permute(1, 2, 0).numpy().copy() for x in fr_lms_raw],
        "ms_raw_hwc": [x.squeeze(0).permute(1, 2, 0).numpy().copy() for x in fr_ms_raw],
        "pan_raw_hwc": [x.squeeze(0).permute(1, 2, 0).numpy().copy() for x in fr_pan_raw],
    }
