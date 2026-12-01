import argparse
import json
from pathlib import Path

import torch
import scipy.io as sio

from data import DATASET_CFG, load_fr_test, load_rr_test
from models import IsoLSF
from utils import (
    analyze_blind_kernels,
    count_all_params,
    eval_full_resolution,
    eval_reduced_resolution,
    measure_gmacs,
    predict_batch,
    prepare_fr_eval_cache,
)


def build_model(arch: str, bands: int) -> torch.nn.Module:
    if arch == "isolsf":
        return IsoLSF(bands=bands, c=48, use_lsf=True, detach_stage1=True)
    if arch == "isolsf_no_lsf":
        return IsoLSF(bands=bands, c=48, use_lsf=False, detach_stage1=True)
    raise ValueError(f"Unsupported arch for testing: {arch}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate IsoLSF on PanCollection benchmarks.")
    parser.add_argument("--dataset", type=str, required=True, choices=["wv3", "qb", "gf2"])
    parser.add_argument("--data-root", type=str, required=True, help="Root path to PanCollection h5 files.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (.pt).")
    parser.add_argument("--arch", type=str, default="isolsf", choices=["isolsf", "isolsf_no_lsf"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-mat-dir", type=str, default=None, help="Optional dir to save .mat outputs.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save JSON metrics.")
    args = parser.parse_args()

    cfg = DATASET_CFG[args.dataset]
    device = torch.device(args.device)
    ckpt_path = args.checkpoint or str(
        Path(__file__).resolve().parent / "checkpoints" / f"isolsf_{args.dataset}.pt"
    )

    model = build_model(args.arch, cfg["bands"]).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()

    params = count_all_params(model)
    gmacs = measure_gmacs(model, cfg["bands"], device, h=512, w=512)

    rr_test = load_rr_test(args.dataset, args.data_root)
    fr_test = load_fr_test(args.dataset, args.data_root)
    fr_cache = prepare_fr_eval_cache(fr_test, cfg, device)

    rr_preds = predict_batch(model, rr_test, device)
    rr_metrics = eval_reduced_resolution(rr_preds, rr_test, cfg)

    fr_preds = predict_batch(model, fr_test, device)
    fr_metrics = eval_full_resolution(fr_preds, fr_test, fr_cache, cfg, device)

    kernel_summary = analyze_blind_kernels(model, cfg["band_names"])

    if args.save_mat_dir is not None:
        out_dir = Path(args.save_mat_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for split_name, preds in (("rr", rr_preds), ("fr", fr_preds)):
            sub_dir = out_dir / args.dataset / split_name
            sub_dir.mkdir(parents=True, exist_ok=True)
            for idx, pred_01 in enumerate(preds, start=1):
                arr = (
                    (pred_01.squeeze(0).permute(1, 2, 0).numpy() * cfg["max_val"])
                    .astype("float64")
                )
                sio.savemat(str(sub_dir / f"output_mulExm_{idx - 1}.mat"), {"sr": arr})

    q_name = cfg["q_name"]
    print(f"=== {cfg['sensor']} ({args.arch}) | Params={params / 1e3:.1f}K | GMACs@512={gmacs:.2f} ===")
    print(
        f"  Reduced-Resolution: PSNR={rr_metrics['MPSNR']['mean']:.3f}±{rr_metrics['MPSNR']['std']:.3f} | "
        f"SSIM={rr_metrics['SSIM']['mean']:.3f}±{rr_metrics['SSIM']['std']:.3f} | "
        f"SAM={rr_metrics['SAM']['mean']:.3f}±{rr_metrics['SAM']['std']:.3f} | "
        f"ERGAS={rr_metrics['ERGAS']['mean']:.3f}±{rr_metrics['ERGAS']['std']:.3f} | "
        f"{q_name}={rr_metrics[q_name]['mean']:.4f}±{rr_metrics[q_name]['std']:.4f}"
    )
    print(
        f"  Full-Resolution:    D_lambda={fr_metrics['D_lambda']['mean']:.4f}±{fr_metrics['D_lambda']['std']:.4f} | "
        f"D_S={fr_metrics['D_S']['mean']:.4f}±{fr_metrics['D_S']['std']:.4f} | "
        f"HQNR={fr_metrics['HQNR']['mean']:.4f}±{fr_metrics['HQNR']['std']:.4f}"
    )
    if kernel_summary:
        print(
            f"  Blind Kernels:      sigma={kernel_summary['mean_sigma']:.2f} "
            f"{kernel_summary['sigma_range']} | centroid_yx={kernel_summary['mean_centroid_yx']} | "
            f"alpha={kernel_summary['mean_alpha']:.3f} {kernel_summary['alpha_range']}"
        )

    if args.save_json is not None:
        payload = {
            "dataset": cfg["sensor"],
            "arch": args.arch,
            "checkpoint": ckpt_path,
            "params": params,
            "gmacs_512": gmacs,
            "reduced_resolution": rr_metrics,
            "full_resolution": fr_metrics,
            "kernel_analysis": kernel_summary,
        }
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
