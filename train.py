import argparse
import copy
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn

from data import DATASET_CFG, load_fr_test, load_rr_test, load_train_data
from models import IsoLSF, PureAsymLKCGNet
from utils import (
    analyze_blind_kernels,
    count_all_params,
    eval_full_resolution,
    eval_reduced_resolution,
    measure_gmacs,
    predict_batch,
    prepare_fr_eval_cache,
    set_seed,
    update_ema,
)


def build_arch(arch: str, bands: int) -> nn.Module:
    specs = {
        "isolsf": lambda: IsoLSF(bands=bands, c=48, use_lsf=True, detach_stage1=True),
        "isolsf_no_lsf": lambda: IsoLSF(bands=bands, c=48, use_lsf=False, detach_stage1=True),
        "unet_base": lambda: PureAsymLKCGNet(
            bands=bands, c1=48, c2=64, c3=96, use_cg_film=False, use_lsf=False, bounded_film=True
        ),
        "unet_cgfilm": lambda: PureAsymLKCGNet(
            bands=bands, c1=48, c2=64, c3=96, use_cg_film=True, use_lsf=False
        ),
        "unet_lsf": lambda: PureAsymLKCGNet(
            bands=bands, c1=48, c2=64, c3=96, use_cg_film=False, use_lsf=True, bounded_film=True, detach_stage1=True
        ),
    }
    if arch not in specs:
        raise ValueError(f"Unsupported arch: {arch}")
    return specs[arch]()


def train_with_ema(
    model: nn.Module,
    train_data: dict[str, torch.Tensor],
    epochs: int,
    batch_size: int,
    lr: float,
    warmup_epochs: int,
    grad_clip: float,
    log_every: int = 5,
) -> tuple[float, nn.Module]:
    model.train()
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    device = next(model.parameters()).device
    data_device = train_data["gt"].device
    n_samples = train_data["gt"].shape[0]
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and (torch.cuda.get_device_capability(device)[0] >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=2**14, growth_interval=4000, enabled=(use_amp and not use_bf16)
    )
    if use_amp:
        torch.backends.cudnn.benchmark = True

    has_deg = hasattr(model, "deg")
    deg_params = [p for n, p in model.named_parameters() if p.requires_grad and "deg.kernel_logits" in n]
    main_params = [p for n, p in model.named_parameters() if p.requires_grad and "deg.kernel_logits" not in n]
    param_groups = [{"params": main_params, "lr": lr, "weight_decay": 1e-4}]
    if deg_params:
        param_groups.append({"params": deg_params, "lr": lr * 5.0, "weight_decay": 1e-4})

    try:
        optimizer = torch.optim.AdamW(param_groups, fused=use_amp)
    except Exception:
        optimizer = torch.optim.AdamW(param_groups)

    if warmup_epochs > 0 and warmup_epochs < epochs:
        start_fac = min(1.0, 64.0 / max(float(batch_size), 1.0))
        warm = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=start_fac, total_iters=warmup_epochs
        )
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=1e-5
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warm, cos], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    criterion = nn.L1Loss()
    aux_w = 1.0 if getattr(model, "detach_stage1", False) else 0.2
    global_step = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        perm = torch.randperm(n_samples, device=data_device)
        rem = (-n_samples) % batch_size
        if rem > 0:
            perm = torch.cat([perm, perm[:rem]], dim=0)

        ep_loss = 0.0
        steps = 0
        for start in range(0, perm.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            pan = train_data["pan"][idx].to(device, non_blocking=True)
            ms = train_data["ms"][idx].to(device, non_blocking=True)
            lms = train_data["lms"][idx].to(device, non_blocking=True)
            gt = train_data["gt"][idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True) if use_amp else nullcontext()
            )
            with amp_ctx:
                out, y0 = model(pan, ms, lms)
                loss = criterion(out.float(), gt.float())
                if y0 is not None:
                    loss = loss + aux_w * criterion(y0.float(), gt.float())
            if has_deg:
                deg_pred = model.deg.forward_degrade(gt.float(), detach_kernel=False)
                loss = loss + 0.5 * criterion(deg_pred, ms.float())

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {epoch}, step {steps}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            update_ema(ema_model, model, global_step)
            ep_loss += float(loss.item())
            steps += 1

        scheduler.step()
        if epoch == 1 or epoch == epochs or epoch % log_every == 0:
            if use_amp:
                torch.cuda.synchronize()
            ep_dt = time.perf_counter() - ep_t0
            print(
                f"  Epoch {epoch:3d}/{epochs} | loss={ep_loss / max(steps, 1):.6f} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e} | {ep_dt:.1f}s",
                flush=True,
            )

    if use_amp:
        torch.cuda.synchronize()
    return time.perf_counter() - t0, ema_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IsoLSF on PanCollection benchmarks.")
    parser.add_argument("--dataset", type=str, required=True, choices=["wv3", "qb", "gf2"])
    parser.add_argument("--data-root", type=str, required=True, help="Root path to PanCollection h5 files.")
    parser.add_argument(
        "--arch",
        type=str,
        default="isolsf",
        choices=["isolsf", "isolsf_no_lsf", "unet_base", "unet_cgfilm", "unet_lsf"],
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--resume-ema", type=str, default=None, help="Optional EMA checkpoint for warm-start continuation.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = DATASET_CFG[args.dataset]
    device = torch.device(args.device)
    out_dir = Path(args.output_dir or (Path("outputs") / f"{args.arch}_{args.dataset}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_train_data(args.dataset, args.data_root, torch.device("cpu"))
    model = build_arch(args.arch, cfg["bands"]).to(device)
    if args.resume_ema is not None:
        state = torch.load(args.resume_ema, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        print(f"Resumed weights from {args.resume_ema}", flush=True)

    params = count_all_params(model)
    print(f"Training {args.arch} on {cfg['sensor']} | params={params / 1e3:.1f}K | bs={args.batch_size} | lr={args.lr}", flush=True)

    train_sec, ema_model = train_with_ema(
        model=model,
        train_data=train_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        grad_clip=args.grad_clip,
    )

    ckpt_out = out_dir / f"{args.arch}_{args.dataset}_ema.pt"
    torch.save(ema_model.state_dict(), ckpt_out)
    print(f"Saved EMA checkpoint to {ckpt_out} ({train_sec:.1f}s)", flush=True)

    if args.skip_eval:
        return

    rr_test = load_rr_test(args.dataset, args.data_root)
    fr_test = load_fr_test(args.dataset, args.data_root)
    fr_cache = prepare_fr_eval_cache(fr_test, cfg, device)

    gmacs = measure_gmacs(ema_model, cfg["bands"], device, h=512, w=512)
    rr_preds = predict_batch(ema_model, rr_test, device)
    rr_metrics = eval_reduced_resolution(rr_preds, rr_test, cfg)
    fr_preds = predict_batch(ema_model, fr_test, device)
    fr_metrics = eval_full_resolution(fr_preds, fr_test, fr_cache, cfg, device)
    kernel_summary = analyze_blind_kernels(ema_model, cfg["band_names"])

    summary = {
        "dataset": cfg["sensor"],
        "arch": args.arch,
        "params": params,
        "gmacs_512": gmacs,
        "train_sec": round(train_sec, 2),
        "reduced_resolution": rr_metrics,
        "full_resolution": fr_metrics,
        "kernel_analysis": kernel_summary,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Eval {cfg['sensor']}: PSNR={rr_metrics['MPSNR']['mean']:.3f} | "
        f"HQNR={fr_metrics['HQNR']['mean']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
