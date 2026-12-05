import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import lpips
import torch
from tqdm import tqdm

from .config import load_config
from .model import GaussianModel
from .renderer import prefilter_voxel, render
from .scene import Scene
from .train_utils import save_json_line, set_seed
from utils.image_utils import psnr, psnr_8bit
from utils.loss_utils import l1_loss, ssim


@torch.no_grad()
def evaluate_views(cameras, model, pipe, background, lpips_model, psnr_per_channel):
    device = background.device
    model.eval()
    l1 = []
    float_psnr = []
    quantized_psnr = []
    quantized_ssim = []
    quantized_lpips = []
    per_view = {}
    for camera in cameras:
        visible = prefilter_voxel(camera, model, pipe, background)
        prediction = render(camera, model, pipe, background,
                            visible_mask=visible)["render"].clamp(0.0, 1.0)
        target = camera.original_image.to(device)
        quantized_prediction = (prediction * 255).round() / 255
        float_value = psnr(prediction, target, psnr_per_channel)
        quantized_value = psnr(quantized_prediction, target, psnr_per_channel)
        ssim_value = ssim(quantized_prediction, target)
        lpips_value = lpips_model(quantized_prediction.unsqueeze(0), target.unsqueeze(0)).mean()
        l1.append(l1_loss(prediction, target))
        float_psnr.append(float_value)
        quantized_psnr.append(quantized_value)
        quantized_ssim.append(ssim_value)
        quantized_lpips.append(lpips_value)
        per_view[camera.image_name] = {
            "PSNR": quantized_value.item(),
            "SSIM": ssim_value.item(),
            "LPIPS": lpips_value.item(),
        }
    return {
        "PSNR": torch.stack(quantized_psnr).mean().item(),
        "L1": torch.stack(l1).mean().item(),
        "PSNR_float": torch.stack(float_psnr).mean().item(),
        "SSIM": torch.stack(quantized_ssim).mean().item(),
        "LPIPS": torch.stack(quantized_lpips).mean().item(),
        "evaluated_test_views": len(cameras),
    }, per_view


def main():
    cfg = load_config(sys.argv[1], sys.argv[2:])
    output = Path(cfg.data.model_path).resolve()
    output.mkdir(parents=True, exist_ok=bool(cfg.train.resume))
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    cfg.data.model_path = str(output)
    (output / "config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")

    device = torch.device("cuda")
    lpips_model = lpips.LPIPS(net=cfg.data.lpips_net).to(device).eval()
    set_seed(cfg.train.seed)
    model = GaussianModel(
        cfg.model.anchor_feat_channels,
        cfg.model.n_offsets,
        cfg.model.physical_voxel_size,
        cfg.model.anchor_grid_size,
        cfg.model.grow_physical_size_factors,
        cfg.model.grow_grid_size_factors,
        cfg.model.grow_threshold_factors,
        cfg.model.point_ratio,
        cfg.model.add_opacity_dist,
        cfg.model.add_cov_dist,
        cfg.model.add_color_dist,
        cfg.model.initial_opacity,
    ).to(device)
    scene = Scene(cfg.data, model, initialize_model=cfg.train.resume is None)
    if cfg.train.resume:
        checkpoint = torch.load(cfg.train.resume, map_location="cpu", weights_only=True)
        model.restore_model_state(checkpoint)
        model.training_setup(cfg.train, checkpoint)
        start_iteration = checkpoint["iteration"]
        del checkpoint
        print("Warning: restoring RNG state and camera_stack on resume is not yet implemented. "
              "View sampling starts a new round.", flush=True)
    else:
        model.training_setup(cfg.train)
        start_iteration = 0
    model.train()

    pipe = SimpleNamespace(debug=False)
    background = torch.full((3,), float(cfg.data.white_background), device=device)
    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()
    camera_stack = []
    metrics_path = output / "metrics.jsonl"
    ema_loss = torch.zeros((), device=device)
    end_iteration = min(cfg.train.stop_iteration or cfg.train.iterations, cfg.train.iterations)
    assert start_iteration < end_iteration
    previous_train_seconds = model.train_seconds
    progress = tqdm(range(start_iteration + 1, end_iteration + 1), desc="Training")

    torch.cuda.synchronize(device)
    train_start = time.perf_counter()
    for iteration in progress:
        should_log = iteration == start_iteration + 1 or iteration % cfg.train.log_interval == 0
        model.update_learning_rate(iteration)
        if not camera_stack:
            camera_stack = train_cameras.copy()
        camera = camera_stack.pop(random.randrange(len(camera_stack)))
        collect_stats = cfg.train.start_stat < iteration < cfg.train.update_until
        visible = prefilter_voxel(camera, model, pipe, background)
        result = render(camera, model, pipe, background,
                        visible_mask=visible, retain_grad=collect_stats)
        prediction = result["render"]
        target = camera.original_image.to(device)
        l1 = l1_loss(prediction, target)
        dssim = 1.0 - ssim(prediction, target)
        scaling_reg = result["scaling"].prod(1).mean()
        loss = ((1.0 - cfg.train.lambda_dssim) * l1
                + cfg.train.lambda_dssim * dssim
                + cfg.train.scaling_regularization * scaling_reg)
        loss.backward()
        loss = loss.detach()
        ema_loss = 0.4 * loss + 0.6 * ema_loss

        with torch.no_grad():
            if collect_stats:
                model.update_densification_stats(
                    result["viewspace_points"], result["neural_opacity"],
                    result["visibility_filter"], result["selection_mask"],
                    visible)
            if collect_stats and iteration > cfg.train.update_from and iteration % cfg.train.update_interval == 0:
                model.adjust_anchor(
                    check_interval=cfg.train.update_interval,
                    success_threshold=cfg.train.success_threshold,
                    grad_threshold=cfg.train.densify_grad_threshold,
                    min_opacity=cfg.train.min_opacity)
            elif iteration == cfg.train.update_until:
                del model.opacity_accum
                del model.offset_gradient_accum
                del model.offset_denom
                del model.anchor_demon
                torch.cuda.empty_cache()

            if iteration < cfg.train.iterations:
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)

        if should_log:
            training_metrics = {
                "iteration": iteration,
                "loss": loss.item(),
                "ema_loss": ema_loss.item(),
                "l1": l1.item(),
                "dssim": dssim.item(),
                "train_psnr": psnr_8bit(prediction, target, cfg.data.psnr_per_channel).item(),
                "anchors": model._anchor.shape[0],
                **{f"{group['name']}_lr": group["lr"] for group in model.optimizer.param_groups},
            }
            save_json_line(metrics_path, training_metrics)
            progress.set_postfix(loss=f"{training_metrics['loss']:.5f}", EMA=f"{training_metrics['ema_loss']:.5f}",
                                 PSNR=f"{training_metrics['train_psnr']:.2f}", anchors=training_metrics["anchors"])

        is_last = iteration == end_iteration
        if is_last or (cfg.train.checkpoint_interval > 0 and iteration % cfg.train.checkpoint_interval == 0):
            torch.cuda.synchronize(device)
            model.train_seconds = previous_train_seconds + time.perf_counter() - train_start
            torch.save(model.checkpoint_dict(iteration), checkpoint_dir / f"iteration_{iteration}.pt")

        if is_last or iteration in cfg.train.test_iterations:
            torch.cuda.empty_cache()
            test_metrics, per_view = evaluate_views(
                test_cameras, model, pipe, background, lpips_model, cfg.data.psnr_per_channel)
            torch.cuda.empty_cache()
            if not is_last:
                model.train()
            test_metrics.update(anchors=model._anchor.shape[0], psnr_per_channel=cfg.data.psnr_per_channel,
                                lpips_net=cfg.data.lpips_net)
            save_json_line(metrics_path, {"iteration": iteration, **test_metrics})

    key = f"ours_{end_iteration}"
    results = {**test_metrics, "train_seconds": model.train_seconds}
    (output / "results.json").write_text(json.dumps({key: results}, indent=2), encoding="utf-8")
    (output / "per_view.json").write_text(json.dumps({key: per_view}, indent=2), encoding="utf-8")
    print(json.dumps({key: results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
