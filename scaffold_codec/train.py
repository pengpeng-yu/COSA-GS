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
from .evaluation import evaluate, evaluate_decoded
from .model import CompressedGaussianModel
from .renderer import prefilter_voxel, render
from scaffold.scene import Scene
from scaffold.train_utils import save_json_line, set_seed
from utils.image_utils import psnr_8bit
from utils.loss_utils import l1_loss, ssim


BITS_PER_MB = 8_000_000.0


def rate_weight(lambda_rate: float, rd_iteration: int, warmup_steps: int) -> float:
    if warmup_steps == 0:
        return lambda_rate
    return lambda_rate * min(rd_iteration / warmup_steps, 1.0)


def train(cfg, model_class, render_fn, evaluate_decoded_fn):
    prune_iterations = cfg.train.offset_mask_prune_iterations
    preserve_optimizer_modes = cfg.train.preserve_optimizer_after_mask_pruning
    if len(prune_iterations) != len(preserve_optimizer_modes):
        assert len(preserve_optimizer_modes) == 1
        preserve_optimizer_modes = preserve_optimizer_modes * len(prune_iterations)
    output = Path(cfg.data.model_path).resolve()
    output.mkdir(parents=True, exist_ok=bool(cfg.train.resume))
    checkpoint_dir = output / "checkpoints"
    cfg.data.model_path = str(output)
    (output / "config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")

    device = torch.device("cuda")
    lpips_model = lpips.LPIPS(net=cfg.data.lpips_net).to(device).eval()
    set_seed(cfg.train.seed)
    model = model_class(cfg.model).to(device)
    scene = Scene(cfg.data, model, initialize_model=False)
    model.distance_scale = scene.cameras_extent
    checkpoint_path = cfg.train.resume or cfg.data.scaffold_model
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if cfg.train.resume:
        model.restore_model_state(checkpoint)
        model.training_setup(cfg.train)
        model.optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_iteration = checkpoint["iteration"]
        print("Warning: restoring RNG state and camera_stack on resume is not yet implemented. "
              "View sampling starts a new round.", flush=True)
    else:
        model.load_scaffold_model(checkpoint)
        model.training_setup(cfg.train)
        start_iteration = 0
    del checkpoint
    model.train()

    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()
    pipe = SimpleNamespace(debug=False)
    background = torch.full((3,), float(cfg.data.white_background), device=device)
    metrics_path = output / "metrics.jsonl"
    camera_stack = []
    ema_loss = torch.zeros((), device=device)
    model_bits = model.coded_model_bits()
    end_iteration = min(cfg.train.stop_iteration or cfg.train.iterations, cfg.train.iterations)
    assert start_iteration <= end_iteration
    progress = tqdm(range(start_iteration + 1, end_iteration + 1), desc="Training")
    prune_options = dict(zip(prune_iterations, preserve_optimizer_modes))
    final_prune_iteration = prune_iterations[-1]

    previous_train_seconds = model.train_seconds
    torch.cuda.synchronize(device)
    train_start = time.perf_counter()
    for iteration in progress:
        iteration_start = time.perf_counter()
        should_log = iteration == start_iteration + 1 or iteration % cfg.train.log_interval == 0
        if iteration in prune_options:
            final_prune = iteration == final_prune_iteration
            preserve_optimizer = prune_options[iteration]
            mask_stats = model.apply_offset_mask(
                finalize=final_prune, preserve_optimizer=preserve_optimizer)
            if preserve_optimizer == 0:
                model.training_setup(cfg.train)
            mask_stats["iteration"] = iteration
            path = output / ("offset_mask_pruning.json" if final_prune
                             else f"offset_mask_pruning_{iteration}.json")
            path.write_text(json.dumps(mask_stats, indent=2), encoding="utf-8")
            print(json.dumps({"offset_mask_pruning": mask_stats}, indent=2), flush=True)

        rd_iteration = max(iteration - cfg.train.rd_start_iteration, 0)
        model.update_learning_rate(iteration, rd_iteration)
        if not camera_stack:
            camera_stack = train_cameras.copy()
        camera = camera_stack.pop(random.randrange(len(camera_stack)))

        anchor_latent_rate_weight = rate_weight(
            cfg.train.lambda_rate, rd_iteration, cfg.train.anchor_latent_rate_warmup_steps)
        geom_attr_rate_weight = rate_weight(
            cfg.train.lambda_rate, rd_iteration, cfg.train.geom_attr_rate_warmup_steps)
        feat_rate_weight = rate_weight(
            cfg.train.lambda_rate, rd_iteration, cfg.train.feat_rate_warmup_steps)
        rate_summary, attr_quantization = model(rd_iteration)

        geom_attr_bits = (
            rate_summary.offset_bits
            + rate_summary.position_scaling_bits
            + rate_summary.gaussian_scaling_bits
        )
        rate_loss = (
            anchor_latent_rate_weight * rate_summary.anchor_latent_bits
            + geom_attr_rate_weight * geom_attr_bits
            + feat_rate_weight * rate_summary.feat_bits
        ) / BITS_PER_MB
        rate_loss.backward()
        detached_rate_loss = rate_loss.detach()

        if should_log:
            with torch.no_grad():
                bit_values = torch.stack(tuple(vars(rate_summary).values())).tolist()
            rate_bits = dict(zip(vars(rate_summary), bit_values))
        del rate_summary, geom_attr_bits, rate_loss

        attrs = model.training_attrs(rd_iteration, attr_quantization)
        del attr_quantization
        visible_mask = prefilter_voxel(camera, model, pipe, background, attrs)
        render_result = render_fn(camera, model, pipe, background, attrs=attrs, visible_mask=visible_mask)
        prediction = render_result["render"]
        target = camera.original_image.to(device)
        l1 = l1_loss(prediction, target)
        dssim = 1.0 - ssim(prediction, target)
        scaling_reg = render_result["scaling"].prod(1).mean()
        distortion = (
            (1.0 - cfg.train.lambda_dssim) * l1
            + cfg.train.lambda_dssim * dssim
            + cfg.train.scaling_regularization * scaling_reg
        )
        distortion.backward()
        distortion = distortion.detach()
        loss = distortion + detached_rate_loss
        ema_loss = 0.4 * loss + 0.6 * ema_loss
        if should_log:
            train_psnr = psnr_8bit(prediction, target, cfg.data.psnr_per_channel).item()
        del attrs, visible_mask, render_result, prediction, target

        coding_scale_parameters = (
            model.log_feat_coding_scale,
            model.log_offset_coding_scale,
            model.log_position_scaling_coding_scale,
            model.log_gaussian_scaling_coding_scale,
            model.log_anchor_latent_coding_scale,
        )
        max_norm = cfg.train.coding_scale_grad_clip or float("inf")
        coding_scale_grad_norm = torch.nn.utils.clip_grad_norm_(
            coding_scale_parameters, max_norm, error_if_nonfinite=True)
        codec_grad_norm = torch.nn.utils.clip_grad_norm_(
            model.codec_parameters, cfg.train.codec_grad_clip, error_if_nonfinite=True)

        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)

        if should_log:
            codec_grad_norm_value = codec_grad_norm.item()
            if rd_iteration == 0:
                position_scaling_mode = "raw"
            elif rd_iteration >= cfg.train.position_scaling_ste_start:
                position_scaling_mode = "ste"
            else:
                position_scaling_mode = "noise"

            training_metrics = {
                "iteration": iteration,
                "rd_iteration": rd_iteration,
                "loss": loss.item(),
                "ema_loss": ema_loss.item(),
                "distortion_loss": distortion.item(),
                "l1": l1.item(),
                "dssim": dssim.item(),
                "train_psnr": train_psnr,
                "rate_loss": detached_rate_loss.item(),
                "anchor_latent_rate_weight": anchor_latent_rate_weight,
                "geom_attr_rate_weight": geom_attr_rate_weight,
                "feat_rate_weight": feat_rate_weight,
                "position_scaling_mode": position_scaling_mode,
                "pred_total_MB": (sum(rate_bits.values()) + model_bits) / BITS_PER_MB,
                "model_MB": model_bits / BITS_PER_MB,
                "geom_MB": rate_bits["geom_bits"] / BITS_PER_MB,
                "pred_anchor_latent_MB": rate_bits["anchor_latent_bits"] / BITS_PER_MB,
                "pred_offset_mask_MB": rate_bits["offset_mask_bits"] / BITS_PER_MB,
                "pred_offset_MB": rate_bits["offset_bits"] / BITS_PER_MB,
                "pred_position_scaling_MB": rate_bits["position_scaling_bits"] / BITS_PER_MB,
                "pred_gaussian_scaling_MB": rate_bits["gaussian_scaling_bits"] / BITS_PER_MB,
                "pred_feat_MB": rate_bits["feat_bits"] / BITS_PER_MB,
                "offset_coding_scale": (model.log_offset_coding_scale.detach().exp() + 1e-8).item(),
                "position_scaling_coding_scale": (model.log_position_scaling_coding_scale.detach().exp() + 1e-8).item(),
                "gaussian_scaling_coding_scale": (model.log_gaussian_scaling_coding_scale.detach().exp() + 1e-8).item(),
                "feat_coding_scale": (model.log_feat_coding_scale.detach().exp() + 1e-8).item(),
                "anchor_latent_coding_scale": (model.log_anchor_latent_coding_scale.detach().exp() + 1e-8).item(),
                "offset_mask_lr": 0.0,
                **{f"{group['name']}_lr": group["lr"] for group in model.optimizer.param_groups},
                "coding_scale_grad_norm": coding_scale_grad_norm.item(),
                "codec_grad_norm": codec_grad_norm_value,
                "codec_grad_clipped": codec_grad_norm_value > cfg.train.codec_grad_clip,
                "anchors": model.anchor.shape[0],
                "iteration_seconds": time.perf_counter() - iteration_start,
                "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            }
            save_json_line(metrics_path, training_metrics)
            progress.set_postfix({
                "loss": f"{training_metrics['loss']:.5f}",
                "EMA": f"{training_metrics['ema_loss']:.5f}",
                "D": f"{training_metrics['distortion_loss']:.5f}",
                "R": f"{training_metrics['rate_loss']:.6f}",
                "PSNR": f"{training_metrics['train_psnr']:.2f}",
                "MB": f"{training_metrics['pred_total_MB']:.3f}",
                "anchors": training_metrics["anchors"],
            })
        del loss, distortion, detached_rate_loss, l1, dssim, scaling_reg

        if (cfg.train.checkpoint_interval > 0 and iteration % cfg.train.checkpoint_interval == 0
                and iteration < end_iteration):
            torch.cuda.synchronize(device)
            if previous_train_seconds is not None:
                model.train_seconds = previous_train_seconds + time.perf_counter() - train_start
            model.save_checkpoint(checkpoint_dir / f"iteration_{iteration}.pt", iteration)

        if (cfg.train.eval_interval > 0 and iteration % cfg.train.eval_interval == 0
                and iteration < end_iteration):
            torch.cuda.empty_cache()
            periodic_test_metrics, _, decoded_model, bitstream = evaluate(
                model, test_cameras, pipe, background, lpips_model,
                cfg.train.periodic_test_views, cfg.data.psnr_per_channel, evaluate_decoded_fn)
            del decoded_model, bitstream
            torch.cuda.empty_cache()
            periodic_test_metrics["lpips_net"] = cfg.data.lpips_net
            save_json_line(metrics_path, {"iteration": iteration, **periodic_test_metrics})

    torch.cuda.synchronize(device)
    if previous_train_seconds is not None:
        model.train_seconds = previous_train_seconds + time.perf_counter() - train_start
    model.save_checkpoint(checkpoint_dir / "final.pt", end_iteration)
    results, per_view, decoded_model, bitstream = evaluate(
        model, test_cameras, pipe, background, lpips_model,
        None, cfg.data.psnr_per_channel, evaluate_decoded_fn)
    if model.train_seconds is not None:
        results["train_seconds"] = model.train_seconds
    (output / "scene.bin").write_bytes(bitstream)
    del model, bitstream
    results["lpips_net"] = cfg.data.lpips_net
    save_json_line(metrics_path, {"iteration": end_iteration, **results})
    key = f"ours_{end_iteration}"
    (output / "results.json").write_text(json.dumps({key: results}, indent=2), encoding="utf-8")
    (output / "per_view.json").write_text(json.dumps({key: per_view}, indent=2), encoding="utf-8")
    print(json.dumps({key: results}, indent=2), flush=True)
    return decoded_model


def main(model_class=CompressedGaussianModel, config_loader=load_config):
    cfg = config_loader(sys.argv[1], sys.argv[2:])
    decoded_model = train(cfg, model_class, render, evaluate_decoded)
    decoded_model.save_ply(Path(cfg.data.model_path) / "point_cloud" / "decoded.ply")


if __name__ == "__main__":
    main()
