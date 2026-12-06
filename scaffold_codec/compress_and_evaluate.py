import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import lpips
import torch

from scaffold.scene import Scene
from .config import load_config
from .evaluation import evaluate, evaluate_views
from .evaluation_cli import (backup_existing_output, evaluation_directories, load_evaluation_config,
                             parse_evaluation_args, write_evaluation_results)
from .model import CompressedGaussianModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compress a scene from a checkpoint and evaluate the decompressed scene on test views.")
    parser.add_argument("--checkpoint", dest="checkpoint_path", required=True)
    return parse_evaluation_args(parser)


@torch.no_grad()
def main(model_class, config_loader, evaluate_views_fn, args):
    cfg = load_evaluation_config(config_loader, args)
    device = torch.device("cuda")
    model = model_class(cfg.model).to(device)

    cfg.data.model_path = args.output
    scene = Scene(cfg.data, model, shuffle=False, initialize_model=False)
    model.distance_scale = scene.cameras_extent
    cameras = scene.getTestCameras()
    pipe = SimpleNamespace(debug=False)
    background = torch.full((3,), float(cfg.data.white_background), device=device)
    lpips_model = lpips.LPIPS(net=cfg.data.lpips_net).to(device).eval()

    checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=True)
    model.restore_model_state(checkpoint)
    model.eval()
    key = f"ours_{checkpoint['iteration']}"
    train_seconds = checkpoint.get("train_seconds")
    del checkpoint

    previous_results_path = Path(args.output) / "results.json"
    if train_seconds is None and previous_results_path.exists():
        previous_results = json.loads(previous_results_path.read_text(encoding="utf-8"))
        train_seconds = previous_results.get(key, {}).get("train_seconds")

    for output in evaluation_directories(args):
        image_dir = output if args.save_images else None
        results, per_view, decompressed_model, bitstream = evaluate(
            model, cameras, pipe, background, lpips_model,
            cfg.data, evaluate_views_fn, image_dir)
        if train_seconds is not None:
            results["train_seconds"] = train_seconds

        bitstream_path = output / "scene.bin"
        if not args.overwrite:
            backup_existing_output(bitstream_path)
        bitstream_path.write_bytes(bitstream)
        write_evaluation_results(output, key, results, per_view, args.overwrite)
        del decompressed_model, bitstream


if __name__ == "__main__":
    main(CompressedGaussianModel, load_config, evaluate_views, parse_args())
