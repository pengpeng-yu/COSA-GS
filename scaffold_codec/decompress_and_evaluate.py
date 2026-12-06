import argparse
from pathlib import Path
from types import SimpleNamespace

import lpips
import numpy as np
import torch

from scaffold.scene import Scene
from .config import load_config
from .evaluation import evaluate_decompressed, evaluate_views
from .evaluation_cli import evaluation_directories, load_evaluation_config, parse_evaluation_args, write_evaluation_results
from .model import CompressedGaussianModel


def parse_args():
    parser = argparse.ArgumentParser(description="Decompress a scene bitstream and evaluate test views.")
    parser.add_argument("--bitstream", required=True)
    return parse_evaluation_args(parser)


@torch.no_grad()
def main(model_class, config_loader, evaluate_views_fn, args, *, save_cross_platform_check):
    cfg = load_evaluation_config(config_loader, args)
    bitstream = Path(args.bitstream).read_bytes()
    device = torch.device("cuda")
    model = model_class(cfg.model).to(device)

    cfg.data.model_path = args.output
    scene = Scene(cfg.data, model, shuffle=False, initialize_model=False, save_metadata=False)
    cameras = scene.getTestCameras()
    pipe = SimpleNamespace(debug=False)
    background = torch.full((3,), float(cfg.data.white_background), device=device)
    lpips_model = lpips.LPIPS(net=cfg.data.lpips_net).to(device).eval()

    for output in evaluation_directories(args):
        attributes = model.decompress(bitstream)
        if save_cross_platform_check:
            check_dir = output / "cross_platform_check"
            check_dir.mkdir(exist_ok=True)
            for name, value in attributes.items():
                if name == "anchor_coords" or "_symbols" in name:
                    if isinstance(value, torch.Tensor):
                        value = value.cpu().numpy()
                    np.save(check_dir / f"{name}.npy", value, allow_pickle=False)
        del attributes

        image_dir = output if args.save_images else None
        results, per_view = evaluate_decompressed(
            model, bitstream, cameras, pipe, background, lpips_model,
            cfg.data, evaluate_views_fn, image_dir)
        write_evaluation_results(output, "decompressed", results, per_view, args.overwrite)


if __name__ == "__main__":
    main(CompressedGaussianModel, load_config, evaluate_views, parse_args(), save_cross_platform_check=True)
