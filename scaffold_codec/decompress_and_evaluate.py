import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import lpips
import numpy as np
import torch

from scaffold.scene import Scene
from .compress_and_evaluate import backup_existing_output
from .evaluation import evaluate_decoded
from .config import load_config
from .model import CompressedGaussianModel


def parse_args():
    parser = argparse.ArgumentParser(description="Decode a scene bitstream and evaluate test views.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-path", help="Override data.source_path in the config.")
    parser.add_argument("--psnr-per-channel", action=argparse.BooleanOptionalAction)
    parser.add_argument("--lpips-net", choices=("alex", "vgg"))
    parser.add_argument("--bitstream", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=1,
                        help="Number of warmup decodes saved to warmup_N/ (default: 1).")
    parser.add_argument("--save-images", action="store_true", help="Save render/target PNG files.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing result JSON files without backups.")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    return args


@torch.no_grad()
def main(model_class, config_loader):
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The Scaffold rasterizer requires CUDA.")
    cfg = config_loader(args.config)
    if args.source_path is not None:
        cfg.data.source_path = args.source_path
    if args.psnr_per_channel is not None:
        cfg.data.psnr_per_channel = args.psnr_per_channel
    if args.lpips_net is not None:
        cfg.data.lpips_net = args.lpips_net

    bitstream = Path(args.bitstream).read_bytes()
    model = model_class(cfg.model).cuda()
    data = SimpleNamespace(**vars(cfg.data))
    data.model_path = args.output

    pipe = SimpleNamespace(debug=False)
    background = torch.full((3,), float(cfg.data.white_background), device="cuda")
    lpips_model = lpips.LPIPS(net=cfg.data.lpips_net).cuda().eval()

    for run in range(args.warmup + 1):
        output = Path(args.output)
        if run < args.warmup:
            output = output / f"warmup_{run + 1}"
        decompressed = model.decompress(bitstream)
        model.eval()

        if run == 0:
            scene = Scene(data, model, shuffle=False, initialize_model=False, save_metadata=False)
            cameras = scene.getTestCameras()

        output.mkdir(parents=True, exist_ok=True)
        check_output = output / "cross_platform_check"
        check_output.mkdir(exist_ok=True)
        for name, value in decompressed.items():
            if name != "anchor_coords" and "_symbols" not in name:
                continue
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            if isinstance(value, np.ndarray):
                np.save(check_output / f"{name}.npy", value, allow_pickle=False)
        metrics, per_view = evaluate_decoded(
            model, cameras, pipe, background, lpips_model,
            output if args.save_images else None, cfg.data.psnr_per_channel)
        results = {
            **metrics,
            "lpips_net": cfg.data.lpips_net,
            "actual_total_bytes": len(bitstream),
            "actual_total_MB": len(bitstream) / 1_000_000.0,
            "actual_total_MiB": len(bitstream) / (2 << 19),
            "anchors": int(model.anchor.shape[0]),
            **model.codec_times,
        }
        for filename, values in (("results.json", results), ("per_view.json", per_view)):
            path = output / filename
            if not args.overwrite:
                backup_existing_output(path)
            path.write_text(json.dumps({"decompressed": values}, indent=2), encoding="utf-8")
        print(output, flush=True)
        print(json.dumps({"decompressed": results}, indent=2), flush=True)
        del decompressed


if __name__ == "__main__":
    main(CompressedGaussianModel, load_config)
