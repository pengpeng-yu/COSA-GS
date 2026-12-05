import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import lpips
import torch

from .config import load_config
from .evaluation import encode_decode, evaluate_decoded
from .model import CompressedGaussianModel
from scaffold.scene import Scene


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compress, decompress, and render a checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-path", help="Override data.source_path in the config.")
    parser.add_argument("--psnr-per-channel", action=argparse.BooleanOptionalAction)
    parser.add_argument("--lpips-net", choices=("alex", "vgg"))
    parser.add_argument("--checkpoint", dest="checkpoint_path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=1,
                        help="Number of warmup encode-decode evaluations saved to warmup_N/ (default: 1).")
    parser.add_argument("--save-images", action="store_true",
                        help="Save render/target PNG files.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing bitstream and result JSON files without backups.")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    return args


def backup_existing_output(path):
    if not path.exists():
        return
    created = int(subprocess.check_output(["stat", "--format=%W", str(path)], text=True).strip())
    assert created > 0, f"Creation time unavailable for {path}"
    backup = path.with_name(f"{path.stem}_{created}{path.suffix}")
    assert not backup.exists(), f"Backup already exists: {backup}"
    path.rename(backup)
    print(f"Renamed existing file: {path} -> {backup}", flush=True)


@torch.no_grad()
def main(model_class, config_loader, args):
    output = Path(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("The Scaffold rasterizer requires CUDA.")
    cfg = config_loader(args.config)
    if args.source_path is not None:
        cfg.data.source_path = args.source_path
    if args.psnr_per_channel is not None:
        cfg.data.psnr_per_channel = args.psnr_per_channel
    if args.lpips_net is not None:
        cfg.data.lpips_net = args.lpips_net

    model = model_class(cfg.model).cuda()
    data = SimpleNamespace(**vars(cfg.data))
    data.model_path = args.output
    scene = Scene(data, model, shuffle=False, initialize_model=False)
    model.distance_scale = scene.cameras_extent
    checkpoint = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
    model.restore_model_state(checkpoint)
    model.eval()
    cameras = scene.getTestCameras()
    key = f"ours_{checkpoint['iteration']}"
    train_seconds = checkpoint.get("train_seconds")
    previous_results_path = output / "results.json"
    if train_seconds is None and previous_results_path.exists():
        previous_results = json.loads(previous_results_path.read_text(encoding="utf-8"))
        train_seconds = previous_results.get(key, {}).get("train_seconds")
    del checkpoint

    pipe = SimpleNamespace(debug=False)
    background = torch.full((3,), float(cfg.data.white_background), device="cuda")
    lpips_model = lpips.LPIPS(net=cfg.data.lpips_net).cuda().eval()

    for run in range(args.warmup + 1):
        output = Path(args.output)
        if run < args.warmup:
            output = output / f"warmup_{run + 1}"
        output.mkdir(parents=True, exist_ok=True)
        decoded_model, bitstream, codec_times = encode_decode(model)
        stream_path = output / "scene.bin"
        if not args.overwrite:
            backup_existing_output(stream_path)
        stream_path.write_bytes(bitstream)

        metrics, per_view = evaluate_decoded(
            decoded_model, cameras, pipe, background, lpips_model,
            output if args.save_images else None, cfg.data.psnr_per_channel)

        results = {
            **metrics,
            "lpips_net": cfg.data.lpips_net,
            "actual_total_bytes": len(bitstream),
            "actual_total_MB": len(bitstream) / 1_000_000.0,
            "actual_total_MiB": len(bitstream) / (2 << 19),
            "anchors": int(decoded_model.anchor.shape[0]),
            **codec_times,
        }
        if train_seconds is not None:
            results["train_seconds"] = train_seconds
        for filename, values in (("results.json", results), ("per_view.json", per_view)):
            path = output / filename
            if not args.overwrite:
                backup_existing_output(path)
            path.write_text(json.dumps({key: values}, indent=2), encoding="utf-8")
        print(output, flush=True)
        print(json.dumps({key: results}, indent=2), flush=True)
        del decoded_model


if __name__ == "__main__":
    main(CompressedGaussianModel, load_config, parse_args())
