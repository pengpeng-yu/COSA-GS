import argparse
import json
import subprocess
from pathlib import Path


def parse_evaluation_args(parser):
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-path", help="Override data.source_path in the config.")
    parser.add_argument("--psnr-per-channel", action=argparse.BooleanOptionalAction)
    parser.add_argument("--lpips-net", choices=("alex", "vgg"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=1,
                        help="Number of warmup evaluations saved to warmup_N/ (default: 1).")
    parser.add_argument("--save-images", action="store_true", help="Save render/target PNG files.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Do not back up existing JSON files or bitstreams being written.")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    return args


def load_evaluation_config(config_loader, args):
    cfg = config_loader(args.config)
    if args.source_path is not None:
        cfg.data.source_path = args.source_path
    if args.psnr_per_channel is not None:
        cfg.data.psnr_per_channel = args.psnr_per_channel
    if args.lpips_net is not None:
        cfg.data.lpips_net = args.lpips_net
    return cfg


def evaluation_directories(args):
    root = Path(args.output)
    for run in range(args.warmup + 1):
        output = root / f"warmup_{run + 1}" if run < args.warmup else root
        output.mkdir(parents=True, exist_ok=True)
        yield output


def backup_existing_output(path):
    if not path.exists():
        return
    created = int(subprocess.check_output(["stat", "--format=%W", str(path)], text=True).strip())
    assert created > 0, f"Creation time unavailable for {path}"
    backup = path.with_name(f"{path.stem}_{created}{path.suffix}")
    assert not backup.exists(), f"Backup already exists: {backup}"
    path.rename(backup)
    print(f"Renamed existing file: {path} -> {backup}", flush=True)


def write_evaluation_results(output, key, results, per_view, overwrite):
    for filename, values in (("results.json", results), ("per_view.json", per_view)):
        path = output / filename
        if not overwrite:
            backup_existing_output(path)
        path.write_text(json.dumps({key: values}, indent=2), encoding="utf-8")
    print(output, flush=True)
    print(json.dumps({key: results}, indent=2), flush=True)
