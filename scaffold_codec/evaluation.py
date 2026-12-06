import torch

from scaffold.evaluation import evaluate_rendered_views
from .renderer import prefilter_voxel, render


@torch.no_grad()
def compress_and_decompress(model):
    device = model.anchor.device
    was_training = model.training
    coded_parameters = tuple(parameter for _, parameter in model.coded_model_parameters())
    coded_parameter_state = tuple(parameter.clone() for parameter in coded_parameters)

    bitstream = model.compress()
    decompressed_model = type(model)(model.cfg).to(device)
    decompressed_model.decompress(bitstream)

    for parameter, value in zip(coded_parameters, coded_parameter_state):
        parameter.copy_(value)
    model.train(was_training)
    return decompressed_model, bitstream


@torch.no_grad()
def evaluate_views(model, cameras, pipe, background, lpips_model, image_dir, psnr_per_channel):
    attrs = model.raw_attrs()

    def render_view(camera):
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        return render(camera, model, pipe, background, attrs=attrs, visible_mask=visible)["render"]

    return evaluate_rendered_views(cameras, render_view, background.device, lpips_model, image_dir, psnr_per_channel)


@torch.no_grad()
def evaluate_decompressed(model, bitstream, cameras, pipe, background, lpips_model, data_cfg, evaluate_views_fn, image_dir):
    quality, per_view = evaluate_views_fn(
        model, cameras, pipe, background, lpips_model, image_dir, data_cfg.psnr_per_channel)
    results = {
        **quality,
        "lpips_net": data_cfg.lpips_net,
        "evaluated_test_views": len(cameras),
        "actual_total_bytes": len(bitstream),
        "actual_total_MB": len(bitstream) / 1_000_000,
        "actual_total_MiB": len(bitstream) / 2**20,
        "anchors": model.anchor.shape[0],
        **model.codec_times,
    }
    return results, per_view


@torch.no_grad()
def evaluate(model, cameras, pipe, background, lpips_model, data_cfg, evaluate_views_fn, image_dir=None):
    decompressed_model, bitstream = compress_and_decompress(model)
    results, per_view = evaluate_decompressed(
        decompressed_model, bitstream, cameras, pipe, background, lpips_model,
        data_cfg, evaluate_views_fn, image_dir)
    return {**model.codec_times, **results}, per_view, decompressed_model, bitstream
