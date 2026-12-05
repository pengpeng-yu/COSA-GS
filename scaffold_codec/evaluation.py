import torch
from torchvision.utils import save_image

from .renderer import prefilter_voxel, render
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim


@torch.no_grad()
def encode_decode(model):
    device = model.anchor.device
    was_training = model.training
    coded_parameters = tuple(parameter for _, parameter in model.coded_model_parameters())
    coded_parameter_state = tuple(parameter.clone() for parameter in coded_parameters)
    bitstream = model.compress()
    decoded_model = type(model)(model.cfg).to(device)
    decoded_model.decompress(bitstream)
    for parameter, value in zip(coded_parameters, coded_parameter_state):
        parameter.copy_(value)
    model.train(was_training)
    return decoded_model, bitstream, {**model.codec_times, **decoded_model.codec_times}


@torch.no_grad()
def evaluate_decoded(model, cameras, pipe, background, lpips_model, image_dir, psnr_per_channel):
    device = background.device
    attrs = model.raw_attrs()
    if image_dir is not None:
        (image_dir / "render").mkdir(parents=True, exist_ok=True)
        (image_dir / "target").mkdir(parents=True, exist_ok=True)
    float_psnr = []
    l1 = []
    quantized_psnr = []
    quantized_ssim = []
    quantized_lpips = []
    for index, camera in enumerate(cameras):
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        prediction = render(camera, model, pipe, background,
                            attrs=attrs,
                            visible_mask=visible)["render"].clamp(0.0, 1.0)
        target = camera.original_image.to(device)
        quantized_prediction = (prediction * 255).round() / 255
        if image_dir is not None:
            filename = f"{index:05d}_{camera.image_name}.png"
            save_image(quantized_prediction, image_dir / "render" / filename)
            save_image(target, image_dir / "target" / filename)

        l1.append(l1_loss(prediction, target))
        float_psnr.append(psnr(prediction, target, psnr_per_channel))
        psnr_value = psnr(quantized_prediction, target, psnr_per_channel)
        ssim_value = ssim(quantized_prediction, target)
        lpips_value = lpips_model(
            quantized_prediction.unsqueeze(0), target.unsqueeze(0)).mean()
        quantized_psnr.append(psnr_value)
        quantized_ssim.append(ssim_value)
        quantized_lpips.append(lpips_value)

    quantized_psnr = torch.stack(quantized_psnr)
    quantized_ssim = torch.stack(quantized_ssim)
    quantized_lpips = torch.stack(quantized_lpips)
    per_view = {
        camera.image_name: {"PSNR": psnr_value, "SSIM": ssim_value, "LPIPS": lpips_value}
        for camera, psnr_value, ssim_value, lpips_value in
        zip(cameras, quantized_psnr.tolist(), quantized_ssim.tolist(), quantized_lpips.tolist())
    }
    return {
        "PSNR": quantized_psnr.mean().item(),
        "psnr_per_channel": psnr_per_channel,
        "SSIM": quantized_ssim.mean().item(),
        "LPIPS": quantized_lpips.mean().item(),
        "PSNR_float": torch.stack(float_psnr).mean().item(),
        "L1": torch.stack(l1).mean().item(),
    }, per_view


@torch.no_grad()
def evaluate(model, cameras, pipe, background, lpips_model, max_views, psnr_per_channel,
             evaluate_decoded_fn=evaluate_decoded):
    decoded_model, bitstream, codec_times = encode_decode(model)
    selected_cameras = cameras if max_views is None else cameras[:max_views]
    quality, per_view = evaluate_decoded_fn(
        decoded_model, selected_cameras, pipe, background, lpips_model, None, psnr_per_channel)
    metrics = {
        **quality,
        "evaluated_test_views": len(selected_cameras),
        "actual_total_bytes": len(bitstream),
        "actual_total_MB": len(bitstream) / 1_000_000,
        "actual_total_MiB": len(bitstream) / 2**20,
        "anchors": decoded_model.anchor.shape[0],
        **codec_times,
    }
    return metrics, per_view, decoded_model, bitstream
