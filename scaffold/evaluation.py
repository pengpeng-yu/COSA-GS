import torch
from torchvision.utils import save_image

from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim


def evaluate_image(prediction, target, lpips_model, psnr_per_channel):
    prediction = prediction.clamp(0.0, 1.0)
    quantized_prediction = (prediction * 255).round() / 255
    metrics = {
        "PSNR": psnr(quantized_prediction, target, psnr_per_channel),
        "PSNR_float": psnr(prediction, target, psnr_per_channel),
        "SSIM": ssim(quantized_prediction, target),
        "L1": l1_loss(prediction, target),
        "LPIPS": lpips_model(quantized_prediction.unsqueeze(0), target.unsqueeze(0)).mean(),
    }
    return metrics, quantized_prediction


@torch.no_grad()
def evaluate_rendered_views(cameras, render_view, device, lpips_model, image_dir, psnr_per_channel):
    if image_dir is not None:
        (image_dir / "render").mkdir(parents=True, exist_ok=True)
        (image_dir / "target").mkdir(parents=True, exist_ok=True)
    values = {name: [] for name in ("PSNR", "SSIM", "LPIPS", "PSNR_float", "L1")}
    for index, camera in enumerate(cameras):
        target = camera.original_image.to(device)
        metrics, quantized_prediction = evaluate_image(render_view(camera), target, lpips_model, psnr_per_channel)
        for name, value in metrics.items():
            values[name].append(value)
        if image_dir is not None:
            filename = f"{index:05d}_{camera.image_name}.png"
            save_image(quantized_prediction, image_dir / "render" / filename)
            save_image(target, image_dir / "target" / filename)

    values = {name: torch.stack(samples) for name, samples in values.items()}
    average = {name: samples.mean().item() for name, samples in values.items()}
    average["psnr_per_channel"] = psnr_per_channel
    per_view = {
        camera.image_name: {"PSNR": psnr_value, "SSIM": ssim_value, "LPIPS": lpips_value}
        for camera, psnr_value, ssim_value, lpips_value in
        zip(cameras, values["PSNR"].tolist(), values["SSIM"].tolist(), values["LPIPS"].tolist())
    }
    return average, per_view
