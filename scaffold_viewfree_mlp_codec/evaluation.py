import torch

from scaffold_codec.renderer import prefilter_voxel
from scaffold_viewfree_mlp.evaluation import evaluate_views as evaluate_viewfree_views


@torch.no_grad()
def evaluate_views(model, cameras, pipe, background, lpips_model, image_dir, psnr_per_channel):
    attrs = model.raw_attrs()
    return evaluate_viewfree_views(
        cameras, model, len(model.anchor),
        lambda camera: prefilter_voxel(camera, model, pipe, background, attrs),
        background, lpips_model, image_dir, sh_degree=3, psnr_per_channel=psnr_per_channel)
