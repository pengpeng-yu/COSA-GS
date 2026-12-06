import torch

from scaffold.evaluation import evaluate_rendered_views
from .renderer import bake_gaussians, rasterize


@torch.no_grad()
def evaluate_views(cameras, model, anchor_count, visible_anchors, background, lpips_model,
                   image_dir, sh_degree, psnr_per_channel):
    splats, parents = bake_gaussians(model.expand, anchor_count)

    def render_view(camera):
        visible = visible_anchors(camera)[parents]
        prediction, _ = rasterize(camera, tuple(x[visible] for x in splats), background, sh_degree)
        return prediction

    return evaluate_rendered_views(cameras, render_view, background.device, lpips_model, image_dir, psnr_per_channel)
