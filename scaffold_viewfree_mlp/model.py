import math

import torch

from scaffold.model import GaussianModel
from .attributes import expand_gaussians, make_attribute_heads


class ScaffoldViewFreeMLP(GaussianModel):
    def __init__(self, cfg):
        super().__init__(cfg.anchor_feat_channels, cfg.n_offsets, cfg.physical_voxel_size,
                         cfg.anchor_grid_size, cfg.grow_physical_size_factors,
                         cfg.grow_grid_size_factors, cfg.grow_threshold_factors, ratio=cfg.point_ratio)
        self.mlp_opacity, self.mlp_cov, self.mlp_color = make_attribute_heads(cfg.anchor_feat_channels, cfg.n_offsets)
        if cfg.initial_opacity is not None:
            with torch.no_grad():
                zero_feat = self.mlp_opacity[0].weight.new_zeros(1, self.anchor_feat_channels)
                self.mlp_opacity[-2].bias.add_(math.atanh(cfg.initial_opacity) - self.mlp_opacity[:-1](zero_feat)[0])

    def expand(self, anchors=slice(None)):
        scaling = self._scaling[anchors].exp()
        return expand_gaussians(self, self._anchor[anchors], self._anchor_feat[anchors],
                                self._offset[anchors], scaling[:, :3], scaling[:, 3:])

    @torch.no_grad()
    def update_densification_stats(self, visible, neural_opacity, anchor_offset_indices, info, camera):
        self.opacity_accum[visible, 0] += neural_opacity.clamp_min(0).sum(1)
        self.anchor_demon[visible, 0] += 1
        local_anchor_indices, offset_indices = anchor_offset_indices
        global_slots = visible.nonzero(as_tuple=True)[0][local_anchor_indices] * self.n_offsets + offset_indices
        projected = (info["radii"][0] > 0).all(-1)
        pixel_grad = info["means2d"].grad[0, projected]
        # The mainline densification thresholds use gradients in normalized device coordinates (NDC).
        # Convert gsplat's pixel-space gradients to those units before accumulating them.
        ndc_grad = pixel_grad * pixel_grad.new_tensor([camera.image_width / 2, camera.image_height / 2])
        self.offset_gradient_accum[global_slots[projected], 0] += ndc_grad.norm(dim=-1)
        self.offset_denom[global_slots[projected], 0] += 1
