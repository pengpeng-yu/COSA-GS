import torch
from torch import nn
from torch.nn import functional as F


def make_attribute_heads(channels, n_offsets):
    def head(outputs, *activation):
        return nn.Sequential(nn.Linear(channels, channels), nn.ReLU(),
                             nn.Linear(channels, n_offsets * outputs), *activation)

    opacity, cov, color = head(1, nn.Tanh()), head(7), head(16 * 3)
    with torch.no_grad():
        color[-1].weight.view(n_offsets, 16, 3, channels)[:, 1:].zero_()
        color[-1].bias.view(n_offsets, 16, 3)[:, 1:].zero_()
    return opacity, cov, color


def expand_gaussians(model, anchor, feat, offsets, position_scaling, gaussian_scaling,
                     offset_mask=None, is_training=False):
    neural_opacity = model.mlp_opacity(feat)
    slots = neural_opacity.shape[1]
    selected = neural_opacity > 0
    if offset_mask is not None and not is_training:
        selected &= offset_mask.bool()
    anchor_offset_indices = selected.nonzero(as_tuple=True)
    local_anchor_indices = anchor_offset_indices[0]

    xyz = anchor[local_anchor_indices] + offsets[anchor_offset_indices] * position_scaling[local_anchor_indices]
    cov = model.mlp_cov(feat).reshape(-1, slots, 7)[anchor_offset_indices]
    sh = model.mlp_color(feat).reshape(-1, slots, 16, 3)[anchor_offset_indices]
    scale = gaussian_scaling[local_anchor_indices] * cov[:, :3].sigmoid()
    opacity = neural_opacity[anchor_offset_indices]

    if offset_mask is not None and is_training:
        gate = offset_mask[anchor_offset_indices]
        opacity = opacity * gate
        scale = scale * gate[:, None]

    return (xyz, F.normalize(cov[:, 3:], dim=-1), scale, opacity, sh), neural_opacity, anchor_offset_indices
