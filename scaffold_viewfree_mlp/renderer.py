import gsplat
import torch

from utils.graphics_utils import fov2focal


def rasterize(camera, splats, background, degree=3):
    xyz, rotation, scaling, opacity, sh = splats
    w, h = camera.image_width, camera.image_height
    intrinsics = xyz.new_tensor([[fov2focal(camera.FoVx, w), 0, w / 2],
                                 [0, fov2focal(camera.FoVy, h), h / 2], [0, 0, 1]])
    rgb, _, info = gsplat.rasterization(
        xyz, rotation, scaling, opacity, sh, camera.world_view_transform.T.contiguous()[None],
        intrinsics[None], w, h, sh_degree=degree, near_plane=0.2, packed=False,
        backgrounds=background[None])
    return rgb[0].permute(2, 0, 1), info


def render(camera, model, pipe, background, *, visible_mask, attrs=None, retain_grad=False, degree=3):
    if attrs is None:
        splats, opacity, anchor_offset_indices = model.expand(visible_mask)
    else:
        splats, opacity, anchor_offset_indices = model.expand(visible_mask, attrs)
    prediction, info = rasterize(camera, splats, background, degree)
    result = {"render": prediction, "scaling": splats[2]}
    if retain_grad:
        info["means2d"].retain_grad()
        result.update(neural_opacity=opacity, anchor_offset_indices=anchor_offset_indices, info=info)
    return result


@torch.no_grad()
def bake_gaussians(expand, anchor_count, chunk_size=16384):
    """Keep the parent ID for every positive, active slot, in expansion order."""
    chunks, parents = [], []
    for start in range(0, anchor_count, chunk_size):
        splats, _, (local_anchor_indices, _) = expand(slice(start, start + chunk_size))
        chunks.append(splats)
        parents.append(local_anchor_indices + start)
    return tuple(torch.cat(values) for values in zip(*chunks)), torch.cat(parents)
