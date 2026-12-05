#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch


def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)


def psnr(img1, img2, per_channel):
    dims = (-2, -1) if per_channel else (-3, -2, -1)
    mse = (img1 - img2).square().mean(dim=dims)
    db = 20 * torch.log10(1.0 / torch.sqrt(mse))
    return db.mean(dim=-1) if per_channel else db


@torch.no_grad()
def psnr_8bit(prediction, target, per_channel):
    quantized_prediction = (prediction.clamp(0, 1) * 255).round() / 255
    return psnr(quantized_prediction, target, per_channel)
