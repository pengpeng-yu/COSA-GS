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

import math
import torch
import torch.nn.functional as F
import numpy as np
from utils.general_utils import get_expon_lr_func
from torch import nn
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud


class GaussianModel(nn.Module):
    per_anchor_param_groups = ("anchor", "offset", "anchor_feat", "scaling")

    def setup_functions(self):
        self.scaling_activation = torch.exp
        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self,
                 anchor_feat_channels: int=32,
                 n_offsets: int=5,
                 physical_voxel_size: float=0.01,
                 anchor_grid_size: float=0.01,
                 grow_physical_size_factors=(16, 4, 1),
                 grow_grid_size_factors=(16, 4, 1),
                 grow_threshold_factors=(1, 2, 4),
                 ratio : int = 1,
                 add_opacity_dist : bool = False,
                 add_cov_dist : bool = False,
                 add_color_dist : bool = False,
                 initial_opacity: float | None = None,
                 ):

        super().__init__()
        self.anchor_feat_channels = anchor_feat_channels
        self.n_offsets = n_offsets
        self.physical_voxel_size = physical_voxel_size
        self.anchor_grid_size = anchor_grid_size
        self.grow_physical_size_factors = grow_physical_size_factors
        self.grow_grid_size_factors = grow_grid_size_factors
        self.grow_threshold_factors = grow_threshold_factors

        self.ratio = ratio
        self.add_opacity_dist = add_opacity_dist
        self.add_cov_dist = add_cov_dist
        self.add_color_dist = add_color_dist
        self._anchor = nn.Parameter(torch.empty(0))
        self._offset = nn.Parameter(torch.empty(0))
        self._anchor_feat = nn.Parameter(torch.empty(0))

        self.opacity_accum = torch.empty(0)

        self._scaling = nn.Parameter(torch.empty(0))

        self.offset_gradient_accum = torch.empty(0)
        self.offset_denom = torch.empty(0)

        self.anchor_demon = torch.empty(0)

        self.optimizer = None
        self.train_seconds = 0.0
        self.spatial_lr_scale = 0
        self.setup_functions()

        self.opacity_dist_dim = 1 if self.add_opacity_dist else 0
        opacity_input_channels = anchor_feat_channels + 3 + self.opacity_dist_dim
        self.mlp_opacity = nn.Sequential(
            nn.Linear(opacity_input_channels, anchor_feat_channels),
            nn.ReLU(True),
            nn.Linear(anchor_feat_channels, n_offsets),
            nn.Tanh()
        )
        if initial_opacity is not None:
            with torch.no_grad():
                zero_input = self.mlp_opacity[0].weight.new_zeros(1, opacity_input_channels)
                self.mlp_opacity[-2].bias.add_(math.atanh(initial_opacity) - self.mlp_opacity[:-1](zero_input)[0])

        self.add_cov_dist = add_cov_dist
        self.cov_dist_dim = 1 if self.add_cov_dist else 0
        cov_input_channels = anchor_feat_channels + 3 + self.cov_dist_dim
        self.mlp_cov = nn.Sequential(
            nn.Linear(cov_input_channels, anchor_feat_channels),
            nn.ReLU(True),
            nn.Linear(anchor_feat_channels, 7*self.n_offsets),
        )

        self.color_dist_dim = 1 if self.add_color_dist else 0
        color_input_channels = anchor_feat_channels + 3 + self.color_dist_dim
        self.mlp_color = nn.Sequential(
            nn.Linear(color_input_channels, anchor_feat_channels),
            nn.ReLU(True),
            nn.Linear(anchor_feat_channels, 3*self.n_offsets),
            nn.Sigmoid()
        )

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    def voxelize_sample(self, data=None, voxel_size=0.01):
        return np.unique(np.round(data/voxel_size), axis=0)*voxel_size

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        points = pcd.points[::self.ratio]

        if self.physical_voxel_size <= 0:
            init_points = torch.tensor(points).float().cuda()
            init_dist = distCUDA2(init_points)
            median_dist, _ = torch.kthvalue(init_dist, int(init_dist.shape[0]*0.5))
            self.physical_voxel_size = median_dist.item()
            self.anchor_grid_size = self.physical_voxel_size
            del init_dist
            del init_points
            torch.cuda.empty_cache()

        print(f'Physical voxel_size: {self.physical_voxel_size}')
        print(f'Anchor grid_size: {self.anchor_grid_size}')

        points = self.voxelize_sample(points, voxel_size=self.anchor_grid_size)
        fused_point_cloud = torch.tensor(np.asarray(points)).float().cuda()
        offsets = fused_point_cloud.new_zeros((fused_point_cloud.shape[0], self.n_offsets, 3))
        anchors_feat = fused_point_cloud.new_zeros((fused_point_cloud.shape[0], self.anchor_feat_channels))

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(fused_point_cloud), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 6)

        self._anchor = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._offset = nn.Parameter(offsets.requires_grad_(True))
        self._anchor_feat = nn.Parameter(anchors_feat.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))

    def training_setup(self, training_args, checkpoint=None):
        self.train_cfg = training_args

        if checkpoint is None:
            self.opacity_accum = torch.zeros((self._anchor.shape[0], 1), device="cuda")
            self.offset_gradient_accum = torch.zeros((self._anchor.shape[0]*self.n_offsets, 1), device="cuda")
            self.offset_denom = torch.zeros((self._anchor.shape[0]*self.n_offsets, 1), device="cuda")
            self.anchor_demon = torch.zeros((self._anchor.shape[0], 1), device="cuda")
        else:
            for name, value in checkpoint["training_stats"].items():
                setattr(self, name, value.to(self._anchor.device))

        l = [
            {'params': [self._anchor], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "anchor"},
            {'params': [self._offset], 'lr': training_args.offset_lr_init * self.spatial_lr_scale, "name": "offset"},
            {'params': [self._anchor_feat], 'lr': training_args.feat_lr, "name": "anchor_feat"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},

            {'params': self.mlp_opacity.parameters(), 'lr': training_args.mlp_opacity_lr_init, "name": "mlp_opacity"},
            {'params': self.mlp_cov.parameters(), 'lr': training_args.mlp_cov_lr_init, "name": "mlp_cov"},
            {'params': self.mlp_color.parameters(), 'lr': training_args.mlp_color_lr_init, "name": "mlp_color"},
        ]
        self.optimizer = torch.optim.Adam(
            l, lr=0.0, betas=(0.9, 0.999), eps=1.0e-15)
        self.anchor_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    max_steps=training_args.iterations)
        self.offset_scheduler_args = get_expon_lr_func(lr_init=training_args.offset_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.offset_lr_final*self.spatial_lr_scale,
                                                    max_steps=training_args.iterations)

        self.mlp_opacity_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_opacity_lr_init,
                                                    lr_final=training_args.mlp_opacity_lr_final,
                                                    max_steps=training_args.iterations)

        self.mlp_cov_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_cov_lr_init,
                                                    lr_final=training_args.mlp_cov_lr_final,
                                                    max_steps=training_args.iterations)

        self.mlp_color_scheduler_args = get_expon_lr_func(lr_init=training_args.mlp_color_lr_init,
                                                    lr_final=training_args.mlp_color_lr_final,
                                                    max_steps=training_args.iterations)
        if checkpoint is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "offset":
                lr = self.offset_scheduler_args(iteration)
                param_group['lr'] = float(lr)
            if param_group["name"] == "anchor":
                lr = self.anchor_scheduler_args(iteration)
                param_group['lr'] = float(lr)
            if param_group["name"] == "mlp_opacity":
                lr = self.mlp_opacity_scheduler_args(iteration)
                param_group['lr'] = float(lr)
            if param_group["name"] == "mlp_cov":
                lr = self.mlp_cov_scheduler_args(iteration)
                param_group['lr'] = float(lr)
            if param_group["name"] == "mlp_color":
                lr = self.mlp_color_scheduler_args(iteration)
                param_group['lr'] = float(lr)

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] not in self.per_anchor_param_groups:
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            new_parameter = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0))
            stored_state = self.optimizer.state.pop(group["params"][0], None)
            if stored_state is not None:
                zeros = torch.zeros_like(extension_tensor)
                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], zeros), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], zeros), dim=0)
                self.optimizer.state[new_parameter] = stored_state

            group["params"][0] = new_parameter
            optimizable_tensors[group["name"]] = new_parameter

        return optimizable_tensors

    def update_densification_stats(self, viewspace_point_tensor, opacity, update_filter, offset_selection_mask, anchor_visible_mask):
        visible_anchor_indices = anchor_visible_mask.nonzero(as_tuple=True)[0]
        opacity = opacity.detach().view(-1, self.n_offsets).clamp_min(0)
        self.opacity_accum[visible_anchor_indices] += opacity.sum(dim=1, keepdim=True)
        self.anchor_demon[visible_anchor_indices] += 1

        # Map projected offsets back through opacity selection and anchor visibility.
        projected_indices = update_filter.nonzero(as_tuple=True)[0]
        visible_offset_indices = offset_selection_mask.nonzero(as_tuple=True)[0][projected_indices]
        parent_indices = visible_anchor_indices[visible_offset_indices // self.n_offsets]
        global_offset_indices = parent_indices * self.n_offsets + visible_offset_indices % self.n_offsets

        grad_norm = torch.norm(viewspace_point_tensor.grad[projected_indices, :2], dim=-1, keepdim=True)
        self.offset_gradient_accum[global_offset_indices] += grad_norm
        self.offset_denom[global_offset_indices] += 1

    def prune_anchor_optimizer(self, keep_indices):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] not in self.per_anchor_param_groups:
                continue

            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"].index_select(0, keep_indices)
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"].index_select(0, keep_indices)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(group["params"][0].index_select(0, keep_indices).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state
            else:
                group["params"][0] = nn.Parameter(group["params"][0].index_select(0, keep_indices).requires_grad_(True))

            if group["name"] == "scaling":
                group["params"][0][:, 3:].clamp_max_(0.05)
            optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def prune_anchor(self, keep_indices):
        optimizable_tensors = self.prune_anchor_optimizer(keep_indices)

        self._anchor = optimizable_tensors["anchor"]
        self._offset = optimizable_tensors["offset"]
        self._anchor_feat = optimizable_tensors["anchor_feat"]
        self._scaling = optimizable_tensors["scaling"]

    def anchor_growing(self, grads, threshold, offset_mask):
        ##
        initial_anchor_count = self._anchor.shape[0]
        for i, (physical_size_factor, grid_size_factor) in enumerate(zip(
            self.grow_physical_size_factors, self.grow_grid_size_factors
        )):
            # update threshold
            cur_threshold = threshold * self.grow_threshold_factors[i]
            # mask from grad threshold
            candidate_mask = (grads >= cur_threshold)
            candidate_mask &= offset_mask

            # random pick
            candidate_mask &= torch.rand_like(grads) > 0.5 ** (i + 1)
            if i > 0 and self._anchor.shape[0] == initial_anchor_count:
                continue

            cur_grid_size = self.anchor_grid_size * grid_size_factor
            cur_physical_size = (
                self.physical_voxel_size * physical_size_factor)

            grid_coords = torch.round(self._anchor / cur_grid_size).int()

            candidate_indices = candidate_mask.nonzero(as_tuple=True)[0]
            parent_indices = candidate_indices // self.n_offsets
            position_scaling = self.scaling_activation(self._scaling[parent_indices, :3])
            selected_xyz = self._anchor[parent_indices] + self._offset.view(-1, 3)[candidate_indices] * position_scaling
            selected_grid_coords = torch.round(
                selected_xyz / cur_grid_size).int()

            selected_grid_coords_unique, inverse_indices = torch.unique(selected_grid_coords, return_inverse=True, dim=0)

            _, grid_indices, grid_counts = torch.unique(
                torch.cat((grid_coords, selected_grid_coords_unique)), dim=0, return_inverse=True, return_counts=True)
            new_grid_mask = grid_counts[grid_indices[grid_coords.shape[0]:]] == 1
            candidate_anchor = (
                selected_grid_coords_unique[new_grid_mask] * cur_grid_size)

            if candidate_anchor.shape[0] > 0:
                new_scaling = candidate_anchor.new_full((candidate_anchor.shape[0], 6), cur_physical_size).log_()

                new_feat = self._anchor_feat[parent_indices]

                feature_shape = (selected_grid_coords_unique.shape[0], new_feat.shape[1])
                pooled_feat = new_feat.new_full(feature_shape, -torch.inf)
                pooled_feat.scatter_reduce_(
                    0, inverse_indices[:, None].expand_as(new_feat), new_feat,
                    reduce="amax", include_self=True)
                new_feat = pooled_feat[new_grid_mask]

                new_offsets = candidate_anchor.new_zeros((candidate_anchor.shape[0], self.n_offsets, 3))

                d = {
                    "anchor": candidate_anchor,
                    "scaling": new_scaling,
                    "anchor_feat": new_feat,
                    "offset": new_offsets,
                }

                temp_anchor_demon = torch.cat([self.anchor_demon, torch.zeros([candidate_anchor.shape[0], 1], device='cuda').float()], dim=0)
                del self.anchor_demon
                self.anchor_demon = temp_anchor_demon

                temp_opacity_accum = torch.cat([self.opacity_accum, torch.zeros([candidate_anchor.shape[0], 1], device='cuda').float()], dim=0)
                del self.opacity_accum
                self.opacity_accum = temp_opacity_accum

                torch.cuda.empty_cache()

                optimizable_tensors = self.cat_tensors_to_optimizer(d)
                self._anchor = optimizable_tensors["anchor"]
                self._scaling = optimizable_tensors["scaling"]
                self._anchor_feat = optimizable_tensors["anchor_feat"]
                self._offset = optimizable_tensors["offset"]

    def adjust_anchor(
        self, check_interval=100, success_threshold=0.8,
        grad_threshold=0.0002, min_opacity=0.005,
    ):
        # # adding anchors
        grads = self.offset_gradient_accum / self.offset_denom # [N*k, 1]
        grads[grads.isnan()] = 0.0
        grads_norm = grads.squeeze(-1)
        offset_mask = (self.offset_denom > check_interval*success_threshold*0.5).squeeze(dim=1)

        self.anchor_growing(grads_norm, grad_threshold, offset_mask)

        self.offset_denom[offset_mask] = 0
        self.offset_gradient_accum[offset_mask] = 0

        num_new_offsets = self._anchor.shape[0] * self.n_offsets - self.offset_denom.shape[0]
        if num_new_offsets > 0:
            self.offset_denom = F.pad(self.offset_denom, (0, 0, 0, num_new_offsets))
            self.offset_gradient_accum = F.pad(self.offset_gradient_accum, (0, 0, 0, num_new_offsets))

        # # prune anchors
        # The official threshold assumes ten offsets. Scale it so changing the
        # global offset count does not implicitly make anchor pruning harsher.
        prune_threshold = min_opacity * (self.n_offsets / 10)
        prune_mask = (
            self.opacity_accum < prune_threshold * self.anchor_demon
        ).squeeze(dim=1)
        anchors_mask = (self.anchor_demon > check_interval*success_threshold).squeeze(dim=1) # [N, 1]
        prune_mask = torch.logical_and(prune_mask, anchors_mask) # [N]
        keep_indices = (~prune_mask).nonzero(as_tuple=True)[0]

        self.offset_denom = self.offset_denom.view(-1, self.n_offsets).index_select(0, keep_indices).view(-1, 1)
        self.offset_gradient_accum = (
            self.offset_gradient_accum.view(-1, self.n_offsets).index_select(0, keep_indices).view(-1, 1))

        # update opacity accum
        self.opacity_accum[anchors_mask] = 0
        self.anchor_demon[anchors_mask] = 0

        self.opacity_accum = self.opacity_accum.index_select(0, keep_indices)
        self.anchor_demon = self.anchor_demon.index_select(0, keep_indices)

        if prune_mask.shape[0] > 0:
            self.prune_anchor(keep_indices)

    def checkpoint_dict(self, iteration):
        return {
            "iteration": iteration,
            "train_seconds": self.train_seconds,
            "spatial_lr_scale": float(self.spatial_lr_scale),
            "physical_voxel_size": float(self.physical_voxel_size),
            "anchor_grid_size": float(self.anchor_grid_size),
            "model_state": self.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "training_stats": {
                name: getattr(self, name)
                for name in ("opacity_accum", "offset_gradient_accum", "offset_denom", "anchor_demon")
                if iteration < self.train_cfg.update_until},
        }

    def restore_model_state(self, checkpoint):
        if "optimizer_state" not in checkpoint:
            raise ValueError("A converted Scaffold initialization has no optimizer state for resuming training.")
        self.train_seconds = checkpoint["train_seconds"]
        self.spatial_lr_scale = checkpoint["spatial_lr_scale"]
        self.physical_voxel_size = checkpoint["physical_voxel_size"]
        self.anchor_grid_size = checkpoint["anchor_grid_size"]
        model_state = checkpoint["model_state"]
        device = self.mlp_opacity[0].weight.device
        for name in ("_anchor", "_offset", "_anchor_feat", "_scaling"):
            setattr(self, name, nn.Parameter(torch.empty_like(model_state[name], device=device)))
        self.load_state_dict(model_state)
