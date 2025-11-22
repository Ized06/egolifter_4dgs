# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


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
from typing import Union
import torch
import torch.nn.functional as F

from diff_gaussian_rasterization_feature_depth import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from scene.gaussian_union import GaussianUnion
from utils.sh_utils import eval_sh
from utils.rigid_utils import from_homogenous, to_homogenous
import pdb

def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack((w, x, y, z), dim=-1)

def render(
        viewpoint_camera, 
        pc : GaussianModel | GaussianUnion, 
        pipe, 
        bg_color : torch.Tensor, 
        scaling_modifier = 1.0, 
        override_color = None, 
        render_feature: bool = False,
        d_xyz = None, d_rotation=None, d_scaling=None, is_6dof=False,
    ):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        dim_features=pc.dim_extra if render_feature else 0,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Handle the xyz deformation if given
    if d_xyz is None:
        means3D = pc.get_xyz
    else:
        if is_6dof:
            if torch.is_tensor(d_xyz) is False:
                means3D = pc.get_xyz
            else:
                means3D = from_homogenous(
                    torch.bmm(d_xyz, to_homogenous(pc.get_xyz).unsqueeze(-1)).squeeze(-1))
        else:
            means3D = pc.get_xyz + d_xyz

    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        # print("before d_scaling:", pc.get_scaling.min(), pc.get_scaling.max())
        # scales = pc.get_scaling if d_scaling is None else pc.get_scaling + F.softplus(d_scaling)
        # print("after d_scaling:", scales.min(), scales.max())
        scales = pc.get_scaling
        
        rotations = pc.get_rotation if d_rotation is None else pc.get_rotation + d_rotation
        rotations = F.normalize(rotations, p=2, dim=1)
        # rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    if render_feature:
        features = pc.get_features_extra
    else:
        features = torch.zeros(
            (pc.get_features_extra.shape[0], 0), 
            dtype=pc.get_features.dtype, device=pc.get_features.device)
    
    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, render_features, depth, acc, radii, accum_alpha = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        features = features,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image, # (3, H, W)
            "render_depth": depth, # (H, W)
            "render_acc": acc, # (H, W)
            "render_features": render_features, # (D, H, W)
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "accum_alpha": accum_alpha,
            }

def render_4dgs(viewpoint_camera, 
                pc : GaussianModel, 
                pipe, bg_color : torch.Tensor, 
                scaling_modifier = 1.0, 
                override_color = None, 
                render_feature: bool = False,
                stage="fine",
                def_rot_scale_only=False,
                ):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    
    means3D = pc.get_xyz

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=pc.active_sh_degree,
        dim_features=pc.dim_extra if render_feature else 0,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )
    time = torch.tensor(float(viewpoint_camera.fid)).to(means3D.device).repeat(means3D.shape[0],1)

        

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    
    means2D = screenspace_points
    opacity = pc.get_opacity
    shs = pc.get_features

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation
    if stage == 'coarse':
        means3D_final, scales_final, rotations_final, opacity_final, shs_final = means3D, scales, rotations, opacity, shs
    else:
        if def_rot_scale_only:
            means3D_final, _, rotations_final, _, _ = pc._deformation(means3D, scales, 
                                                                 rotations, opacity, shs,
                                                                 time)
            scales_final, opacity_final, shs_final = scales, opacity, shs
        else:
            means3D_final, scales_final, rotations_final, opacity_final, shs_final = pc._deformation(means3D, scales, 
                                                                    rotations, opacity, shs,
                                                                    time)
    # else:
    #     raise NotImplementedError



    # time2 = get_time()
    # print("asset value:",time2-time1)
    rotations_final = pc.rotation_activation(rotations_final)
    if not def_rot_scale_only:
        scales_final = 0.01 * pc.scaling_activation(scales_final)
        opacity_final = pc.opacity_activation(opacity_final)
    # print(opacity.max())
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    # shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.cuda().repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            pass
    else:
        colors_precomp = override_color

    if render_feature:
        features = pc.get_features_extra
    else:
        features = torch.zeros(
            (pc.get_features_extra.shape[0], 0), 
            dtype=pc.get_features.dtype, device=pc.get_features.device)


    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    # time3 = get_time()
    rendered_image, render_features, depth, acc, radii, accum_alpha = rasterizer(
        means3D = means3D_final,
        means2D = means2D,
        shs = shs_final,
        features = features,
        colors_precomp = colors_precomp,
        opacities = opacity_final,
        scales = scales_final,
        rotations = rotations_final,
        cov3D_precomp = cov3D_precomp)
    # time4 = get_time()
    # print("rasterization:",time4-time3)
    # breakpoint()
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.

    return {"render": rendered_image, # (3, H, W)
            "render_features": render_features, # (D, H, W)
            "render_depth": depth, # (H, W)
            "render_acc": acc, # (H, W)
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "accum_alpha": accum_alpha,
            "scales": scales_final,
            }

def render_4dgs_two_set_id(viewpoint_camera, 
                pc1 : GaussianModel, 
                pc2 : GaussianModel,
                pipe, bg_color : torch.Tensor, 
                scaling_modifier = 1.0, 
                override_color = None, 
                render_feature: bool = False,
                stage="fine",
                def_rot_scale_only=False,
                def_rot_scale_only_r1=False,
                def_rot_scale_only_r2=False,
                ):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(torch.cat([pc1.get_xyz,pc2.get_xyz],dim=0), dtype=pc2.get_xyz.dtype, requires_grad=True, device="cuda")
    screenspace_points_1 = screenspace_points[:pc1.get_xyz.shape[0]]
    screenspace_points_2 = screenspace_points[pc1.get_xyz.shape[0]:]
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    
    means3D_1 = pc1.get_xyz
    means3D_2 = pc2.get_xyz

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=pc1.active_sh_degree,
        dim_features=pc1.dim_extra if render_feature else 1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )
    time_1 = torch.tensor(float(viewpoint_camera.fid)).to(means3D_1.device).repeat(means3D_1.shape[0],1)
    time_2 = torch.tensor(float(viewpoint_camera.fid)).to(means3D_2.device).repeat(means3D_2.shape[0],1)

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    
    means2D_1 = screenspace_points_1
    means2D_2 = screenspace_points_2
    opacity_1 = pc1.get_opacity
    opacity_2 = pc2.get_opacity
    shs_1 = pc1.get_features
    shs_2 = pc2.get_features

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales_1 = None
    scales_2 = None
    rotations_1 = None
    rotations_2 = None
    cov3D_precomp_1 = None
    cov3D_precomp_2 = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp_1 = pc1.get_covariance(scaling_modifier)
        cov3D_precomp_2 = pc2.get_covariance(scaling_modifier)
        cov3D_precomp = torch.cat([cov3D_precomp_1,cov3D_precomp_2],dim=0)
    else:
        scales_1 = pc1.get_scaling
        scales_2 = pc2.get_scaling
        rotations_1 = pc1.get_rotation
        rotations_2 = pc2.get_rotation

    if stage == "coarse":
        means3D_final_1, scales_final_1, rotations_final_1, opacity_final_1, shs_final_1 = means3D_1, scales_1, rotations_1, opacity_1, shs_1
        means3D_final_2, scales_final_2, rotations_final_2, opacity_final_2, shs_final_2 = means3D_2, scales_2, rotations_2, opacity_2, shs_2
    else:
        if def_rot_scale_only:
            means3D_final_1, _, rotations_final_1, _, _ = pc1._deformation(means3D_1, scales_1, 
                                                                 rotations_1, opacity_1, shs_1,
                                                                 time_1)
            means3D_final_2, _, rotations_final_2, _, _ = pc2._deformation(means3D_2, scales_2,
                                                                 rotations_2, opacity_2, shs_2,
                                                                 time_2)
            scales_final_1, opacity_final, shs_final = scales_1, opacity_1, shs_1
            scales_final_2, opacity_final, shs_final = scales_2, opacity_2, shs_2
        else:
            if def_rot_scale_only_r1:
                means3D_final_1, _, rotations_final_1, _, _ = pc1._deformation(means3D_1, scales_1, 
                                                        rotations_1, opacity_1, shs_1,
                                                        time_1)
                scales_final_1, opacity_final_1, shs_final_1 = scales_1, opacity_1, shs_1

            else:
                means3D_final_1, scales_final_1, rotations_final_1, opacity_final_1, shs_final_1 = pc1._deformation(means3D_1, scales_1, 
                                                                    rotations_1, opacity_1, shs_1,
                                                                    time_1)
    
            if def_rot_scale_only_r2:
                means3D_final_2, _, rotations_final_2, _, _ = pc2._deformation(means3D_2, scales_2,
                                                        rotations_2, opacity_2, shs_2,
                                                        time_2)
                scales_final_2, opacity_final_2, shs_final_2 = scales_2, opacity_2, shs_2
            else:
                means3D_final_2, scales_final_2, rotations_final_2, opacity_final_2, shs_final_2 = pc2._deformation(means3D_2, scales_2, 
                                                                    rotations_2, opacity_2, shs_2,
                                                                    time_2)

    # else:
    #     raise NotImplementedError

    # time2 = get_time()
    # print("asset value:",time2-time1)
    rotations_final_1 = pc1.rotation_activation(rotations_final_1)
    rotations_final_2 = pc2.rotation_activation(rotations_final_2)
    if not def_rot_scale_only:
        if not def_rot_scale_only_r1:
            scales_final_1 = 0.01 * pc1.scaling_activation(scales_final_1)
            opacity_final_1 = pc1.opacity_activation(opacity_final_1)
        if not def_rot_scale_only_r2:
            scales_final_2 = 0.01 * pc2.scaling_activation(scales_final_2)
            opacity_final_2 = pc2.opacity_activation(opacity_final_2)

    # print(opacity.max())
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    # shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            pdb.set_trace()
        else:
            pass
    else:
        colors_precomp = override_color

    if render_feature:
        features_1 = pc1.get_features_extra
        features_2 = pc2.get_features_extra
        features = torch.cat([features_1,features_2],dim=0)
    else:
        features_1 = pc1.get_extra_scalar
        features_2 = pc2.get_extra_scalar
        features = torch.cat([features_1,features_2],dim=0)


    means_2D_final = torch.cat([means2D_1,means2D_2],dim=0)
    means3D_final = torch.cat([means3D_final_1,means3D_final_2],dim=0)
    shs_final = torch.cat([shs_final_1,shs_final_2],dim=0)
    opacity_final = torch.cat([opacity_final_1,opacity_final_2],dim=0)
    scales_final = torch.cat([scales_final_1,scales_final_2],dim=0)
    rotations_final = torch.cat([rotations_final_1,rotations_final_2],dim=0)


    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    # time3 = get_time()
    rendered_image, render_features, depth, acc, radii, accum_alpha = rasterizer(
        means3D = means3D_final,
        means2D = means_2D_final,
        shs = shs_final,
        features = features,
        colors_precomp = colors_precomp,
        opacities = opacity_final,
        scales = scales_final,
        rotations = rotations_final,
        cov3D_precomp = cov3D_precomp)
    # time4 = get_time()
    # print("rasterization:",time4-time3)
    # breakpoint()
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.

    return {"render": rendered_image, # (3, H, W)
            "render_features": render_features, # (D, H, W)
            "render_depth": depth, # (H, W)
            "render_acc": acc, # (H, W)
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "accum_alpha": accum_alpha,
            "pc_num":[pc1.get_xyz.shape[0],pc2.get_xyz.shape[0]],
            "extra_scalar_1": pc1.get_extra_scalar,
            "extra_scalar_2": pc2.get_extra_scalar,
            "opacities": opacity_final,
            "rotations": rotations_final,
            "scales": scales_final,
            "points": means3D_final,
            "3d_features": features,
            }


def render_3d4dgs_two_set_id(viewpoint_camera, 
                pc1 : GaussianModel, 
                pc2 : GaussianModel,
                pipe, bg_color : torch.Tensor, 
                scaling_modifier = 1.0, 
                override_color = None, 
                render_feature: bool = False,
                stage="fine",
                def_rot_scale_only=False,
                ):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(torch.cat([pc1.get_xyz,pc2.get_xyz],dim=0), dtype=pc2.get_xyz.dtype, requires_grad=True, device="cuda")
    screenspace_points_1 = screenspace_points[:pc1.get_xyz.shape[0]]
    screenspace_points_2 = screenspace_points[pc1.get_xyz.shape[0]:]
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    
    means3D_1 = pc1.get_xyz
    means3D_2 = pc2.get_xyz

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=pc1.active_sh_degree,
        dim_features=pc1.dim_extra if render_feature else 1,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )
    time_2 = torch.tensor(float(viewpoint_camera.fid)).to(means3D_2.device).repeat(means3D_2.shape[0],1)

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    
    means2D_1 = screenspace_points_1
    means2D_2 = screenspace_points_2
    opacity_1 = pc1.get_opacity
    opacity_2 = pc2.get_opacity
    shs_1 = pc1.get_features
    shs_2 = pc2.get_features

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales_1 = None
    scales_2 = None
    rotations_1 = None
    rotations_2 = None
    cov3D_precomp_1 = None
    cov3D_precomp_2 = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp_1 = pc1.get_covariance(scaling_modifier)
        cov3D_precomp_2 = pc2.get_covariance(scaling_modifier)
        cov3D_precomp = torch.cat([cov3D_precomp_1,cov3D_precomp_2],dim=0)
    else:
        scales_1 = pc1.get_scaling
        scales_2 = pc2.get_scaling
        rotations_1 = pc1.get_rotation
        rotations_2 = pc2.get_rotation


    means3D_final_1, scales_final_1, rotations_final_1, opacity_final_1, shs_final_1 = means3D_1, scales_1, rotations_1, opacity_1, shs_1
    if stage == "coarse":
        means3D_final_2, scales_final_2, rotations_final_2, opacity_final_2, shs_final_2 = means3D_2, scales_2, rotations_2, opacity_2, shs_2
    else:
        if def_rot_scale_only:
            means3D_final_2, _, rotations_final_2, _, _ = pc2._deformation(means3D_2, scales_2,
                                                                 rotations_2, opacity_2, shs_2,
                                                                 time_2)
            scales_final_2, opacity_final, shs_final = scales_2, opacity_2, shs_2
        else:
            means3D_final_2, scales_final_2, rotations_final_2, opacity_final_2, shs_final_2 = pc2._deformation(means3D_2, scales_2, 
                                                                rotations_2, opacity_2, shs_2,
                                                                time_2)


    # print("asset value:",time2-time1)
    rotations_final_1 = pc1.rotation_activation(rotations_final_1)
    rotations_final_2 = pc2.rotation_activation(rotations_final_2)
    if not def_rot_scale_only:
        scales_final_2 = 0.01 * pc2.scaling_activation(scales_final_2)
        opacity_final_2 = pc2.opacity_activation(opacity_final_2)

    # print(opacity.max())
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    # shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            pdb.set_trace()
        else:
            pass
    else:
        colors_precomp = override_color

    if render_feature:
        features_1 = pc1.get_features_extra
        features_2 = pc2.get_features_extra
        features = torch.cat([features_1,features_2],dim=0)
    else:
        features_1 = pc1.get_extra_scalar
        features_2 = pc2.get_extra_scalar
        features = torch.cat([features_1,features_2],dim=0)


    means_2D_final = torch.cat([means2D_1,means2D_2],dim=0)
    means3D_final = torch.cat([means3D_final_1,means3D_final_2],dim=0)
    shs_final = torch.cat([shs_final_1,shs_final_2],dim=0)
    opacity_final = torch.cat([opacity_final_1,opacity_final_2],dim=0)
    scales_final = torch.cat([scales_final_1,scales_final_2],dim=0)
    rotations_final = torch.cat([rotations_final_1,rotations_final_2],dim=0)


    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    # time3 = get_time()
    rendered_image, render_features, depth, acc, radii, accum_alpha = rasterizer(
        means3D = means3D_final,
        means2D = means_2D_final,
        shs = shs_final,
        features = features,
        colors_precomp = colors_precomp,
        opacities = opacity_final,
        scales = scales_final,
        rotations = rotations_final,
        cov3D_precomp = cov3D_precomp)
    # time4 = get_time()
    # print("rasterization:",time4-time3)
    # breakpoint()
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.

    return {"render": rendered_image, # (3, H, W)
            "render_features": render_features, # (D, H, W)
            "render_depth": depth, # (H, W)
            "render_acc": acc, # (H, W)
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "accum_alpha": accum_alpha,
            "pc_num":[pc1.get_xyz.shape[0],pc2.get_xyz.shape[0]],
            "extra_scalar_1": pc1.get_extra_scalar,
            "extra_scalar_2": pc2.get_extra_scalar,
            "opacities": opacity_final,
            "rotations": rotations_final,
            "scales": scales_final,
            "points": means3D_final,
            "3d_features": features,
            }
