# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings
import os
from argparse import Namespace
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import wandb

import lightning as L
from lightning.pytorch.utilities.types import STEP_OUTPUT
from omegaconf import DictConfig
from sklearn.decomposition import PCA

from scene.dataset_readers import BasicPointCloud, storePly, add_points
from scene import Scene

# Switch to gsplat implementation
# from gaussian_renderer.gsplat import render
from gaussian_renderer import render_4dgs, render_4dgs_two_set_id
from scene.gaussian_model_4dgs import GaussianModel4DScalar
from scene.dataset_readers import BasicPointCloud, storePly, add_points

from utils.loss_utils import l1_loss, l2_loss, ssim, EdgeLoss, scale_invariant_depth_loss
from utils.image_utils import psnr
from utils.vis import concate_images_vis, feat_image_to_pca_vis
from utils.system_utils import searchForMaxIteration
from utils.general_utils import to_scalar
from utils.depth_utils import metric_depth_to_z_value_depth, get_disparity_smoothness
import pdb


def sample_human_points(human_p_t, human_p_t1, N_sample=3000):
    """
    Safe sampling from human points after masking.

    Args:
        human_p_t: (M, 3) tensor (M = number of human points)
        human_p_t1: (M, 3) tensor
        N_sample: desired sample size

    Returns:
        human_p_t_sampled, human_p_t1_sampled
    """
    M = human_p_t.shape[0]

    if M == 0:
        # No human points, return empty
        return human_p_t, human_p_t1

    if N_sample >= M:
        idx = torch.arange(M, device=human_p_t.device)
    else:
        idx = torch.randperm(M, device=human_p_t.device)[:N_sample]

    human_p_t_sampled = human_p_t[idx]
    human_p_t1_sampled = human_p_t1[idx]

    return human_p_t_sampled, human_p_t1_sampled


def local_rigidity_loss(positions_t, positions_t1, k=8):
    """
    Local rigidity loss after sampling.
    Assumes input points are already sampled.

    Args:
        positions_t: (M, 3) tensor (positions at frame t)
        positions_t1: (M, 3) tensor (positions at frame t+1)
        k: number of nearest neighbors

    Returns:
        loss_local: scalar loss
    """
    M = positions_t.shape[0]

    if M == 0:
        return torch.tensor(0.0, device=positions_t.device)

    # Step 1: Pairwise distances at t and t+1
    dists_t = torch.cdist(positions_t, positions_t)   # (M, M)
    dists_t1 = torch.cdist(positions_t1, positions_t1) # (M, M)

    # Step 2: k nearest neighbors (excluding self)
    knn_dists, knn_indices = torch.topk(dists_t, k=k+1, largest=False)  # (M, k+1)
    knn_indices = knn_indices[:, 1:]  # Remove self-neighbor

    # Step 3: Gather local distances
    local_dists_t = torch.gather(dists_t, 1, knn_indices)    # (M, k)
    local_dists_t1 = torch.gather(dists_t1, 1, knn_indices)  # (M, k)

    # Step 4: MSE between local distances
    loss_local = ((local_dists_t - local_dists_t1) ** 2).mean()

    return loss_local


def procrustes_alignment(X, Y):
    X_mean = X.mean(dim=0, keepdim=True)
    Y_mean = Y.mean(dim=0, keepdim=True)
    X_centered = X - X_mean
    Y_centered = Y - Y_mean

    H = X_centered.T @ Y_centered  # (3, 3)
    U, S, Vt = torch.linalg.svd(H)

    # Compute rotation
    R = Vt.T @ U.T

    # Handle reflection (det(R) < 0)
    det = torch.det(R)
    reflect_mask = det < 0
    if reflect_mask:
        # Create a new Vt_reflected without in-place op
        Vt_reflected = Vt.clone()
        Vt_reflected[-1, :] *= -1
        R = Vt_reflected.T @ U.T

    t = Y_mean - X_mean @ R.T

    return R, t

def compute_recon_metrics(image, gt_image, mask = None):
    L_l1 = l1_loss(image, gt_image, mask=mask).mean().double()
    L_l2 = l2_loss(image, gt_image, mask=mask).mean().double()
    metric_psnr = psnr(image, gt_image, mask=mask).mean().double()
    
    metrics = {
        "L_l1": L_l1,
        "L_l2": L_l2,
        "psnr": metric_psnr,
    }
    
    return metrics

class Gaussian4DTwoSetID(L.LightningModule):
    def __init__(self, cfg: DictConfig, scene: Scene=None):
        super().__init__()
        self.cfg = cfg
            
        bg_color = [1, 1, 1] if cfg.model.white_background else [0, 0, 0]
        self.background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        
        # Init the Gaussians Model
        self.gaussians = GaussianModel4DScalar(
            self.cfg.model.sh_degree,
            self.cfg.model,
            self.cfg.model.dim_extra,
        )

        self.gaussians_non_rigid = GaussianModel4DScalar(
            self.cfg.model.sh_degree,
            self.cfg.model,
            self.cfg.model.dim_extra,
        )
        
        self.scene = scene
        
        self.contrast_manager = scene.contrast_manager if scene is not None else None
        self.use_contrast = self.contrast_manager is not None and self.contrast_manager.in_use
        self.edge_loss = EdgeLoss()

        xyz_max = scene.scene_info.point_cloud.points.max(axis=0)
        xyz_min = scene.scene_info.point_cloud.points.min(axis=0)
        if self.cfg.model.add_points:
            print("add points.")
            # breakpoint()
            scene_info = scene_info._replace(point_cloud=add_points(scene_info.point_cloud, xyz_max=xyz_max, xyz_min=xyz_min))
        

        point_cloud_id = np.zeros(np.asarray(scene.scene_info.point_cloud.points).shape[0])
        scene.scene_info.rigid_point_cloud_ids = point_cloud_id
        self.gaussians._deformation.deformation_net.set_aabb(xyz_max,xyz_min)
        self.gaussians_non_rigid._deformation.deformation_net.set_aabb(xyz_max,xyz_min)

        self.automatic_optimization = False
            
    def save_point_cloud(self, save_path: str):
        self.gaussians.save_ply(save_path)
        
    def init_gaussians_size_from_state_dict(self, state_dict: Dict[str, Any]):
        for k, v in state_dict.items():
            if k.endswith("._xyz"):
                module = self
                for name in k.split(".")[:-1]:
                    module = getattr(module, name)
                assert isinstance(module, GaussianModel4DScalar)
                module.create_from_size(v.shape[0])

                # Additionally handle the buffer tensors, which could be of a different sizes
                module_name = ".".join(k.split(".")[:-1])
                for name in ["denom", "xyz_gradient_accum"]:
                    buffer_state_dict = state_dict[f"{module_name}.{name}"]
                    setattr(module, name, torch.zeros_like(buffer_state_dict))
                
    
    def init_or_load_gaussians(
        self,
        init_point_cloud: BasicPointCloud,
        init_point_cloud_2: BasicPointCloud,
        spatial_lr_scale: float,
        model_path: str, 
        load_iteration: int = None,
    ):
        loaded_iter = None
        if load_iteration:
            if load_iteration == -1:
                loaded_iter = searchForMaxIteration(os.path.join(model_path, "point_cloud"))
            else:
                loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(loaded_iter))

        if loaded_iter:
            self.gaussians.load_ply(os.path.join(model_path,
                                            "point_cloud",
                                            "iteration_" + str(loaded_iter),
                                            "point_cloud.ply"),
                                og_number_points=len(init_point_cloud.points))
        else:
            self.gaussians.create_from_pcd(init_point_cloud, spatial_lr_scale)
            self.gaussians_non_rigid.create_from_pcd(init_point_cloud_2, spatial_lr_scale)
            
        if not loaded_iter:
            storePly(
                os.path.join(model_path, "input.ply"), 
                init_point_cloud.points,
                init_point_cloud.colors * 255,
            )
            
            
    def setup(self, stage: str):
        '''
        Set up the trainable parameters and optimizer for the GaussianModel
        setup() ensures this is called before configure_optimizers()
        '''
        if stage == "fit":
            # Create and set up the output folder
            print("Output folder: {}".format(self.cfg.scene.model_path))
            os.makedirs(self.cfg.scene.model_path, exist_ok = True)
            
            # Save configs. TODO: Change this to a yaml file
            cfg_args_save_path = os.path.join(self.cfg.scene.model_path, "cfg_args")
            if not os.path.exists(cfg_args_save_path):
                with open(cfg_args_save_path, 'w') as cfg_log_f:
                    cfg_log_f.write(str(Namespace(**vars(self.cfg))))
            
            print("Setting up for training")
            self.gaussians.training_setup(self.cfg.opt)
            self.gaussians_non_rigid.training_setup(self.cfg.opt)
            
            
    def on_train_start(self) -> None:
        '''
        Log scene information, the initial point cloud and camera positions
        '''
        if self.scene is not None:
            if self.cfg.log_cam_stats:
                # Log the statistics of the scene
                logs = self.scene.get_scene_cam_time()
                for log in logs: wandb.log(log, commit=True)
            
            # Log the point cloud with the training camera positions
            point_cloud = self.scene.scene_info.point_cloud.points # (M, 3)
            point_cloud = np.concatenate([point_cloud, np.ones_like(point_cloud) * 128], axis=1) # (M, 6), color with gray
            
            camera_poses = self.scene.get_camera_poses() # (N, 4, 4)
            camera_points = camera_poses[:, :3, 3] # (N, 3)
            camera_points = np.concatenate([camera_points, np.ones_like(camera_points) * np.array([[255,0,0]])], axis=1) # (N, 6), color with red
            point_cloud = np.concatenate([point_cloud, camera_points], axis=0) # (M+N, 6)
        else:
            # Log the gaussian point cloud as is
            point_cloud = self.gaussians.get_xyz.detach().cpu().numpy()  # (N, 3)
            rgb = (self.gaussians.get_rgb().detach().cpu().squeeze().numpy() * 255).round()  # (N, 3)
            point_cloud = np.concatenate([point_cloud, rgb], axis=1) # (N, 6)
        
        # The Chirality of wandb visualizer is different from open3d, so we need to flip one of the axis
        point_cloud[:, 1] *= -1

        point_scene = wandb.Object3D({
            "type": "lidar/beta",
            "points": point_cloud
        })
        wandb.log({"gaussian_vis/init_point_cloud": point_scene}, commit=True)
        
        self.train_iter = 0
        
        
    def on_train_end(self) -> None:
        '''
        Log the final point cloud
        '''
        final_point_cloud = self.gaussians.get_xyz.detach().cpu().numpy()  # (N, 3)
        final_rgb = (self.gaussians.get_rgb().detach().cpu().squeeze().numpy() * 255).round()  # (N, 3)
        final_point_cloud = np.concatenate([final_point_cloud, final_rgb], axis=1) # (N, 6)
        final_point_cloud[:, 1] *= -1
        point_scene = wandb.Object3D({
            "type": "lidar/beta",
            "points": final_point_cloud
        })
        wandb.log({"gaussian_vis/final_point_cloud": point_scene}, commit=True)


    def forward(
        self, 
        viewpoint_cam, 
        render_feature=False, 
        fid=None,
        scaling_modifier=1.0,
        stage='fine',
        train=False,
    ):
        '''
        Render the scene from the viewpoint_cam
        '''
        if fid is not None:
            warnings.warn("fid is passed in, but it will be ignored in VanillaGaussian.forward()!")
            
        render_pkg_1 = render_4dgs_two_set_id(
            viewpoint_cam, 
            self.gaussians, 
            self.gaussians_non_rigid,
            self.cfg.pipe, 
            self.background, 
            scaling_modifier=scaling_modifier,
            render_feature=True,
            stage=stage,
            def_rot_scale_only=self.cfg.model.def_rot_scale_only,
            def_rot_scale_only_r1=self.cfg.model.def_rot_scale_only_r1,
            def_rot_scale_only_r2=self.cfg.model.def_rot_scale_only_r2,
        )

        render_pkg_3 = render_4dgs_two_set_id(
            viewpoint_cam, 
            self.gaussians, 
            self.gaussians_non_rigid,
            self.cfg.pipe, 
            self.background, 
            scaling_modifier=scaling_modifier,
            render_feature=False,
            stage=stage,
            def_rot_scale_only=self.cfg.model.def_rot_scale_only,
            def_rot_scale_only_r1=self.cfg.model.def_rot_scale_only_r1,
            def_rot_scale_only_r2=self.cfg.model.def_rot_scale_only_r2,
        )

        render_pkg_1_1 = render_4dgs(
            viewpoint_cam, 
            self.gaussians_non_rigid,
            self.cfg.pipe, 
            self.background, 
            scaling_modifier=scaling_modifier,
            render_feature=True,
            stage=stage,
            def_rot_scale_only=self.cfg.model.def_rot_scale_only_r2,
        )

        time_diff_rs = 0.001
        if self.cfg.model.return_time_diff:

            new_view_cam = viewpoint_cam.copy()
            # new_view_cam = viewpoint_cam
            time_value = new_view_cam.fid
            time_disturbance_init = (torch.rand(1) - 0.5) * 2
            time_disturbance = time_disturbance_init * time_diff_rs
            time_disturbance = time_disturbance.item()
            time_disturbed = time_value + time_disturbance
            time_disturbed =  np.clip(time_disturbed, 0, 1)
            new_view_cam.fid = time_disturbed


            render_pkg_4 = render_4dgs_two_set_id(
                new_view_cam, 
                self.gaussians, 
                self.gaussians_non_rigid,
                self.cfg.pipe, 
                self.background, 
                scaling_modifier=scaling_modifier,
                render_feature=True,
                stage=stage,
                def_rot_scale_only=self.cfg.model.def_rot_scale_only,
                def_rot_scale_only_r1=self.cfg.model.def_rot_scale_only_r1,
                def_rot_scale_only_r2=self.cfg.model.def_rot_scale_only_r2,
            )
            opacity_1 = render_pkg_1['opacities']
            opacity_2 = render_pkg_4['opacities']
            rotation_1 = render_pkg_1['rotations']
            rotation_2 = render_pkg_4['rotations']
            # scale_1 = render_pkg_1['scales']
            # scale_2 = render_pkg_4['scales']
            points_1 = render_pkg_1['points']
            points_2 = render_pkg_4['points']
            feature_3D_1 = render_pkg_1['3d_features']
            feature_3D_2 = render_pkg_4['3d_features']
            render_feature_2 = render_pkg_4['render_features']

        render_pkg_2 = render_4dgs(
            viewpoint_cam,
            self.gaussians_non_rigid,
            self.cfg.pipe,
            self.background,
            scaling_modifier=scaling_modifier,
            render_feature=True,
            stage =stage,
            def_rot_scale_only=self.cfg.model.def_rot_scale_only_r2,
        )

        render_pkg = {}
        render_pkg['render_1'] = render_pkg_1['render']
        render_pkg['render_2'] = render_pkg_2['render']
        render_pkg['render_features_1'] = render_pkg_1['render_features']
        render_pkg['render_features_2'] = render_pkg_2['render_features']
        render_pkg['render_features_3']  = render_pkg_3['render_features']
        render_pkg['render_features_4']  = render_pkg_1_1['render_features']
        render_pkg['render_features_5'] = render_feature_2
        render_pkg['render_depth_1'] = render_pkg_1['render_depth']
        render_pkg['render_depth_2'] = render_pkg_2['render_depth']
        render_pkg['render_acc_1'] = render_pkg_1['render_acc']
        render_pkg['render_acc_2'] = render_pkg_2['render_acc']
        render_pkg['viewspace_points_1'] = render_pkg_1['viewspace_points']
        render_pkg['viewspace_points_2'] = render_pkg_2['viewspace_points']
        render_pkg['visibility_filter_1'] = render_pkg_1['visibility_filter']
        render_pkg['visibility_filter_2'] = render_pkg_2['visibility_filter']
        render_pkg['radii_1'] = render_pkg_1['radii']
        render_pkg['radii_2'] = render_pkg_2['radii']
        render_pkg['extra_scalar_1'] = render_pkg_3['extra_scalar_1']
        if self.cfg.model.return_time_diff:
            render_pkg['opacity_1'] = opacity_1
            render_pkg['opacity_2'] = opacity_2
            render_pkg['rotation_1'] = rotation_1
            render_pkg['rotation_2'] = rotation_2
            render_pkg['points_1'] = points_1
            render_pkg['points_2'] = points_2
            render_pkg['feature_1'] = feature_3D_1
            render_pkg['feature_2'] = feature_3D_2
        return render_pkg
    
    
    def on_train_batch_start(self, batch: Any, batch_idx: int) -> int | None:
        '''
        Update Gaussians learning rate and SH degree
        '''
        self.train_iter += 1
        self.log("train_iter", float(self.train_iter), on_step=True, on_epoch=True, logger=True, batch_size=1)
        
        self.gaussians.update_learning_rate(self.train_iter)
        self.gaussians_non_rigid.update_learning_rate(self.train_iter)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if self.train_iter % 1000 == 0:
            self.gaussians.oneupSHdegree()
            self.gaussians_non_rigid.oneupSHdegree()
            
    
    def get_active_sh_degree(self):
        return self.gaussians.active_sh_degree
    
    
    def set_active_sh_degree(self, degree):
        assert degree < self.gaussians.max_sh_degree
        self.gaussians.active_sh_degree = degree
        self.gaussians_non_rigid.active_sh_degree = degree
        
    
    def get_max_sh_degree(self):
        return self.gaussians.max_sh_degree
            

    def compute_recon_loss(self, image: torch.Tensor, gt_image: torch.Tensor, non_rigid_segmask=None) -> dict:
        L_l1 = torch.abs((image - gt_image))
        if non_rigid_segmask is not None:
            non_rigid_segmask = non_rigid_segmask.expand(3,non_rigid_segmask.shape[1],non_rigid_segmask.shape[2])
            weight_tensor = torch.ones_like(L_l1).to(L_l1.device)
            weight_tensor[non_rigid_segmask > 0] = self.cfg.model.non_rigid_weight
            L_l1 = L_l1 * weight_tensor
        L_l1 = L_l1.mean().double()
        L_ssim = 1.0 - ssim(image, gt_image)
        loss = (1.0 - self.cfg.opt.lambda_dssim) * L_l1 + self.cfg.opt.lambda_dssim * L_ssim

        # with torch.no_grad():
        #     psnr_batch = psnr(image, gt_image).mean()
            
        return {
            "loss_total": loss,
            "loss_l1": L_l1,
            "loss_ssim": L_ssim,
            # "psnr": psnr_batch,
        }




    def forward_and_contr_loss(self, batch, weight_image=None, render_func=None):
        mask_image = batch['mask_image'][0]
        subset = batch['subset'][0]
        viewpoint_cam = self.scene.get_camera(batch['idx'].item(), subset=subset)
        viewpoint_cam_mask = self.contrast_manager.get_feat_cam(viewpoint_cam)

        if render_func is None: render_func = self
        render_pkg_feat = render_func(viewpoint_cam_mask, render_feature=True)
        render_features = render_pkg_feat['render_features_1'] # (D, H, W)

        # Extract the last a few channels as the instance feature field
        render_features = render_features[-self.cfg.lift.contr_dim:, :, :] # (D, H, W)
        render_features = render_features.permute(1, 2, 0).contiguous() # (H, W, D)
        
        if weight_image is not None:
            # Input weight image should be (1, H, W)
            assert weight_image.shape[0] == 1 and weight_image.dim() == 3, f"weight_image.shape: {weight_image.shape}"
            # Resize the weight image to the same size as the render features
            weight_image = F.interpolate(
                weight_image.unsqueeze(0), 
                size=render_features.shape[:2],
                mode='bilinear', 
                align_corners=False
            ).squeeze(0) # (1, H, W)

        loss_contr = self.contrast_manager.compute_loss(
            mask_image, 
            render_features, 
            temperature=self.cfg.lift.temperature,
            weight_image=weight_image,
        )

        return loss_contr, render_pkg_feat
    
    def forward_and_compute_loss(self, batch, render_func=None,stage=None, is_train=False):
        gt_image = batch['image'].to("cuda")[0] # (3, H, W)
        subset = batch['subset'][0]
        viewpoint_cam = self.scene.get_camera(batch['idx'].item(), subset=subset)
        viewpoint_cam.image_width = gt_image.shape[2]
        viewpoint_cam.image_height = gt_image.shape[1]

        # Depth
        if self.cfg.scene.use_depth:
            depth_anno = batch['depth'].to("cuda")[0].float()
            if self.cfg.scene.depth_subpath == 'depths':
                depth_anno = depth_anno / 1000.0
            if self.cfg.scene.use_z_value_depth:
                depth_anno = metric_depth_to_z_value_depth(depth_anno, viewpoint_cam.FoVx,(viewpoint_cam.image_height, viewpoint_cam.image_height))
        if self.cfg.scene.use_non_rigid_segmask:
            non_rigid_segmask = batch['non_rigid_segmask'].to("cuda")[0]

        if render_func is None: render_func = self
        render_pkg = render_func(viewpoint_cam,stage=stage, train=is_train)

        if self.cfg.model.blending_option == 'mask_guided_blending_seperate_supervision_with_edge_loss':
            non_rigid_segmask = None
            if 'non_rigid_segmask' in batch:
                if self.cfg.model.set1_static_only:
                    rigid_object_mask = batch['sam_segmask'].to("cuda").repeat(3, 1, 1).float()
                    human_segmask = batch['non_rigid_segmask'].to("cuda")[0]
                    non_rigid_segmask = torch.logical_or(rigid_object_mask, human_segmask).float()
                else:
                    non_rigid_segmask = batch['non_rigid_segmask'].to("cuda")[0]


                if self.cfg.model.human_static:
                    non_rigid_segmask = batch['sam_segmask'].to("cuda").repeat(3, 1, 1).float()

                human_mask =  batch['non_rigid_segmask'].to("cuda")[0][0]
                object_mask = torch.tensor(batch['sam_segmask'].detach().squeeze(0),dtype=torch.int64)

                human_label = self.cfg.model.dim_extra - 1
                feature_gt = torch.tensor( human_label * human_mask + object_mask * (1- human_mask), dtype=torch.int64)
            if self.cfg.model.render_combination:
                image_rendered = render_pkg["render_1"]
                image_processed, gt_image_processed = self.scene.postProcess(image_rendered, gt_image, viewpoint_cam)
                losses = self.compute_recon_loss(image_processed, gt_image_processed,non_rigid_segmask=non_rigid_segmask)

                image_processed_2, _ = self.scene.postProcess(render_pkg["render_2"], gt_image, viewpoint_cam)
                background_processed_2, _  = self.scene.postProcess(torch.ones_like(render_pkg["render_2"]), gt_image, viewpoint_cam)
                pseudo_image = background_processed_2 * (1 - non_rigid_segmask) + gt_image_processed * non_rigid_segmask
                loss_non_rigid = self.compute_recon_loss(image_processed_2,pseudo_image)
                loss_edge_non_rigid = self.edge_loss(image_processed_2.unsqueeze(0), pseudo_image.unsqueeze(0))

                losses['loss_total'] += loss_non_rigid['loss_total']
                losses['loss_l1'] += loss_non_rigid['loss_l1']
                losses['loss_ssim'] += loss_non_rigid['loss_ssim']
                losses['losses_l1_non_rigid'] = loss_non_rigid['loss_l1']

                # Edge loss
                losses['loss_edge_non_rigid'] = loss_edge_non_rigid
                losses['loss_total'] += 10 * loss_edge_non_rigid

                use_alpha_loss = True
                if use_alpha_loss:
                    alpha2 = render_pkg["render_acc_2"]
                    mask = non_rigid_segmask[0]
                    mask = human_mask
                    loss_alpha_in = 0
                    loss_alpha_outside = 0
                    if mask.sum() > 0:
                        loss_alpha_in = ((alpha2 - 1.0) ** 2 * mask).sum() / (mask.sum() + 1e-8)
                        loss_alpha_outside = (alpha2 * (1 - mask)).sum()/((1-mask).sum() + 1e-8)
                    losses['alpha_set2'] = loss_alpha_in + loss_alpha_outside
                    losses['loss_total'] += losses['alpha_set2']


                if self.cfg.model.feature_loss_type == 'crossentropy':
                    criterion = torch.nn.CrossEntropyLoss()
                    gt = feature_gt.unsqueeze(0)
                    losses['id_feature'] = 0.01 * criterion(render_pkg["render_features_1"].unsqueeze(0), gt)

                elif self.cfg.model.feature_loss_type == 'crossentropy_set1_mask_set2':
                    ## This will result in OOM
                    class_weights = torch.tensor([1.0, 5.0, 5.0, 5.0, 1.0]).to(self.device)
                    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
                    gt = feature_gt.unsqueeze(0)
                    losses['id_feature'] = 0.01 * criterion(render_pkg["render_features_1"].unsqueeze(0), gt)

                    criterion_2 = torch.nn.CrossEntropyLoss(class_weights)
                    if non_rigid_segmask.sum() > 0:
                        feature_loss_set2 = criterion_2(render_pkg["render_features_2"].unsqueeze(0), gt)
                        non_rigid_segmask = non_rigid_segmask[:1]
                        losses['id_feature'] += 0.1 * (feature_loss_set2 * non_rigid_segmask).sum() / (non_rigid_segmask.sum() + 1e-8)


                losses['loss_total'] += losses['id_feature']

                if self.cfg.model.return_time_diff:
                
                    target_classes = list(range(1,self.cfg.model.dim_extra-1))

                    points_1 = render_pkg['points_1']
                    points_2 = render_pkg['points_2']
                    feature_1 = render_pkg['feature_1']
                    feature_2 = render_pkg['feature_2']
                    feature_1_argmax = torch.argmax(feature_1, dim=1)
                    feature_2_argmax = torch.argmax(feature_2, dim=1)
                    same_class_mask = feature_1_argmax == feature_2_argmax
                    assert torch.all(same_class_mask), "The two features should have the same class!"
                    shape_losses = 0
                    rigid_losses = 0
                    # Rigid objects
                    for cls in target_classes:
                        mask = (feature_1_argmax == cls)

                        pts_t = points_1[mask]
                        pts_t1 = points_2[mask]

                        if pts_t.shape[0] <2:
                            continue

                        d1 = torch.cdist(pts_t, pts_t)
                        d2 = torch.cdist(pts_t1, pts_t1)
                        loss_shape = F.mse_loss(d1, d2)
                        shape_losses += loss_shape

                        R, t = procrustes_alignment(pts_t, pts_t1)

                        # Transform points at time t
                        p_t_rigid = (pts_t @ R.T) + t  # (N, 3)

                        # Penalize deviation from expected rigid motion
                        loss_rigid_motion = F.mse_loss(p_t_rigid, pts_t1)
                        rigid_losses += loss_rigid_motion

                    losses['shape'] = shape_losses
                    losses['loss_total'] += losses['shape']
                    losses['rigid'] = rigid_losses
                    losses['loss_total'] += losses['rigid']

                    # Human
                    human_label = self.cfg.model.dim_extra - 1
                    human_mask = (feature_1_argmax == human_label)
                    human_p_t = points_1[human_mask]
                    human_p_t1 = points_2[human_mask]
                    loss_human_motion = 0
                    loss_human_rigid = 0
                    if human_p_t.shape[0] >=2:
                        # Temporal smoothness
                        diffs = (human_p_t - human_p_t1)  # (N, 3)
                        loss_human_motion = (diffs ** 2).mean()

                        # Local rigidity
                        human_p_t_sampled, human_p_t1_sampled = sample_human_points(human_p_t, human_p_t1, N_sample=1000)
                        if human_p_t.shape[0] >=50:
                            loss_human_rigid = local_rigidity_loss(human_p_t_sampled, human_p_t1_sampled, k=8)
                        
                    losses['human_motion'] = loss_human_motion
                    losses['loss_total'] += losses['human_motion']
                    losses['human_rigid'] = loss_human_rigid
                    losses['loss_total'] += losses['human_rigid']


        if self.cfg.model.use_valid_mask:
            with torch.no_grad():
                losses['psnr'] = psnr(
                    image_processed, gt_image_processed, batch["valid_mask"][0]
                ).mean().double()
        else:
            with torch.no_grad():
                losses['psnr'] = psnr(
                    image_processed, gt_image_processed, None
                ).mean().double()

        
        if self.cfg.scene.use_depth:
            if self.cfg.scene.depth_supervision == 'vanilla':
                if self.cfg.model.render_combination:
                    depth_rendered = render_pkg["render_depth_1"]
                else:
                    pdb.set_trace()
                depth_rendered_processed, depth_anno_processed = self.scene.postProcessDepth(depth_rendered, depth_anno, viewpoint_cam,use_disparity=self.cfg.scene.use_disparity)
                losses['depth'] = l1_loss(depth_rendered_processed, depth_anno_processed).mean().double()
                losses['loss_total'] = losses['loss_total'] + self.cfg.scene.depth_weight * losses['depth']
                if self.cfg.scene.use_smooth_render_depth_pred_depth:
                    losses['loss_depth_smooth_pred_depth'] = get_disparity_smoothness(depth_rendered_processed,depth_anno_processed) #TODO: fix it with depth_rendered_processed
                    losses['loss_total'] = losses['loss_total'] + self.cfg.scene.depth_smooth_pred_depth_weight * losses['loss_depth_smooth_pred_depth']
            elif self.cfg.scene.depth_supervision == 'scaled_depth':
                vignette = self.scene.vignette_by_name[viewpoint_cam.vignette_subpath][1.0] # (3, H, W)
                vignette_valid_mask = torch.all(vignette != torch.tensor([0.0, 0.0, 0.0]).unsqueeze(1).unsqueeze(2).cuda(), dim=0).squeeze(0) # (1, H, W)
                depth_rendered = render_pkg["render_depth_1"]
                losses['depth'] = scale_invariant_depth_loss(depth_rendered, depth_anno,mask=(non_rigid_segmask[0]>0))
                losses['loss_total'] = losses['loss_total'] + self.cfg.scene.depth_weight * losses['depth']
            elif self.cfg.scene.depth_supervision == 'scaled_depth_smooth':
                vignette = self.scene.vignette_by_name[viewpoint_cam.vignette_subpath][1.0] # (3, H, W)
                vignette_valid_mask = torch.all(vignette != torch.tensor([0.0, 0.0, 0.0]).unsqueeze(1).unsqueeze(2).cuda(), dim=0).squeeze(0) # (1, H, W)
                depth_rendered = render_pkg["render_depth_1"]
                losses['depth'] = scale_invariant_depth_loss(depth_rendered, depth_anno,mask=vignette_valid_mask)
                losses['loss_total'] = losses['loss_total'] + self.cfg.scene.depth_weight * losses['depth']
                depth_rendered_processed, depth_anno_processed = self.scene.postProcessDepth(depth_rendered, depth_anno, viewpoint_cam,use_disparity=self.cfg.scene.use_disparity)
                losses['loss_depth_smooth_pred_depth'] = get_disparity_smoothness(depth_rendered_processed,depth_anno_processed) #TODO: fix it with depth_rendered_processed
                losses['loss_total'] = losses['loss_total'] + self.cfg.scene.depth_smooth_pred_depth_weight * losses['loss_depth_smooth_pred_depth']
        render_pkg_feat = None
        if self.use_contrast and viewpoint_cam.camera_name == "rgb":
            loss_contr, render_pkg_feat = self.forward_and_contr_loss(batch, render_func=render_func)
            losses['loss_mask_contr'] = loss_contr
            losses['loss_total'] = losses['loss_total'] + self.cfg.lift.lambda_contr * loss_contr
            
        outputs = {
            "losses": losses,
            "image_processed": image_processed,
            "gt_image_processed": gt_image_processed,
            "render_pkg": render_pkg,
            "render_pkg_feat": render_pkg_feat,
        }
        
        return outputs
    
    def training_step(self, batch, batch_idx):
        if self.global_step < self.cfg.opt.coarse_iterations:
            stage = "coarse"
        else:
            stage = "fine"
        outputs = self.forward_and_compute_loss(batch,stage=stage, is_train=True)
        losses = outputs["losses"]
        render_pkg = outputs["render_pkg"]
        render_pkg_feat = outputs["render_pkg_feat"]

        logs = {f"train/{k}": v for k, v in losses.items()}
        print(logs)
        self.log_dict(logs, on_step=True, on_epoch=True, logger=True, batch_size=1)

        to_return = {
            "loss": losses["loss_total"],
            "render_pkg": render_pkg,
            "render_pkg_feat": render_pkg_feat,
        }

        # Manual optimization
        for optimizer in self.optimizers():
            optimizer.zero_grad(set_to_none=True)

        self.manual_backward(losses["loss_total"])

        for optimizer in self.optimizers():
            optimizer.step()


        return to_return
    
    
    def on_train_batch_end(self, outputs: STEP_OUTPUT, batch: Any, batch_idx: int) -> None:
        self.gaussians.check_nan()
        self.gaussians_non_rigid.check_nan()
        self.density_control(outputs)


    def density_control(self, outputs: STEP_OUTPUT) -> None:
        iteration = self.train_iter
        render_pkg = outputs["render_pkg"]
        render_pkg_feat = outputs["render_pkg_feat"]
        visibility_filter_1 = render_pkg["visibility_filter_1"]
        radii_1 = render_pkg["radii_1"]
        viewspace_point_tensor_1 = render_pkg["viewspace_points_1"]
        visibility_filter_2 = render_pkg["visibility_filter_2"]
        radii_2 = render_pkg["radii_2"]
        viewspace_point_tensor_2 = render_pkg["viewspace_points_2"]

        extra_scalar = render_pkg["extra_scalar_1"]
        
        print(viewspace_point_tensor_1.shape[0]-viewspace_point_tensor_2.shape[0],viewspace_point_tensor_2.shape[0])
        # Densification
        if iteration < self.cfg.opt.densify_until_iter:
            # # Keep track of max radii in image-space for pruning

            visibility_filter_1_seperate = visibility_filter_1[:-viewspace_point_tensor_2.shape[0]]

            # Set 1
            if self.cfg.model.ensemble_opimization_only:
                visibility_filter_2_seperate = visibility_filter_2[-viewspace_point_tensor_2.shape[0]:]
            # Set 2
            else:
                visibility_filter_2_seperate = visibility_filter_2

            radii_1_seperaye = radii_1[:-viewspace_point_tensor_2.shape[0]]
            radii_2_seperate = radii_2[-viewspace_point_tensor_2.shape[0]:]

            self.gaussians.max_radii2D[visibility_filter_1_seperate] = torch.max(self.gaussians.max_radii2D[visibility_filter_1_seperate], radii_1_seperaye[visibility_filter_1_seperate])

            self.gaussians_non_rigid.max_radii2D[visibility_filter_2_seperate] = torch.max(self.gaussians_non_rigid.max_radii2D[visibility_filter_2_seperate], radii_2_seperate[visibility_filter_2_seperate])


            choice = 2
            if choice == 1:
                vs_grad_norm_1 = torch.norm(viewspace_point_tensor_1.grad[:-viewspace_point_tensor_2.shape[0]][visibility_filter_1_seperate,:2], dim=-1, keepdim=True)
            elif choice == 2:
                extra_scalar_grad = extra_scalar.grad.detach()
                valid_grad = extra_scalar_grad == 0
                normalized_tensor = viewspace_point_tensor_1.grad[:-viewspace_point_tensor_2.shape[0], :2]
                normalized_tensor *=valid_grad
                vs_grad_norm_1 = torch.norm(normalized_tensor[visibility_filter_1_seperate, :2], dim=-1, keepdim=True)


            # Use the gradient from both rendering images and rendering features
            # vs_grad_norm = torch.norm(viewspace_point_tensor.grad[visibility_filter, :2], dim=-1, keepdim=True)
            if render_pkg_feat is None or render_pkg_feat['viewspace_points'].grad is None:
                pass
            else:
                vs_grad_norm_feat_1 = torch.norm(render_pkg_feat['viewspace_points_1'].grad[visibility_filter_1, :2], dim=-1, keepdim=True)
                vs_grad_norm_1 = vs_grad_norm_1 + self.cfg.opt.densify_grad_feat_scale * vs_grad_norm_feat_1
                
            self.gaussians.add_densification_stats(vs_grad_norm_1, visibility_filter_1_seperate)

            # Set 1
            if self.cfg.model.ensemble_opimization_only:
                vs_grad_norm_2 = torch.norm(viewspace_point_tensor_1.grad[-viewspace_point_tensor_2.shape[0]:][visibility_filter_2_seperate,:2], dim=-1, keepdim=True)
            # Set 2
            else:
                vs_grad_norm_2 = torch.norm(viewspace_point_tensor_2.grad[visibility_filter_2_seperate,:2], dim=-1, keepdim=True)

            if render_pkg_feat is None or render_pkg_feat['viewspace_points_2'].grad is None:
                pass
            else:
                vs_grad_norm_feat_2 = torch.norm(render_pkg_feat['viewspace_points_2'].grad[visibility_filter_2, :2], dim=-1, keepdim=True)
                vs_grad_norm_2 = vs_grad_norm_2 + self.cfg.opt.densify_grad_feat_scale * vs_grad_norm_feat_2

            self.gaussians_non_rigid.add_densification_stats(vs_grad_norm_2, visibility_filter_2_seperate)

            if iteration > self.cfg.opt.densify_from_iter and iteration % self.cfg.opt.densification_interval == 0:
            # if True:
                size_threshold = 20 if iteration > self.cfg.opt.opacity_reset_interval else None
                self.gaussians.densify_and_prune(self.cfg.opt.densify_grad_threshold, 0.005, self.scene.cameras_extent, size_threshold)
                self.gaussians_non_rigid.densify_and_prune(self.cfg.opt.densify_grad_threshold, 0.005, self.scene.cameras_extent, size_threshold)
            
            if iteration % self.cfg.opt.opacity_reset_interval == 0 or (self.cfg.model.white_background and iteration == self.cfg.opt.densify_from_iter):
                self.gaussians.reset_opacity()

        self.log_dict({
            'gaussians/total_points': float(self.gaussians.get_xyz.shape[0]+self.gaussians_non_rigid.get_xyz.shape[0]),
        }, on_step=True, on_epoch=False, logger=True)

        # # # gssplat-based Densification
        # if iteration < self.cfg.opt.densify_until_iter:
        #     # # Keep track of max radii in image-space for pruning

        #     # gssplat based
        #     # self.gaussians.max_radii2D[visibility_filter] = torch.max(self.gaussians.max_radii2D[visibility_filter], radii[visibility_filter])

        #     # image = render_pkg["render"]
        #     # self.gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, image.shape[2], image.shape[1])

        #     # # Use the gradient from both rendering images and rendering features
        #     # vs_grad_norm = torch.norm(viewspace_point_tensor.grad[visibility_filter, :2], dim=-1, keepdim=True)

        #     # # if render_pkg_feat is None or render_pkg_feat['viewspace_points'].grad is None:
        #     # #     pass
        #     # # else:
        #     # #     vs_grad_norm_feat = torch.norm(render_pkg_feat['viewspace_points'].grad[visibility_filter, :2], dim=-1, keepdim=True)
        #     # #     vs_grad_norm = vs_grad_norm + self.cfg.opt.densify_grad_feat_scale * vs_grad_norm_feat

        #     # self.gaussians.add_densification_stats(vs_grad_norm, visibility_filter)

        #     if iteration > self.cfg.opt.densify_from_iter and iteration % self.cfg.opt.densification_interval == 0:
        #         size_threshold = 20 if iteration > self.cfg.opt.opacity_reset_interval else None
        #         self.gaussians.densify_and_prune(self.cfg.opt.densify_grad_threshold, 0.005, self.scene.cameras_extent, size_threshold)
            
        #     if iteration % self.cfg.opt.opacity_reset_interval == 0 or (self.cfg.model.white_background and iteration == self.cfg.opt.densify_from_iter):
        #         self.gaussians.reset_opacity()

        # self.log_dict({
        #     'gaussians/total_points': float(self.gaussians.get_xyz.shape[0])
        # }, on_step=True, on_epoch=False, logger=True)



        

    def configure_optimizers(self):
        return [self.gaussians.optimizer,self.gaussians_non_rigid.optimizer]
    
    
    def optimizers(self, use_pl_optimizer: bool = True):
        optimizers = super().optimizers(use_pl_optimizer=use_pl_optimizer)

        if isinstance(optimizers, list) is False:
            return [optimizers]

        """
        IMPORTANCE: the global_step will be increased on every step() call of all the optimizers,
        issue https://github.com/Lightning-AI/lightning/issues/17958,
        here change _on_before_step and _on_after_step to override this behavior.
        """
        for idx, optimizer in enumerate(optimizers):
            if idx == 0:
                continue
            optimizer._on_before_step = lambda: self.trainer.profiler.start("optimizer_step")
            optimizer._on_after_step = lambda: self.trainer.profiler.stop("optimizer_step")

        return optimizers
    
    
    def log_image(
            self, 
            batch, 
            image_rendered, 
            image_processed, 
            gt_image, 
            feat_image=None
        ):
        subset = batch['subset'][0]
        
        viewpoint_cam = self.scene.get_camera(batch['idx'].item(), subset=subset)
        log_name = subset + "_view/{}".format(viewpoint_cam.image_name)
            
        render_wandb = (image_rendered.permute(1, 2, 0).contiguous().cpu().numpy() * 255).astype(np.uint8)
        image_wandb = (image_processed.permute(1, 2, 0).contiguous().cpu().numpy() * 255).astype(np.uint8)
        gt_image_wandb = (gt_image.permute(1, 2, 0).contiguous().cpu().numpy() * 255).astype(np.uint8)

        # Stack images horizontally
        images_wandb = [gt_image_wandb, image_wandb, render_wandb]

        if feat_image is not None:
            feat_image_wandb = (feat_image * 255).astype(np.uint8)
            images_wandb.append(feat_image_wandb)
            
        image_wandb = concate_images_vis(images_wandb)
        # image_wandb = np.concatenate(images_wandb, axis=1)
        image_wandb = wandb.Image(image_wandb, caption="GT : Render (training) : Render (direct)")
        wandb.log({log_name: image_wandb}, commit=True)
        
    
    def validation_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0):
        with torch.no_grad():
            outputs = self.forward_and_compute_loss(batch)
            
        losses = outputs["losses"]
        non_rigid_segmask = batch['non_rigid_segmask'].to("cuda")[0]
        if self.cfg.model.render_combination:
            image_rendered = outputs["render_pkg"]["render_1"].clamp(0.0, 1.0)
        else:
            pdb.set_trace()
            image_processed, gt_image_processed = self.scene.postProcess(image_rendered, outputs["image_processed"], batch['idx'].item())

        # image_rendered = outputs["render_pkg"]["render"].clamp(0.0, 1.0)
        image_processed = outputs["image_processed"].clamp(0.0, 1.0)
        gt_image_processed = outputs["gt_image_processed"].clamp(0.0, 1.0)
        render_pkg_feat = outputs["render_pkg_feat"]

        dynamic_mask = None
        if "dynamic_mask" in batch:
            dynamic_mask = batch["dynamic_mask"][0]

        num_val_batches = self.trainer.num_val_batches[dataloader_idx] if isinstance(self.trainer.num_val_batches, list) else self.trainer.num_val_batches
        log_image_indices = np.linspace(0, num_val_batches - 1, 20, dtype=int)
        if batch_idx in log_image_indices:
            # Get a PCA visualization of the features
            feat_image = None
            if render_pkg_feat is not None:
                feat_image = render_pkg_feat['render_features'].detach() # (D, H, W)
                feat_image = feat_image_to_pca_vis(feat_image, channel_first=True)
                
            self.log_image(
                batch, 
                image_rendered, 
                image_processed, 
                gt_image_processed, 
                feat_image=feat_image
            )
            
        logs = {f"valid_loader_{dataloader_idx}/{k}": v for k, v in losses.items()}

        if dynamic_mask is not None:
            dynamic_mask = batch["dynamic_mask"][0]
            if dynamic_mask.sum() > 0:
                dyna_metrics = compute_recon_metrics(image_processed, gt_image_processed, dynamic_mask)
                logs.update({f"valid_loader_{dataloader_idx}_metrics/dyna_{k}": v for k, v in dyna_metrics.items()})

            static_mask = batch["static_mask"][0]
            if static_mask.sum() > 0:
                static_metrics = compute_recon_metrics(image_processed, gt_image_processed, static_mask)
                logs.update({f"valid_loader_{dataloader_idx}_metrics/static_{k}": v for k, v in static_metrics.items()})
            real_dynamic_mask = batch["real_dynamic_mask"][0]
            if real_dynamic_mask.sum() > 0:
                real_dynamic_metrics = compute_recon_metrics(image_processed, gt_image_processed, real_dynamic_mask)
                logs.update({f"valid_loader_{dataloader_idx}_metrics/real_dyna_{k}": v for k, v in real_dynamic_metrics.items()})
            selected_dynamic_object_mask = batch["dynamic_gt_masks_from_ids"][0]
            if selected_dynamic_object_mask.sum() > 0:
                selected_dynamic_object_metrics = compute_recon_metrics(image_processed, gt_image_processed, selected_dynamic_object_mask)
                logs.update({f"valid_loader_{dataloader_idx}_metrics/se_dyna_{k}": v for k, v in selected_dynamic_object_metrics.items()})
            
        self.log_dict(logs, on_step=True, on_epoch=True, logger=True, batch_size=1, add_dataloader_idx=False)
        
        
    def on_test_epoch_start(self) -> None:
        self.test_logs = []
    
    def test_step(self, batch, batch_idx):
        '''
        The test step will collect more information during the evaluation
        '''
        with torch.no_grad():
            outputs = self.forward_and_compute_loss(batch)
            
        losses = outputs["losses"]
        subset = batch['subset'][0]
        
        logs = {f"eval_on_{subset}/{k}": v for k, v in losses.items()}

        # Log the information about the image
        test_log = {
            "exp_name": self.cfg.exp_name,
            "scene_name": batch['scene_name'][0],
            "image_name": batch['image_name'][0],
            "image_id": batch['image_id'][0].item(),
            "subset": subset,
        }
        
        if "dynamic_mask" in batch:
            image_processed = outputs["image_processed"].clamp(0.0, 1.0)
            gt_image_processed = outputs["gt_image_processed"].clamp(0.0, 1.0)
            dynamic_mask = batch["dynamic_mask"][0]
            static_mask = batch["static_mask"][0]
            real_dynamic_mask = batch["real_dynamic_mask"][0]
            selected_dynamic_object_mask = batch["dynamic_gt_masks_from_ids"][0]
            human_mask = batch['human_mask'][0]

            if dynamic_mask.sum() > 0:
                dyna_metrics = compute_recon_metrics(image_processed, gt_image_processed, dynamic_mask)
                logs.update({f"eval_on_{subset}/dyna_{k}": v for k, v in dyna_metrics.items()})
                test_log.update({f"dyna_{k}": v for k, v in dyna_metrics.items()})

            if static_mask.sum() > 0:
                static_metrics = compute_recon_metrics(image_processed, gt_image_processed, static_mask)
                logs.update({f"eval_on_{subset}/static_{k}": v for k, v in static_metrics.items()})
                test_log.update({f"static_{k}": v for k, v in static_metrics.items()})
            
            if real_dynamic_mask.sum() > 0:
                real_dynamic_metrics = compute_recon_metrics(image_processed, gt_image_processed, real_dynamic_mask)
                logs.update({f"eval_on_{subset}/r_dyna_{k}": v for k, v in real_dynamic_metrics.items()})
                test_log.update({f"real_dyna_{k}": v for k, v in real_dynamic_metrics.items()})
            
            if human_mask.sum() > 0:
                human_metrics = compute_recon_metrics(image_processed, gt_image_processed, human_mask)
                logs.update({f"eval_on_{subset}/human_{k}": v for k, v in human_metrics.items()})
                test_log.update({f"human_{k}": v for k, v in human_metrics.items()})
            
            if selected_dynamic_object_mask.sum() > 0:
                selected_dynamic_object_metrics = compute_recon_metrics(image_processed, gt_image_processed, selected_dynamic_object_mask)
                logs.update({f"eval_on_{subset}/se_dyna_{k}": v for k, v in selected_dynamic_object_metrics.items()})
                test_log.update({f"se_dyna_{k}": v for k, v in selected_dynamic_object_metrics.items()})
        
        # Log to the logger
        self.log_dict(logs, on_step=True, on_epoch=True, logger=True, batch_size=1)
        
        # Log to the csv file
        for k, v in losses.items():
            test_log[k] = to_scalar(v)
            
        for k, v in test_log.items():
            if torch.is_tensor(v):
                test_log[k] = to_scalar(v)
                
        self.test_logs.append(test_log)
    