SCENE_NAME=Apartment_release_multiskeleton_party_seq121
ADT_PROCESSED_ROOT=/data/zihao/gs_data/adt_processed

CUDA_VISIBLE_DEVICES=6 python train_lightning.py \
    scene.scene_name=${SCENE_NAME} \
    scene.data_root=${ADT_PROCESSED_ROOT} \
    scene.use_depth=True \
    scene.depth_subpath='depth_anythingV2' \
    scene.depth_weight=0.0 \
    scene.use_disparity=True \
    scene.use_smooth_render_depth_pred_depth=True \
    scene.depth_smooth_pred_depth_weight=0.1 \
    scene.use_z_value_depth=True \
    scene.use_non_rigid_segmask=True \
    scene.non_rigid_segmask_subpath='images_mask2former_coco_large' \
    scene.depth_supervision='scaled_depth_smooth' \
    scene.use_sam_mask=True \
    scene.sam_mask_subpath='sam_segmask_ensemble_4objs' \
    model=gaussian_4d_two_set_id \
    model.dim_extra=6 \
    model.def_rot_scale_only=False \
    model.def_rot_scale_only_r1=True \
    model.def_rot_scale_only_r2=False \
    model.use_valid_mask=True \
    model.set1_static_only=True \
    model.return_time_diff=True \
    model.apply_rotation=True \
    model.use_sam_mask=True \
    model.human_static=False \
    model.feature_loss_type='crossentropy_set1set2_weight' \
    lift.use_contr=False \
    opt=gaussian_4d_opt \
    exp_name=nr_segmask_ce_set1set2_0509 \
    output_root=./output/adt \
    wandb.project=egolifter_adt

sleep 10d




#test