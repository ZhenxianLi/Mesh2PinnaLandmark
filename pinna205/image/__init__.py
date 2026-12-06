"""The image line: heatmap networks on orthographic multi-view depth renders of the ear.

  frame        pixel grid of a view
  render       renders of an ear crop, view caches
  heatmap_net  Gaussian targets, soft-argmax, image-plane warps, test-time transforms
  net          the two networks (ResNet-34 U-Net, HRNet-W32), their inputs, losses and decoding
  train        settings of a view group, training under a step budget, prediction and lifting to 3D
  ssm2d        shape-model fit and similarity alignment
  combine      combination of the groups, its post-processing and the nested choice of its settings
  image_line   two-stage inference and its bundle

The view groups are listed in configs/image_groups.json. Order of the scripts in scripts/image:

  build_views                         crop-pose renders
  train_group GROUP                   every crop-pose group, five folds
  combine first --first-stage         first stage, out of fold
  canonical_pose                      poses of the canonical renders
  build_views --canonical             canonical-pose renders
  train_group GROUP                   every canonical-pose group, five folds
  combine all                         all groups, out of fold: the cross-validated image line
  train_group GROUP --final           every group, on all ears
  build_bundle                        MODEL_DIR/image

combine takes the resampling policy (--resample) chosen for the system. Modules that need torch import it
themselves; importing this package does not.
"""
