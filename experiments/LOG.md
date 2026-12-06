# Log

## 2026-10-04 data preparation
- Downloaded Zenodo 10.5281/zenodo.12698286 and the HUTUBS head meshes, anthropometry and documentation; all
  MD5 checksums match. The 2023 record with ASM-fitted landmarks (Zenodo 7982267) is restricted; the ASM
  baseline will be re-implemented unless the authors share it.
- 58 meshes, metres, all watertight, one part each; median edge length in the pinna window 0.50-0.70 mm.
  pp96 is byte-identical to pp01 (FABIAN), pp88 to pp22.
- Re-rendering the meshes with the published rendering steps reproduces the published depth images to a median
  absolute difference of 0.001 mm; every image matches its subject with a margin of at least 0.8 mm over the
  next mesh. Image order: subjects in numerical order, left ears first. Landmark coordinates are 1-based
  pixels; the published depth is the value of the nearest pixel for all points.
- Frame: in all 58 heads +x points to the nose (face protrudes 18-31 mm beyond the cheeks, the back of the head
  2-4 mm beyond its sides), the concha centroid lies within 10.4 mm of the y axis (median 3.9 mm), and the
  tragus lies ahead of the outer helix. The meshes are used as they are, scaled to mm.
- Labels: closest surface point to the published landmark; residual median 0.14 mm, p95 0.30 mm, max 3.1 mm.
  The first intersection of the viewing ray was tried first and rejected: at overhanging rims it falls on the
  surface behind, in 1.2 % of the points by more than 2 mm.
- Repeated annotation of identical images (3 pinnae): mean 3D distance 1.01-1.46 mm, along the contour
  0.79-1.13 mm, across 0.46-0.68 mm.
- Spacing: in the image plane the coefficient of variation of the spacing is 0.16-0.23 per contour, with a
  profile shared across ears (outer helix, concha, inner helix); uniform resampling between the contour ends
  is therefore not assumed.

## 2026-10-17 rerun on a second machine; ear cache
- `make data` rerun from the raw files on a Linux container (4 cores): 11 min. Residual of the labels median
  0.142 mm, p95 0.296 mm, max 3.08 mm, 0.34 % of points above 1 mm; frame check without failure; folds and crop
  box identical to the committed files. The vendored MATLAB code is identified by a hash of its content as
  upstream commit c64bbab.
- Ear cache (`scripts/stage_a/build_cache.py`): 110 ears in 23 s; 13,239-49,174 vertices per crop (median
  37,096); every label inside the crop box and on the cropped surface (largest distance 1e-4 mm, the float32
  storage).

## 2026-10-17 stage A, first five-fold cross-validation (CPU)
- Template per fold: the training ear closest to the Procrustes mean of the training labels (pp29_left in
  folds 0-2, pp45_left in fold 3, pp60_right in fold 4), 4000 faces, registered by non-rigid ICP to the 88
  training ears of the fold. Shape model 60 components, fit stages (10, 20, 40, 60), curvature weight 8,
  corrector alpha 3000. Before the run a fault of the earlier registration code was fixed: the template normals
  were turned by the inverse of the vertex transforms and the initial rigid pose was ignored.
- Out-of-fold error, 110 ears (95 % subject-bootstrap interval): no resampling 2.072 mm (1.932-2.227), learned
  positions 2.203, uniform spacing 2.694; without the corrector 2.145. Fold means 1.840-2.359 mm. Along the
  contour 1.661 mm, across 0.916 mm; 78 % of the squared error lies along the contour. Per contour: outer helix
  2.443, concha 1.612, fossa triangularis 1.843, inner helix 2.317 mm.
- Resampling policy chosen per fold on the other four folds: none in all five. Resampling the true labels
  themselves with the positions learned on the training folds moves them by 1.545 mm on average (uniform
  spacing: 2.046 mm): the spacing of an individual ear departs from the shared profile by more than the
  remaining error along the contour.
- Rigid ladder, same folds: training mean shape at the canonical position 6.630 mm (snapped 5.375); fold
  template placed by rigid ICP 3.996 (snapped 3.534); Procrustes-mean surface placed by rigid ICP 3.503
  (snapped 3.155). Oracle rigid 2.481; oracle PCA 0.841 with 60 components (5/10/20/40/80: 1.772/1.551/1.252/
  0.956/0.774).
- Gate G2 passed: stage A against the best rigid baseline (rigid mean, snapped), paired on subjects -1.083 mm,
  90 % interval -1.241 to -0.930; 53 of 55 subjects and 5 of 5 folds improve.
- Run time on 2 workers: registration 2.6-5.3 s per ear, fit 0.5-0.7 s per ear, five folds under 30 min.

## 2026-10-17 rerun on macOS
- `make data` rerun from the raw files in a fresh clone on macOS (Apple M2 Pro, at most 4 BLAS threads): 7 min 51 s.
  Residual of the labels median 0.142 mm, p95 0.296 mm, max 3.08 mm, 0.34 % of points above 1 mm; frame check
  without failure; 55 subjects in five folds of 11; folds and crop box identical to the committed files; vendored
  MATLAB code identified as upstream commit c64bbab. 126 tests pass.

## 2026-10-18/19 training on rented GPUs
- Machines: one RTX 4090 (24 GB, 24 CPUs) for the whole plan; one RTX 5090 (32 GB, 18 slow CPUs) for about
  10 h (alternative image line, part of the surface learning curves). Image training on the 5090 was bound to
  one CPU core (GPU at about 27 %, about 0.8 times the 4090), so it was released early.
- Issues met and fixed: (1) the speed test had rendered the crop view of resunet_crop_t0_p20 for its 12 ears into
  the shared view cache, and the view step skipped the existing file, so that group first trained on 8-10 ears
  per fold; view caches are now checked against the requested ears and the speed test keeps its own, and the
  group was trained again. (2) Two image trainings do not fit a 24 GB card; one runs at a time. (3) Members
  that read the prior take about 7 GB each with the ear cache on the GPU; with 4 at a time the queue failed the
  waiting jobs one after another. queue.py now queues a job that ran out of GPU memory again and lowers the
  number of jobs at a time; surface2 and the ablation ran with the ear cache in host memory
  (P205_CACHE_DEVICE=cpu, about 2 GB of GPU memory per job; same arithmetic, the cached features computed in
  float32 on the CPU). (4) The reload check of train_member.py built its data set on the GPU while the evaluated
  one lived in host memory (largest difference 9e-3 mm); it now uses the same cache device. Folds 1-3 of pre_s0
  were trained again.
- Out-of-fold errors, 110 ears (95 % subject-bootstrap interval): stage A 2.072; PointNet baseline 3.149; ASM
  baseline 3.116; image line, 10 groups combined, 1.713 (1.596-1.844); surface line, 18 members, 1.713
  (1.604-1.838); fused 1.646 (1.534-1.771), median subject 1.531, p90 subject 2.234, along the contour 1.386,
  across 0.620, fold means 1.466-1.751.
- Fusion against the surface line: -0.067 mm (-0.087 to -0.047), 43 of 55 subjects and 5 of 5 folds improve;
  against the image line: -0.067 mm (-0.091 to -0.043), 40 of 55, 5 of 5. Directional against scalar weights:
  0.000 mm (-0.002 to 0.002), not adopted. Image recipe: the base recipe was kept over cutout 0.2 by the
  registered rule. Resampling: none is best for both lines (learned positions 2.03, uniform spacing 2.56).
- Ablation (no synthetic pretraining), learning curves of the three lines: runs finished, analysis pending.

## 2026-10-19/20 analyses of the runs; acoustic validation
- Analyses of the GPU runs (scripts/analysis/*, results as JSON with input hashes): ablations, error structure,
  learning curves, ensemble-size curves (20 orders of each kind; the image line with --fast), repeatability
  of the 3 duplicated pinnae, minimum detectable paired difference, closed-form scaling check. Main findings
  beyond the fusion result: the 9 canonical-pose members are worse than the 9 crop-frame members by 0.121 mm
  (95 % 0.077-0.169, 0 of 5 folds better), and adding them to the ensemble costs 0.015 mm (0.004-0.027);
  directional and scalar fusion are equal (0.000, -0.002 to 0.002) and a fixed 0.5 average of the two lines is
  as good (-0.001); contour pooling beats landmark pooling by 0.007 mm (5 of 5 folds); the synthetic
  pretraining control arm is -0.006 mm (-0.015 to 0.003), not adopted. Learning curves: stage A flat at 44
  training subjects; the surface and image representatives still fall by 0.09 and 0.05 mm over the last
  quarter. The registered ensemble-size stopping rule is not usable (REGISTRY 2026-10-20).
- Controlled perturbation (3 ears drawn with seed 0, 60 solves on the Dell, all converged): spectral change
  at 0.5 / 1 / 2 mm RMS, along 0.53 / 1.04 / 2.05 dB, across 1.2 / 2.1 / 4.2 dB; across over along, paired,
  2.3 / 2.0 / 2.0 (1.2-4.8). Remeshing floor per ear 0.27, 0.66, 1.53 dB.
- Study ears (10 single ears at the error deciles of the fused estimator, two replaced by the registered rule
  of 2026-10-20; 39 solves shared between the Dell and the Mac, all converged): change of the warped mesh
  against the base, median over ears, full 1.99 dB (1.51-3.82), across only 1.27 (0.85-2.38), along only 1.53
  (1.04-3.31); N1 shift 2.6 % (0.3-21.4). References: base against the HUTUBS simulation of the same ear 2.51
  dB (1.18-3.53), base against the measurement 6.53 dB (4.96-7.98), between subjects (simulated) 5.73 dB
  (5.10-7.08) and 5.98 dB over all pairs, N1 between pairs 17.0 %. One base run of an ear that is not a study
  ear (pp82_left) had an empty solver output at one frequency and was excluded from the collection.
- Also solved: the base mesh of 29 further ears (one per subject, drawn with seed 1), for the solver check
  against the HUTUBS simulations and as a same-solver between-subject reference.

## 2026-12-06 release v1
- The repository no longer holds a copy of the MATLAB code of Fantini et al.: `scripts/data/00_download.py`
  downloads the archive of the pinned commit into `raw/pinna-anthropometry-extraction/` and checks the hash of
  its content (unchanged, 6afd20c1...), also for a copy that is already there.
- The released archives hold only what this work produced. Left out as copies of public data: the published
  image coordinates and depths in the npz of the labels (`make data` rebuilds them), the vertices of the stage
  A template ear (a crop of a HUTUBS mesh; at inference only its faces and the landmark embedding are used, and
  `ModelBundle` takes the mean model surface in its place, with identical predictions), and the meshes of the
  acoustic study (replaced by the warp fields; `bem_prep.py` rebuilds the base meshes from HUTUBS).
- `scripts/acoustic/make_bem_results.py` gathers the numbers of the acoustic section; from the released
  simulation archive and out-of-fold predictions it gives the 909 values of the paper's result file unchanged.
