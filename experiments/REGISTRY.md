# Pre-registered decisions

Written before any model is trained on these data. A change of a rule below is recorded with its date and
reason; results obtained under the old rule are kept.

## Data and labels (fixed 2026-10-04)
- Subjects: the 58 HUTUBS meshes minus pp01 and pp96 (FABIAN head) and pp88 (repeated measurement of pp22):
  55 subjects, 110 pinnae.
- Label: the point of the mesh surface closest to the published landmark (image position, depth of the nearest
  pixel). Lifting residual: median 0.14 mm, 95th percentile 0.30 mm, 0.34 % of points above 1 mm.
- The second annotations of identical images (pp88 left and right, pp96 right) are used only to estimate the
  repeatability of the annotation, never for training or testing. pp96 left is a copy and is not used.
- Folds: `folds/subject_folds.json`, five folds of eleven subjects; both ears of a subject in one fold.
- Crop box: the window of the published depth images widened by 10 mm; it does not depend on the landmarks.

## Metric and statistics
- Error: Euclidean distance in mm, averaged over the 205 landmarks and the ears; also per contour, and split
  into the component along the contour and the remainder, with tangents of the ground-truth contour
  (`pinna205.schema.SCHEMA.tangents`).
- Unit of inference: the subject (mean of its two ears). Intervals: subject bootstrap, 10,000 resamples, seed 0,
  percentile.
- Comparisons between two systems are paired on subjects: mean difference, interval, subjects improved, folds
  improved.

## Adoption rule for a change of a recipe
A change is adopted only if it was listed here before its run and, on the five-fold out-of-fold predictions,
(i) at least four of the five folds improve and (ii) the 90 % subject-bootstrap interval of the paired
difference excludes zero. Otherwise the simpler recipe stays. Epochs are never chosen on a test fold.

## Fold honesty
Every quantity estimated from data (template, shape model, curvature prior, bias corrector, canonical
references, reliability weights, assembly weights, resampling fractions, repair threshold, shape-fit settings
of the image line, baseline hyper-parameters) is estimated on the training folds and applied to the held-out
fold.

## Open choices to be made on the training folds
- Resampling of the predicted contours: none, uniform between the contour ends, or the mean relative positions
  of the training labels. The published landmarks are not evenly spaced: the relative spacing profile is shared
  across ears for the outer helix, the concha and the inner helix (split-half r 0.95, 0.80, 0.91).
- Ensemble size: members of the surface line (up to 6 families x 3 seeds) and view groups of the image line
  (up to 10) are added in random orders; the delivered size is where one more member gains less than the half
  width of the subject-bootstrap interval.

## Additions (2026-10-17), before any network was trained
Stage A was cross-validated earlier the same day with the recipe below (experiments/LOG.md); nothing of it is
changed here. The only registered alternative is the cutout of the image line; any other change of a recipe
needs a new entry before its run.

### Estimation from data and from predictions
- Estimated per fold from the training ears, for the delivered models from all ears: the template, the shape
  model, the curvature prior, the corrector, the canonical references of the surface line and of the image
  line, the learned resampling fractions, and the hyper-parameters of the baselines.
- Estimated from the out-of-fold predictions of the other four folds and applied to the held-out fold: the
  weights of the surface members and of the image groups, the fusion weights, the repair threshold, and the
  choice of a resampling policy.
- 2026-10-20, after the runs: in the released surface bundle the model of each member trained on all ears
  gets the weight 1 in the member mean, like each fold model (scripts/surface/bundle_surface.py
  --final-weight; the default was 3, a prior choice that cannot be validated on this data, since that model
  has no held-out ears). The out-of-fold numbers reported come from the fold models and do not depend on it;
  the released estimator is therefore not the evaluated one, which the paper states.

### Resampling
- Policy chosen per fold and per system (stage A, surface line, image line, fused estimator, baselines): the
  one of none, uniform and learned with the lowest mean out-of-fold error on the other four folds. Learned
  positions: mean relative 3D arc-length positions of the training labels.
- Every system ends with the same post-processing: resampling by its policy and projection onto the surface of
  the crop, two rounds (pinna205.contours.refine). The surface and image lines enter the fusion projected but
  not resampled; the fused estimate is resampled by its own policy. Rows without resampling are reported.

### Recipes fixed before the runs
- Stage A: template = the training ear closest to the Procrustes mean of the training labels, 4000 faces;
  non-rigid ICP with landmark weight 5; 60 shape components (at most the number of training ears minus one);
  fit stages (10, 20, 40, 60), curvature weight 8, 12 iterations per stage; landmark corrector alpha 3000.
- Surface line: six families (scratch, hm, pre, canon, canhm, canpre) x seeds 0, 1, 2 with the recipe of
  configs/surface_members.json (100 epochs, cosine schedule, the last epoch kept). The weights saved at epochs
  50, 60, ..., 100 are averaged and the held-out ears are predicted again with the averaged weights.
  Synthetic pretraining of pre and canpre: one per fold and one for the all-ears model, 2000 synthetic ears
  from the fold's stage-A model, 8 epochs, shared by the seeds. A synthetic ear has shape coefficients within
  3 SD, the out-of-model residual (clipped at 3 mm) and the pose of a training ear, 0.05 mm normal noise and
  the template's triangulation; its prior is the fold's own stage-A fit. The pool is kept as fixed before the
  experiments, although a probe on fold 0 found its priors easier than real ones (0.8-0.9 mm against 2.1 mm).
  Combination of the members: weight of a member at a landmark = equal weight per family x (error)^-p,
  weighted geometric median; p in {0, 4, 8, 12, 16} and the pooling of distances (contour or landmark) chosen
  by leave-one-fold-out inside the training folds; the repaired stage-A prior is one more source.
- Image line: the ten groups of configs/image_groups.json; 3000 steps per fold at batch 16 and, for the
  all-ears model, 3000 x 110 / 88 steps (the same number of passes over the data); augmentation of every
  group: rotation 10 deg, scale 8 %, translation 4 mm, depth jitter 2 mm, cutout 0; decoding as configured per
  group. One round of canonical pose: the reference shape of fold k is the scaled Procrustes mean of the
  first-stage out-of-fold predictions of its training ears. Combination: weighted geometric median with
  weights (error)^-wpow, then a soft fit of the label shape model; K in {0, 20, 40, 60}, lambda in
  {0.1, 0.3, 1, 3}, wpow in {4, 8}, chosen by leave-one-fold-out inside the training folds.
- Registered alternative: cutout 0.2 for every group of the image line. The whole image line (both stages) is
  trained and combined a second time with it. The adoption rule decides on the five-fold out-of-fold
  predictions of the combined image line (scripts/image/adopt_variant.py), before the image line is used
  anywhere else; the adopted recipe feeds the prior repair, the fusion, the delivered model and the learning
  curves.
- Repair of the prior: the stage-A prior of an ear is replaced by the image-line prediction when the mean
  distance between the two exceeds tau = median + 5 MAD (unscaled) of that distance over the out-of-fold
  predictions of the training folds. The number of replaced ears per fold is reported.
- Fusion: (w_t, w_b) per landmark on a 0.1 grid in [0, 1], shrunk by 0.25 towards the best global pair; the
  scalar control w_t = w_b is reported.
- Ablations reported: each line alone, the best single member, scalar against directional fusion, the pre and
  canpre members trained without synthetic pretraining (control arm), the canonical against the crop-frame
  families, contour against landmark pooling.
- Baselines: PointNet++-style regression with the recipe of pinna205/baselines/pointnet.py, fixed a priori;
  ASM with its settings chosen by cross-validation inside the training folds. The ASM grid was widened twice
  after pilot runs on the training ears of fold 0, because the chosen values lay on its edge; this happened
  before any five-fold run and can only make the baseline stronger.
- 2026-10-22, after the runs: the single-view heatmap baseline is the group resunet_crop_t0_p20 of the adopted
  image recipe on its own, its out-of-fold predictions with the post-processing of every system
  (scripts/analysis/main_results.py). The plan of 2026-10-04 listed this baseline as the side-view ResUNet group
  on its own without fixing the group, and this registry did not list it. The group was not chosen by its error:
  it is the representative of the image line fixed for the learning curves on 2026-10-17, before any training,
  and the choice was written into the draft of the paper on 2026-10-18, when the out-of-fold errors per group
  already existed. The only plain side view (theta 0, phi 0) is a canonical-pose group, which depends on the
  combined crop-pose stage, so it is not a single-view system; (0, 20) is the crop-pose ResUNet view closest to it.
- Budgets (steps, epochs) were fixed before the experiments on HUTUBS; there is no trial run on a test fold.
  A speed test (scripts/box/speedtest.py) measures run time only.

### Ensemble size
- Surface members are added in 20 random orders of each of two kinds: the three seeds of a family together,
  families in random order; and all members in random order. Image groups are added in 20 random orders. The
  curve is the mean out-of-fold error over the orders; the delivered size is the smallest size at which one
  more member gains less than the half width of the 95 % subject-bootstrap interval of the error at that
  size. Single-member rows: mean and range over the three seeds of each family.
- 2026-10-20, after the runs and after an independent review of the results: the stopping rule above is not
  usable as written. The half width of the 95 % subject-bootstrap interval of the error (about 0.12 mm) measures
  the spread between subjects, not the resolution at which a marginal gain can be seen; every marginal gain of a
  member is far below it, so the rule, taken literally, would deliver a single member. The delivered ensemble
  therefore stays the upper bound fixed a priori (18 members, 10 groups). The curves are reported as
  description; a knee read at a marginal gain below 0.005 mm is reported too and labelled post hoc.

### Learning curves
- Per fold, nested shares of 25, 50 and 75 % of the training subjects (pinna205.folds.training_subset; 11,
  22 and 33 of 44 subjects) and the whole training set, the same test fold, seeds 0, 1, 2 (the subset draw
  and the initialisation). Representatives fixed a priori: the scratch family of the surface line (it reads no
  prior), the image group resunet_crop_t0_p20 (adopted recipe), and stage A (at most the number of training
  ears minus one shape components); the fused curve fuses the two representatives, with weights from the
  training folds. Fits a + b / N and a + b N^-c, reported as extrapolations.
- A run on a subset trains as many steps as on the whole training set, so that only the data change: the
  surface member keeps 100 epochs of 88 steps (the subset in fresh random orders until 88 steps; schedule and
  snapshots unchanged), the image group keeps its 3000 steps.

### Repeatability of the labels
- 2026-10-18: the re-annotation study registered below is not carried out. The repeatability of the labels is
  reported from the second annotations of identical images in the published data (pp88 left and right against
  pp22, pp96 right against pp01): mean 3D distance per contour, along and across. These are three pinnae
  annotated twice on the same images by the same annotators, so they measure the placement of the points, not
  the reading of an image by another annotator. Reason, recorded 2026-10-20: the author had no time for a
  re-annotation study, and the duplicated annotations in the published data are enough for what this paper
  needs them for (an illustration of the repeatability, not a noise floor).
- Registered 2026-10-17, not carried out: 16 ears of 16 subjects, 8 left and 8 right (tools/annotate.py select,
  seed 0). Annotator A twice, at least
  seven days apart; annotator B once; both blind to the published labels. Clicks are lifted to 3D like the
  published labels and resampled with the learned positions of the 94 ears not in the study. Reported: mean
  3D distance per contour, along and across, intra (A1-A2), inter (A-B) and against the published labels.

### Acoustic validation
- Ears: 10 ears at the deciles of the out-of-fold error of the fused estimator (per decile the ear closest to
  it), chosen before any simulation.
- Notch N1: the lowest-frequency spectral minimum between 4.5 and 14 kHz with a prominence of at least 10 dB,
  on the median-plane directions of the HUTUBS grid.
- Controlled perturbation: 3 of the 10 ears (lowest, median and highest error) x RMS 0.5, 1.0, 2.0 mm x
  displacement fields along only and across only x 3 seeds.
- 2026-10-18, before any simulation: the 3 ears of the controlled perturbation are drawn with a fixed seed (0)
  from the included ears, one ear per subject and independently of any estimator
  (pinna205.acoustic.design.select_perturbation_ears), instead of being 3 of the 10 study ears. The experiment
  measures how the HRTF of an ear responds to displacements along and across its contours, a property of the
  ear and the solver rather than of the estimator, and it can then run before the estimator is trained. RMS
  levels, kinds of field and seeds are unchanged. Each of the 3 ears also gets its remeshed copy (the remeshing
  floor). The runs are made in an order that keeps a partial set balanced (every ear, base and 1.0 mm first).
- 2026-10-20, before any result of the study ears was analysed: the warp of a study ear can turn faces of the
  mesh over (scripts/acoustic/bem_warp.py writes no such variant). A study ear with a full, across or along
  variant that turns a face over is replaced by the next ear closest to the same quantile whose three variants
  can all be written. Applied: pp44_left -> pp09_left (pp09_right and pp60_left also failed), pp82_left ->
  pp46_left (pp46_right, pp04_left, pp58_right, pp82_right and pp16_right also failed). The first selection is
  kept in RUNS_DIR/acoustic/study_ears_first_selection.json. The 10 study ears are single ears (one canal
  source, one warped pinna per solve), as the registered metrics are monaural.
