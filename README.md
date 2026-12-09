# Mesh2PinnaLandmark

Estimation of dense pinna landmarks from 3D head meshes. The code estimates the 205 pinna landmarks of
Fantini et al. (2024) on the head meshes of the HUTUBS database and checks the acoustic effect of the
remaining error with boundary-element simulations.

Status: the estimator, its baselines and the acoustic evaluation have been run; they are the subject of the paper
cited below (arXiv:2612.12910). Every system was cross-validated in five folds on the 110 pinnae of the benchmark (the networks on
rented GPU machines in October 2026), and the boundary-element simulations of the acoustic evaluation are complete.
`experiments/REGISTRY.md` holds the rules fixed before the runs and their recorded changes, `experiments/LOG.md`
the record of the runs.

## Results

Out of fold, the fused estimator places the 205 landmarks of the 110 benchmark pinnae at a mean distance of
1.65 mm from the lifted labels (95 % subject-bootstrap interval 1.53-1.77 mm). Every row of Table I of the
paper, with intervals, contours and paired comparisons, is in `reference/main.json` of the archive
`hutubs205-oof-v1.zip` (below) and can be recomputed from the released predictions (Reproducing Table I).

## Data

| Source | Content | Licence |
|---|---|---|
| Brinkmann et al. (2019), DOI 10.14279/depositonce-8487 | 58 head meshes (metres), anthropometry, HRIRs | CC BY 4.0 |
| Fantini et al. (2024), DOI 10.5281/zenodo.12698286 | 116 lateral pinna depth images and 205 landmarks per pinna | CC BY 4.0 |
| github.com/DavideFantini/pinna-anthropometry-extraction | MATLAB code that rendered the depth images | MIT |

Data, caches, runs and trained models live outside the repository, by default under `~/p205` (`P205_HOME`, or
`P205_DATA`, `P205_CACHE`, `P205_RUNS` and `P205_MODEL`). They are never committed.

## Setup

    python3 -m venv --system-site-packages ~/p205/venv
    ~/p205/venv/bin/python -m pip install -e ".[deep,image]"     # torch, torchvision, timm for the networks
    ~/p205/venv/bin/python -m pip install "rtree>=1.3"          # bundles libspatialindex

## Data preparation (`make data PY=~/p205/venv/bin/python`)

| Step | Script | Result |
|---|---|---|
| 0 | `scripts/data/00_download.py` | raw files with size and MD5 checks; the MATLAB code of Fantini et al. at its pinned commit in `raw/pinna-anthropometry-extraction/`, checked by a hash of its content; `raw/MANIFEST.json` |
| 1 | `scripts/data/01_unpack_hutubs.py` | `raw/hutubs/meshes/ppNN.ply`, mesh inventory |
| 2 | `scripts/data/02_match_images.py` | each published image matched to its subject and side by re-rendering the meshes |
| 3 | `scripts/data/03_lift_landmarks.py` | 3D labels in mm (`derived/landmarks/`), exclusions |
| 4 | `scripts/data/04_check_frame.py` | check of the frame: x to the nose, y to the left ear, z up |
| 5 | `scripts/data/05_qa_figures.py` | one figure per ear and contact sheets |
| 6 | `scripts/data/06_make_folds.py` | `folds/subject_folds.json` |
| 7 | `scripts/data/07_inventory.py` | landmark statistics and the crop box `pinna205/assets/roi.json` |

The 3D label of a landmark is the point of the mesh surface closest to the published landmark, i.e. the image
position with the depth of its nearest pixel. Subjects pp01 and pp96 (the FABIAN head) and pp88 (a repeated
measurement of pp22) are excluded, which leaves 55 subjects and 110 pinnae in five folds of eleven subjects.

## The estimator

Every ear is cropped from its head by a fixed box (`pinna205/crop.py`) and right ears are mirrored, so all
code sees left ears in one canonical frame; `scripts/stage_a/build_cache.py` writes this ear cache once.

| Part | Package | Scripts, in run order |
|---|---|---|
| Stage A: dense shape model fitted to the surface, with curvature and a landmark corrector; its out-of-fold prediction is the prior of the surface line | `ssm`, `nicp`, `template`, `correct`, `pipeline`, `stage_a` | `stage_a/build_correspondence.py --fold k` (k = 0..4 and -1 for all ears), `stage_a/cross_validate.py --write-oof`, `stage_a/train_final.py` |
| Surface line: DiffusionNet members on the ear mesh (six families x three seeds), combined per landmark by a weighted geometric median | `deep/` | `surface/build_operators.py`, `surface/build_synthetic.py`, `surface/pretrain_synthetic.py`, `surface/train_member.py`, `surface/merge_snapshots.py`, `surface/eval_surface_ensemble.py`, `surface/bundle_surface.py` |
| Image line: heatmap networks on orthographic depth renders from ten views (ResNet-34 U-Net, HRNet-W32), a first stage in the crop pose and a second in a canonical pose | `image/` | `image/build_views.py`, `image/train_group.py`, `image/combine.py`, `image/canonical_pose.py`, `image/adopt_variant.py`, `image/build_bundle.py` |
| Repair of the prior where stage A and the image line disagree | `deep/data.py` | `surface/repair_prior.py` |
| Fusion: per-landmark weights along and across the contour | `fusion` | `assembly/eval_assembly.py`, `assembly/build_assembly.py` |
| The delivered estimator | `system` | `predict.py`, `verify_package.py` |

Recipes: `configs/surface_members.json` and `configs/image_groups.json`. Every system ends with the same
post-processing (`pinna205/contours.py`): resampling along the contours by a policy chosen on the training
folds (none, uniform, or the mean relative positions of the training labels) and projection onto the surface.

## Evaluation

`pinna205/metric.py` implements the statistics registered in `experiments/REGISTRY.md`: mean Euclidean
distance, per contour and split along and across the contour; subject bootstrap intervals (10,000 resamples,
seed 0); comparisons paired on subjects with the adoption rule. Every quantity estimated from data for fold k
is estimated inside `pinna205.folds.guard(k)`, which raises when a label of fold k is read;
`scripts/check_fold_honesty.py` checks the files that were written. Baselines: `scripts/baselines/ladder.py`
(mean shape, rigid templates, oracle diagnostics), `pointnet_regressor.py` and `asm.py`.

The result files of the paper come from `scripts/analysis/`: `main_results.py` (every system on its out-of-fold
predictions, paired to stage A), `ablations.py` (the registered ablations, recombined from the members'
out-of-fold predictions), `error_structure.py` (per landmark and per contour, along and across),
`learning_curves.py` (the training-share runs, with fits), `ensemble_size.py` (members or view groups added in
random orders), `repeatability.py` (the second annotations of the published data), `scaling_check.py` (the
closed-form scaling of the cached operators on real crops) and `data_stats.py`. Each writes one JSON under
`RUNS_DIR/analysis/` (or `--out`) that names its inputs with their SHA-256 and the command that made it;
`pinna205/report.py` holds the shared readers and statistics.

## Acoustic evaluation (`scripts/acoustic/`, `pinna205/acoustic/`)

The study ears are chosen from the out-of-fold errors of the estimator by the registered rule; each ear mesh is
moved by its out-of-fold landmark error (in full, and its parts along and across the contours) and solved with
NumCalc, the boundary-element solver of Mesh2HRTF (not included; `P205_NUMCALC` or the `PATH`), from 3 to
15 kHz on a fixed grid of directions. Scripts, in run order: `fetch_hrirs.py` (HUTUBS HRIRs, as references),
`bem_prep.py --study` and `--perturbation` (ears and meshes), `bem_warp.py`, `perturbation_study.py --write`,
`bem_run.py` (one solve; `jobs_bem.py` lists them for `scripts/box/queue.py`), `collect.py`,
`acoustic_study.py` and `perturbation_study.py --analyse` (the numbers), `map_figure.py` and `warp_figure.py`;
`make_bem_results.py` gathers the numbers of the acoustic section of the paper in one JSON file.

## Training runs on a rented GPU machine (`scripts/box/`)

    bash scripts/box/setup.sh                 # environment, data pipeline, tests
    python scripts/box/speedtest.py           # about 15 min: time per step and GPU hours of the plan
    PUSH_RESULTS=1 nohup bash scripts/box/run_all.sh > /dev/null 2>&1 &    # all phases; rerunning resumes
    bash scripts/box/collect_results.sh       # small results (JSON, out-of-fold predictions) in one archive

`scripts/box/jobs.py` lists the jobs of every phase and `scripts/box/queue.py` runs them on a fixed number of
slots, one log per job under `RUNS_DIR/logs`; a job whose result file exists is skipped. Besides the estimator,
the plan trains the registered alternative of the image line (`scripts/image/adopt_variant.py` applies the
adoption rule before the image line is used anywhere else), the baselines, the control arm without synthetic
pretraining and the learning curves. With `PUSH_RESULTS=1` the small results are pushed after the main stages
to the branch `box-results` of the repository the machine cloned (`scripts/box/push_results.sh`). The phases
can be shared between a GPU machine and a second, CPU-only one: `SKIP_PHASES` and `ONLY_PHASES` take phase
names (the stage-A learning curves and the ASM baseline need no GPU), and `CPUS` overrides the number of CPU
workers, by default the CPU quota of the container. A machine that cannot be reached by SSH can run
`scripts/box/autopilot.sh` instead: it takes its orders from the branch `box-control` of the repository it was
cloned from (run mode, slots, one-off request scripts), runs the setup, the speed test and `run_all.sh`, and
pushes its status (`scripts/box/status_report.py`) and results to `box-results`.

## Repeatability of the labels

The repeatability of the labels is estimated from the three pinnae of the published data that were annotated
twice on identical images (`experiments/REGISTRY.md`). `tools/annotate.py` (`select`, `prepare`, `session`)
was written for a re-annotation study of 16 ears that was not carried out; it shows the published depth image
and a render of the mesh, and records the clicks of an annotator along the four contours.

## Released data and models

The code is at https://github.com/ZhenxianLi/Mesh2PinnaLandmark; release v1 is the version of the paper.
The four archives of release v1 are on Zenodo, https://doi.org/10.5281/zenodo.24894321. Each holds a
`README.txt` (content, how it was produced, units and frames, licence and attribution) and a `SHA256SUMS.txt`
of its files. They hold only what this work produced: the public data it builds on (HUTUBS meshes and HRIRs,
the depth images and 2D landmarks of Fantini et al.) are not redistributed, also not as crops or remeshed
copies. `make data` downloads them (the HRIRs: `scripts/acoustic/fetch_hrirs.py`), and each `README.txt` lists
what was left out and the script that rebuilds it.

| Archive | Content | Size | Licence |
|---|---|---|---|
| `hutubs205-labels-v1.zip` | 3D labels of the 110 benchmark pinnae (one CSV per pinna, and all 116 published pinnae in one npz with the lift residuals); the second annotations of the three pinnae annotated twice (pp88 left and right, pp96 right), lifted the same way and kept apart in `repeats/`; lift report, exclusions, folds | 1.1 MB | CC BY 4.0 |
| `hutubs205-oof-v1.zip` | out-of-fold predictions of every row of Table I (baselines, stage A, the 18 members and the surface line, the image line, the fused estimator), the prior files of the surface line, and the result file of Table I | 39.4 MB | CC BY 4.0 |
| `hutubs205-models-v1.zip` | the bundles of the released estimator (`MODEL_DIR`): stage A (without the template ear, which inference does not need), ten image networks, 18 surface members, fusion. Trained on all 110 pinnae; these are not the fold models whose out-of-fold errors the paper reports | 628.7 MB | CC BY 4.0 |
| `hutubs205-bem-v1.zip` | boundary-element results of the acoustic evaluation: simulated HRTF levels of every solve (`bem_results.npz`), warp fields of the study ears (not the meshes), study and perturbation summaries, the reference ears, and the result file of the acoustic section | 56.7 MB | CC BY 4.0 |

SHA-256 of the archives:

    05e319307f3490339eb5547759875e9bb1d88c61f3b863740d2e3846bed55666  hutubs205-labels-v1.zip
    f6777b62fc81bd1f896357ed7d8e48113d0040df854eb43723ed79de20abc569  hutubs205-oof-v1.zip
    e190c53f8dc98790bec4523ae6250f7d5eca2a3b9a7f9f733eac4382ed79cb92  hutubs205-models-v1.zip
    b3812328674f07fc8ad08ec15efde885a3a7e7d590768d8fe5797f0786947fdb  hutubs205-bem-v1.zip

The files are those written by the runs, except provenance strings that held an absolute path of a training
machine: they were rewritten to the same path relative to `P205_HOME`, and each `README.txt` lists the files
concerned. No number was changed. Left out as copies of public data: the published image positions and depths
in the npz of the labels, the vertices and faces of the template ear of stage A (a crop of a HUTUBS mesh; the
code uses the mean model surface in its place, with identical predictions), and the meshes of the acoustic
study, of which the archive keeps the warp fields; each `README.txt` names the files and the scripts that
rebuild them.

## Reproducing Table I

From the released out-of-fold predictions, with the environment of Setup:

    make data PY=~/p205/venv/bin/python                    # public data, lifted labels, folds
    ~/p205/venv/bin/python scripts/stage_a/build_cache.py  # ear cache; the labels are read from it
    unzip hutubs205-oof-v1.zip -d ~/p205/release
    O=~/p205/release/hutubs205-oof-v1
    P205_RUNS=$O/runs ~/p205/venv/bin/python scripts/analysis/main_results.py --out table1.json \
        --prior $O/cache/oof_prior_repaired.npz --prior-raw $O/cache/oof_prior.npz

`table1.json` then agrees with `$O/reference/main.json` in every number (`systems.<row>` for the rows,
`paired_to_stage_a.<row>` for the paired differences; about three minutes on a CPU). With the same
`P205_RUNS`, `scripts/analysis/repeatability.py` (labels of `make data`) gives Table III; its row of the
released estimator on pp01 also needs `--pp01-prediction DIR`, the output of `scripts/predict.py` on the pp01
head with the released models. `scripts/acoustic/make_bem_results.py` gives the numbers of the acoustic section
from the simulation archive (its `README.txt` has the command).

## Repository rules

`tools/firewall.py` audits the tree (`make audit`; the git hook installed by `make hooks` runs it on staged
files): no data files outside the data directories, no absolute machine paths, no imports from outside the
package, no `sys.path` manipulation, no ideographs, and no token of an optional private list kept outside the
repository (`P205_FIREWALL_PRIVATE`).

## Licences

The code is released under the MIT licence (`LICENSE`). The encoders of the image networks start from
ImageNet-pretrained weights (torchvision ResNet-34, `IMAGENET1K_V1`; timm HRNet-W32, `hrnet_w32.ms_in1k`),
which come with their own terms.

The lifted labels, folds, out-of-fold predictions, trained models and simulation results of the four archives
are released under Creative Commons Attribution 4.0 International (CC BY 4.0). They are derived from data
published under CC BY 4.0, which must be credited when they are used:

- F. Brinkmann, M. Dinakaran, R. Pelzer, P. Grosche, D. Voss and S. Weinzierl, "A cross-evaluated database of
  measured and simulated HRTFs including 3D head meshes, anthropometric features, and headphone impulse
  responses," J. Audio Eng. Soc. 67(9):705-718, 2019, DOI 10.17743/jaes.2019.0024; the HUTUBS data,
  DOI 10.14279/depositonce-8487.
- D. Fantini, S. Ntalampiras, G. Presti and F. Avanzini, "Supplementary data to the paper: Toward a novel set
  of pinna anthropometric features for individualizing head-related transfer functions," Zenodo, 2024,
  DOI 10.5281/zenodo.12698286 (the version used).

## Citation

If you use this code or the released data, please cite the paper, arXiv:2612.12910
(https://arxiv.org/abs/2612.12910):

    @misc{hutubs205,
      title         = {Estimation of Dense Pinna Landmarks from {3D} Head Meshes},
      author        = {Li, Zhenxian and Zhu, Yi and Bao, Yuanyuan},
      year          = {2026},
      eprint        = {2612.12910},
      archivePrefix = {arXiv},
      primaryClass  = {cs.CV},
      doi           = {10.48550/arXiv.2612.12910}
    }

and the two data sources above. The archives have their own DOI, https://doi.org/10.5281/zenodo.24894321.
