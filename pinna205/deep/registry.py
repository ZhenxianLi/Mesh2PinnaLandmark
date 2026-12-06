"""The members of the surface line: six families of training recipe, each trained with three seeds.

A family fixes what a network is given and how it is trained (the heads are described in model.py):
  scratch   geometry only; absolute soft-argmax over the surface (scratch head)
  hm        as scratch, plus the auxiliary heatmap loss
  pre       geometry and the stage-A prior; bounded displacement from the prior (displace head), initialised by
            pretraining on synthetic ears and trained with perturbed priors
  canon, canhm, canpre
            the same three in the canonical pose: every ear rotated about its centroid so that its prior matches
            a reference shape of the training ears
A member is a family and a seed. Its recipe is RECIPE updated by the family and the seed. The table is written
to configs/surface_members.json (python -m pinna205.deep.registry); the scripts read that file and a test keeps
it equal to this module.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import REPO_ROOT, RUNS_DIR
from ..schema import SCHEMA
from .model import ModelConfig

CONFIG_FILE = REPO_ROOT / "configs" / "surface_members.json"
RUNS = RUNS_DIR / "surface"                 # one directory per member
PRETRAIN_DIR = RUNS / "pretrain"            # weights pretrained on the synthetic pool of each fold

RECIPE = {
    "epochs": 100, "sched": "cosine", "select": "last", "snap_from": 50, "eval_every": 10, "lr": 1e-3,
    "width": 128, "blocks": 4, "k_eig": 128, "dropout": 0.0, "huber_delta": 3.0, "prior_sigma": 1.5,
    "pool_sigma": 2.0, "max_shift": 6.0, "temperature": None, "gain": None, "hm_weight": 0.0, "hm_sigma": 2.0,
    "aug_ear_rot": 5.0, "aug_ear_scale": 0.08, "aug_prior_rot": 0.0, "aug_prior_shift": 0.0,
    "aug_prior_noise": 0.0, "resample": "none", "cache_size": 110,
}
PRIOR_AUGMENTATION = {"aug_prior_rot": 4.0, "aug_prior_shift": 0.4, "aug_prior_noise": 0.3}
FAMILIES = {
    "scratch": {"head": "scratch", "canon": False, "pretrain": False},
    "hm": {"head": "scratch", "canon": False, "pretrain": False, "hm_weight": 0.5},
    "pre": {"head": "displace", "canon": False, "pretrain": True, **PRIOR_AUGMENTATION},
    "canon": {"head": "scratch", "canon": True, "pretrain": False},
    "canhm": {"head": "scratch", "canon": True, "pretrain": False, "hm_weight": 0.5},
    "canpre": {"head": "displace", "canon": True, "pretrain": True, **PRIOR_AUGMENTATION},
}
SEEDS = (0, 1, 2)


def member_name(family: str, seed: int) -> str:
    return f"{family}_s{seed}"


def build_table() -> dict:
    """The registry as written to CONFIG_FILE."""
    return {"schema": SCHEMA.name,
            "about": "members of the surface line; recipe of a member = recipe, updated by its family and seed",
            "recipe": RECIPE, "families": FAMILIES, "seeds": list(SEEDS),
            "members": {member_name(f, s): {"family": f, "seed": s} for f in FAMILIES for s in SEEDS}}


def write_table(path=CONFIG_FILE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_table(), indent=1) + "\n")


def read_table(path=CONFIG_FILE) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SCHEMA.name:
        raise ValueError(f"{path}: schema {doc.get('schema')}, expected {SCHEMA.name}")
    return doc


def members(path=CONFIG_FILE) -> list[str]:
    return list(read_table(path)["members"])


def member_recipe(name: str, path=CONFIG_FILE) -> dict:
    """Full recipe of a registered member: the common recipe, its family's settings, family name and seed."""
    doc = read_table(path)
    if name not in doc["members"]:
        raise KeyError(f"{name} is not a member of {path}")
    m = doc["members"][name]
    return {**doc["recipe"], **doc["families"][m["family"]], "family": m["family"], "seed": m["seed"]}


def family_recipe(family: str, path=CONFIG_FILE) -> dict:
    doc = read_table(path)
    return {**doc["recipe"], **doc["families"][family], "family": family}


def family_of(recipe: dict) -> str | None:
    """The family whose settings the recipe has (head, frame, heatmap loss, pretraining), None if none does."""
    hm = float(recipe.get("hm_weight") or 0.0) > 0
    for name, f in FAMILIES.items():
        if (recipe.get("head") == f["head"] and bool(recipe.get("canon")) == f["canon"]
                and bool(recipe.get("pretrain")) == f["pretrain"] and hm == (f.get("hm_weight", 0.0) > 0)):
            return name
    return None


def model_config(recipe: dict) -> ModelConfig:
    """ModelConfig of a recipe; temperature and gain default per head when the recipe leaves them unset."""
    head = recipe["head"]
    temperature = recipe.get("temperature") or (1.0 if head == "scratch" else 0.3)
    return ModelConfig(head=head, width=int(recipe["width"]), n_blocks=int(recipe["blocks"]),
                       k_eig=int(recipe["k_eig"]), dropout=float(recipe.get("dropout") or 0.0),
                       prior_sigma=float(recipe["prior_sigma"]), pool_sigma=float(recipe["pool_sigma"]),
                       max_shift=float(recipe["max_shift"]), softmax_temperature=float(temperature),
                       displacement_gain=float(recipe.get("gain") or 10.0))


def member_dir(name: str) -> Path:
    return RUNS / name


if __name__ == "__main__":
    write_table()
    print(f"{len(build_table()['members'])} members -> {CONFIG_FILE}")
