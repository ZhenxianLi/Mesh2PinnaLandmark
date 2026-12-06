import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pinna205.deep import registry

REPO = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "surface" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry_builds_eighteen_members():
    names = registry.members()
    assert len(names) == 18 == len(set(names))
    assert {registry.member_recipe(n)["family"] for n in names} == set(registry.FAMILIES)
    assert len(registry.FAMILIES) == 6 and list(registry.SEEDS) == [0, 1, 2]
    for n in names:
        r = registry.member_recipe(n)
        assert registry.family_of(r) == r["family"] and n == registry.member_name(r["family"], r["seed"])
        cfg = registry.model_config(r)
        assert cfg.uses_prior == (r["family"] in ("pre", "canpre")) and cfg.k_eig == 128 and cfg.width == 128


def test_the_config_file_is_the_registry():
    assert json.loads(registry.CONFIG_FILE.read_text()) == json.loads(json.dumps(registry.build_table()))


def test_recipe_of_the_plan():
    r = registry.member_recipe("pre_s1")
    plan = {"epochs": 100, "sched": "cosine", "select": "last", "snap_from": 50, "eval_every": 10, "lr": 1e-3,
            "width": 128, "blocks": 4, "k_eig": 128, "huber_delta": 3.0, "prior_sigma": 1.5, "pool_sigma": 2.0,
            "max_shift": 6.0, "aug_ear_rot": 5.0, "aug_ear_scale": 0.08, "aug_prior_rot": 4.0,
            "aug_prior_shift": 0.4, "aug_prior_noise": 0.3, "cache_size": 110}
    assert {k: r[k] for k in plan} == plan
    for n in ("scratch_s0", "hm_s2", "canon_s1", "canhm_s0"):
        assert registry.member_recipe(n)["aug_prior_rot"] == 0.0
    assert registry.member_recipe("canpre_s2")["aug_prior_noise"] == 0.3
    with pytest.raises(KeyError):
        registry.member_recipe("pose_s0")


def test_train_member_defaults_are_the_recipe():
    tm = script("train_member")
    a = tm.parse(["--family", "scratch"])
    for k, v in registry.RECIPE.items():
        assert getattr(a, k) == v, k
    b = tm.parse(["--member", "canpre_s2", "--fold", "3"])
    got = (b.family, b.seed, b.head, b.canon, b.pretrain, b.fold, b.name)
    assert got == ("canpre", 2, "displace", True, True, 3, "canpre_s2")
    assert (b.aug_prior_rot, b.aug_prior_shift, b.aug_prior_noise) == (4.0, 0.4, 0.3)
    c = tm.parse(["--member", "pre_s0", "--skip-pretrain", "--epochs", "2"])
    assert not c.pretrain and c.name == "pre_s0_nopretrain" and c.epochs == 2
    assert tm.recipe_of(c)["family"] == "pre" and registry.family_of(vars(c)) is None


def test_an_epoch_on_a_subset_keeps_the_steps_of_the_whole_set():
    tm = script("train_member")
    rng = np.random.default_rng(0)
    assert sorted(tm.epoch_order(rng, list(range(88)), 88)) == list(range(88))
    order = tm.epoch_order(rng, list(range(22)), 88)
    assert len(order) == 88 and set(np.bincount(order)) == {4}
    counts = np.bincount(tm.epoch_order(rng, list(range(66)), 88), minlength=66)
    assert len(counts) == 66 and counts.sum() == 88 and set(counts) == {1, 2}
