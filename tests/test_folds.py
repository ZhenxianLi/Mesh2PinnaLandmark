import json

from pinna205 import folds
from pinna205.config import REPO_ROOT


def test_partition():
    doc = json.loads((REPO_ROOT / "folds" / "subject_folds.json").read_text())
    subjects = folds.subjects()
    assert len(subjects) == 55 and doc["sizes"] == [11] * 5
    assert not set(subjects) & set(doc["excluded"])
    seen = set()
    for f in range(folds.n_folds()):
        train, test = folds.split(f)
        assert not {e.rsplit("_", 1)[0] for e in train} & {e.rsplit("_", 1)[0] for e in test}
        assert len(test) == 22 and len(train) == 88
        seen |= set(test)
    assert seen == set(folds.ears())
