import json

from pinna205.provenance import write_repo_json


def test_rewrite_only_when_the_content_changes(tmp_path):
    path = tmp_path / "doc.json"
    doc = {"generated": "t0", "code": "a", "sizes": (11, 11), "about": "x"}
    assert write_repo_json(path, doc)
    before = path.read_text()
    assert not write_repo_json(path, {**doc, "generated": "t1", "code": "b"})
    assert path.read_text() == before
    assert write_repo_json(path, {**doc, "generated": "t2", "sizes": [11, 12]})
    assert json.loads(path.read_text())["sizes"] == [11, 12]
