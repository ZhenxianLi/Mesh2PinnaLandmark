import importlib.util
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("firewall", REPO / "tools" / "firewall.py")
fw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fw)


def kinds(hits):
    return sorted({h.split(": ")[1] for h in hits})


def test_every_rule_fires_and_the_pragma_exempts(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "data").mkdir()
    lines = [
        "p = '" + "/Us" + "ers/someone/file'",
        "import " + "pinna2d.net",
        "import sys; sys.path." + "insert(0, 'x')",
        "s = '\u4e2d'",
        "token = 'SECRETWORD'",
        "q = 'Q123'",
        "ok = '/Us" + "ers/x'  # firewall: allow example in a test",
    ]
    (root / "pkg" / "bad.py").write_text("\n".join(lines), encoding="utf-8")
    (root / "pkg" / "w.npz").write_bytes(b"0")
    (root / "data" / "fine.npz").write_bytes(b"0")
    (root / "scripts" / "data").mkdir(parents=True)
    (root / "scripts" / "data" / "nested.npz").write_bytes(b"0")
    private = tmp_path / "private.txt"
    private.write_text("# comment\nSECRETWORD\nre:\\bQ\\d{3}\\b\n")
    hits = fw.audit(fw.walk(root), root, fw.load_private(private))
    assert kinds(hits) == ["import", "path", "private", "syspath", "text", "type"]
    assert sum(": path: " in h for h in hits) == 1
    assert sum(": private: " in h for h in hits) == 2
    assert not any("fine.npz" in h for h in hits)
    assert any("nested.npz" in h for h in hits)


def test_the_repository_passes_its_own_audit():
    private = Path(os.environ.get("P205_FIREWALL_PRIVATE", "~/p205/firewall_private.txt")).expanduser()
    assert fw.audit(fw.walk(REPO), REPO, fw.load_private(private)) == []


def test_staged_files_of_a_tree_inside_a_larger_repository(tmp_path):
    sub = tmp_path / "outer" / "tree"
    (sub / "pkg").mkdir(parents=True)
    (sub / "pkg" / "bad.py").write_text("s = '" + chr(0x4E2D) + "'\n", encoding="utf-8")
    (tmp_path / "outer" / "elsewhere.py").write_text("s = '" + chr(0x4E2D) + "'\n", encoding="utf-8")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git + ["init", "-q"], cwd=tmp_path / "outer", check=True)
    subprocess.run(git + ["add", "."], cwd=tmp_path / "outer", check=True)
    files = fw.staged(sub)
    assert files == [sub / "pkg" / "bad.py"]
    assert kinds(fw.audit(files, sub, [])) == ["text"]
