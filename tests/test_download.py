import importlib.util
import io
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_data", REPO / "scripts" / "data" / "00_download.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def archive(files: dict, top: str = "repo-0123abc") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(top + "/", b"")
        for rel, data in files.items():
            zf.writestr(f"{top}/{rel}", data)
    return buf.getvalue()


FILES = {"README.md": b"code\n", "src/a.m": b"x = 1;\n", "data/demo.mat": bytes(range(256))}


def expected_hash(tmp_path) -> str:
    ref = tmp_path / "ref"
    for rel, data in FILES.items():
        (ref / rel).parent.mkdir(parents=True, exist_ok=True)
        (ref / rel).write_bytes(data)
    return dl.tree_hash(ref)


def test_code_is_downloaded_unpacked_and_checked(tmp_path, monkeypatch):
    expected = expected_hash(tmp_path)
    calls = []
    monkeypatch.setattr(dl, "download", lambda url: calls.append(url) or archive(FILES))
    dest = tmp_path / "raw" / "code"
    assert dl.fetch_code(dest, "https://example.invalid/a.zip", expected) == "downloaded"
    assert (dest / "src" / "a.m").read_bytes() == FILES["src/a.m"] and not (dest / "repo-0123abc").exists()
    assert dl.fetch_code(dest, "https://example.invalid/a.zip", expected) == "present"
    assert len(calls) == 1
    (dest / "src" / "a.m").write_bytes(b"x = 2;\n")
    with pytest.raises(RuntimeError, match="differs from commit"):
        dl.fetch_code(dest, "https://example.invalid/a.zip", expected)


def test_an_archive_of_other_content_is_refused(tmp_path, monkeypatch):
    expected = expected_hash(tmp_path)
    monkeypatch.setattr(dl, "download", lambda url: archive({**FILES, "extra.txt": b"?"}))
    dest = tmp_path / "raw" / "code"
    with pytest.raises(RuntimeError, match="tree hash"):
        dl.fetch_code(dest, "https://example.invalid/a.zip", expected)
    assert not dest.exists()


def test_unsafe_or_flat_archives_are_refused(tmp_path):
    with pytest.raises(RuntimeError, match="unsafe path"):
        dl.unpack_archive(archive({"../evil.txt": b"!"}), tmp_path / "a")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("README.md", b"")
        zf.writestr("src/a.m", b"")
    with pytest.raises(RuntimeError, match="one top-level folder"):
        dl.unpack_archive(buf.getvalue(), tmp_path / "b")


def test_the_pinned_archive_address_names_the_commit():
    assert dl.CODE_COMMIT in dl.CODE_ARCHIVE and dl.CODE_ARCHIVE.startswith(dl.CODE_REPO)
    assert dl.FANTINI_CODE_DIR.parent == dl.RAW_DIR
