import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("box_queue", REPO / "scripts" / "box" / "queue.py")
bq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bq)


def write_jobs(tmp_path) -> Path:
    py = sys.executable
    lines = ["# three jobs, one fails, one exits cleanly without its marker",
             f"ok {tmp_path / 'ok.done'} {py} -c \"open('{tmp_path / 'ok.done'}', 'w')\"",
             f"bad {tmp_path / 'bad.done'} {py} -c \"raise SystemExit(3)\"",
             f"silent {tmp_path / 'silent.done'} {py} -c \"pass\""]
    f = tmp_path / "jobs.txt"
    f.write_text("\n".join(lines) + "\n")
    return f


def test_queue_runs_skips_and_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(bq, "LOG_DIR", tmp_path / "logs")
    f = write_jobs(tmp_path)
    assert bq.main([str(f), "--slots", "2", "--threads", "1"]) == 1
    status = json.loads((tmp_path / "logs" / "queue_jobs.json").read_text())
    assert status["ok"]["state"] == "done" and status["bad"]["returncode"] == 3
    assert status["silent"]["state"] == "failed"
    assert (tmp_path / "logs" / "bad.log").exists()
    (tmp_path / "ok.done").write_text("kept")
    bq.main([str(f), "--slots", "2"])
    assert (tmp_path / "ok.done").read_text() == "kept"          # a done job is not run again


def test_job_file_errors(tmp_path):
    f = tmp_path / "jobs.txt"
    f.write_text("a m cmd\na m cmd\n")
    with pytest.raises(ValueError):
        bq.read_jobs(f)
    f.write_text("only-two fields\n")
    with pytest.raises(ValueError):
        bq.read_jobs(f)
