"""Status of a rented machine and of its runs, as a few small files for scripts/box/push_results.sh.

    python scripts/box/status_report.py OUT_DIR [--state LINE ...]

It imports nothing of the package, so that it also works before scripts/box/setup.sh: RUNS_DIR is P205_RUNS or
P205_HOME/runs (default ~/p205/runs). OUT_DIR receives status.txt (the --state lines, GPU, disk, memory, load and
the progress of every phase), failed_jobs.txt (the last lines of the log of every failed job), run_all_tail.txt,
setup_tail.txt and speedtest_summary.json when they exist.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import socket
import subprocess
import sys
from collections import Counter
from pathlib import Path

HOME = Path(os.environ.get("P205_HOME", Path.home() / "p205")).expanduser()
RUNS = Path(os.environ.get("P205_RUNS", HOME / "runs")).expanduser()
LOGS = RUNS / "logs"


def tail(path: Path, n: int) -> str:
    return "".join(path.read_text(errors="replace").splitlines(True)[-n:]) if path.exists() else ""


def gpus() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                               "temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=30).stdout.strip() or "no GPU reported"
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi failed: {exc}"


def memory() -> str:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.split()[0]) / 2**20
    text = f"{info.get('MemAvailable', 0):.1f} GB available of {info.get('MemTotal', 0):.1f} GB"
    current, limit = Path("/sys/fs/cgroup/memory.current"), Path("/sys/fs/cgroup/memory.max")
    if current.exists() and limit.exists():
        lim = limit.read_text().strip()
        lim = "no limit" if lim == "max" else f"{int(lim) / 2**30:.1f} GB"
        text += f"; container {int(current.read_text()) / 2**30:.1f} GB used, limit {lim}"
    return text


def phases() -> list[str]:
    """One line per phase that has run: job states and the running jobs with their start times."""
    out = []
    for path in sorted(LOGS.glob("queue_*.json"), key=lambda p: p.stat().st_mtime):
        try:
            jobs = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        counts = Counter(j.get("state", "?") for j in jobs.values())
        running = [f"{n} (since {j.get('started', '?')})" for n, j in jobs.items() if j.get("state") == "running"]
        line = f"{path.stem[6:]}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        out.append(line + (f"; running: {', '.join(running)}" if running else ""))
    return out


def failed_jobs() -> str:
    parts = []
    for path in sorted(LOGS.glob("queue_*.json")):
        try:
            jobs = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for name, job in jobs.items():
            if job.get("state") == "failed":
                parts.append(f"== {path.stem[6:]} / {name}, exit {job.get('returncode')}\n"
                             f"{tail(LOGS / f'{name}.log', 40)}")
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--state", action="append", default=[])
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(HOME if HOME.exists() else Path.home())
    lines = [f"time: {dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}", f"host: {socket.gethostname()}",
             *a.state, f"load: {' '.join(f'{x:.1f}' for x in os.getloadavg())} on {os.cpu_count()} CPUs",
             f"memory: {memory()}", f"disk: {disk.used / 1e9:.1f} GB used, {disk.free / 1e9:.1f} GB free",
             "gpu (index, name, util, memory used, memory total, temperature):", gpus(), "phases:",
             *(phases() or ["none yet"])]
    (a.out / "status.txt").write_text("\n".join(lines) + "\n")
    for name, text in (("failed_jobs.txt", failed_jobs()), ("run_all_tail.txt", tail(LOGS / "run_all.log", 80)),
                       ("setup_tail.txt", tail(HOME / "logs" / "setup.log", 40))):
        if text:
            (a.out / name).write_text(text)
    summary = RUNS / "smoke" / "speedtest" / "summary.json"
    if summary.exists():
        shutil.copy(summary, a.out / "speedtest_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
