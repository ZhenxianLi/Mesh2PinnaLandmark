#!/usr/bin/env python3
"""Audit of the repository tree; standard library only, so the git hook can run it with any Python 3.

Rules:
  type     data, weight, mesh, archive and image files outside the data directories at the root
  size     JSON files larger than 200 kB
  path     absolute machine paths
  import   imports of top-level packages other than pinna205 that share names with older code
  syspath  manipulation of sys.path, and module paths that climb more than one level above the file
  text     ideographic characters
  private  tokens from a private list kept outside the repository (P205_FIREWALL_PRIVATE, default
           ~/p205/firewall_private.txt): one token per line; lines starting with "re:" are regular
           expressions, lines starting with "#" are comments
A line that contains "firewall: allow" followed by a reason is exempt.

    python3 tools/firewall.py --all        # every file of the tree, tracked or not
    python3 tools/firewall.py --staged     # files staged for the next commit
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED_TOP = {"data", "cache", "runs", "model", "paper_out"}   # only at the root of the tree
IGNORED_ANY = {".git", "__pycache__", ".pytest_cache"}
FORBIDDEN_EXT = {".ply", ".obj", ".stl", ".off", ".csv", ".npz", ".npy", ".pt", ".pth", ".ckpt", ".h5",
                 ".hdf5", ".mat", ".sofa", ".zip", ".rar", ".tgz", ".gz", ".pkl", ".png", ".jpg", ".jpeg",
                 ".pdf", ".exr"}
TEXT_EXT = {".py", ".md", ".txt", ".json", ".toml", ".cfg", ".yaml", ".yml", ".sh", ".tex", ".bib", ""}
MAX_JSON = 200_000
ALLOW = re.compile(r"firewall:\s*allow\s+\S")
# The patterns are assembled from parts so that this file does not match its own rules.
_ABS = ["/" + "Users/", "/" + "home/", "/" + "root/", "/" + "workspace/", "/" + "private/tmp/"]
_WIDE = [(0x3000, 0x303F), (0x3400, 0x9FFF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF)]
RULES = [
    ("path", re.compile("|".join(re.escape(a) for a in _ABS) + r"|[A-Za-z]:\\\\" + "Users")),
    ("import", re.compile(r"^\s*(from|import)\s+(src|pinna|pinna2d|submission)(\.|\s|$)")),
    ("syspath", re.compile(r"sys\.path\." + r"(insert|append|extend)|parents\[[2-9]" + r"\]|dirname\(\s*os\.path\."
                           + r"dirname\(")),
    ("text", re.compile("[" + "".join(chr(a) + "-" + chr(b) for a, b in _WIDE) + "]")),
]


def load_private(path: Path) -> list[tuple[str, re.Pattern]]:
    if not path.exists():
        return []
    rules = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("re:"):
            rules.append((line, re.compile(line[3:])))
        else:
            pre = r"(?<![\w.])" if re.match(r"[\w.]", line) else ""
            post = r"(?![\w.])" if re.search(r"[\w.]$", line) else ""
            rules.append((line, re.compile(pre + re.escape(line) + post)))
    return rules


def walk(root: Path) -> list[Path]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        top = Path(dirpath) == root
        dirnames[:] = [d for d in dirnames if d not in IGNORED_ANY and not d.endswith(".egg-info")
                       and not (top and d in IGNORED_TOP)]
        out += [Path(dirpath) / f for f in filenames if f != ".DS_Store"]
    return out


def staged(root: Path) -> list[Path]:
    """Staged files below `root`; --relative also covers a tree that is a subdirectory of a larger repository."""
    names = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "--relative"],
                           cwd=root, capture_output=True, text=True, check=True).stdout.splitlines()
    return [root / n for n in names]


def audit(files: list[Path], root: Path, private: list[tuple[str, re.Pattern]]) -> list[str]:
    hits = []
    for f in files:
        rel = f.relative_to(root).as_posix()
        parts = Path(rel).parts
        if parts[0] in IGNORED_TOP or set(parts[:-1]) & IGNORED_ANY:
            continue
        ext = f.suffix.lower()
        if ext in FORBIDDEN_EXT:
            hits.append(f"{rel}: type: {ext} files belong in the data directories")
            continue
        if ext == ".json" and f.stat().st_size > MAX_JSON:
            hits.append(f"{rel}: size: {f.stat().st_size} bytes")
        if ext not in TEXT_EXT:
            continue
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            hits.append(f"{rel}: text: not UTF-8")
            continue
        for n, line in enumerate(lines, 1):
            if ALLOW.search(line):
                continue
            for name, rx in RULES:
                if rx.search(line):
                    hits.append(f"{rel}:{n}: {name}: {line.strip()[:100]}")
            for token, rx in private:
                if rx.search(line):
                    hits.append(f"{rel}:{n}: private: matches a listed token")
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true")
    g.add_argument("--staged", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    private_path = Path(os.environ.get("P205_FIREWALL_PRIVATE", "~/p205/firewall_private.txt")).expanduser()
    private = load_private(private_path)
    files = walk(root) if a.all else staged(root)
    hits = audit(files, root, private)
    for h in hits:
        print(h)
    print(f"firewall: {len(files)} files, {len(hits)} findings, private list "
          f"{'loaded (' + str(len(private)) + ' tokens)' if private else 'not found'}", file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
