"""Offline data checks shared by the downloader and assignment benchmarks."""

import gzip
import hashlib
import math
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("ASSIGNITE_DATA_DIR", ROOT / "data"))
with (ROOT / "datasets" / "manifest.toml").open("rb") as f:
    MANIFEST = tomllib.load(f)
QAPLIB = MANIFEST["qaplib"]
LAP = MANIFEST["lap"]


def verify(content, checksum):
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError("SHA-256 mismatch")


def parse_lap(name, data):
    """Return one square cost matrix using only the standard library."""
    spec = LAP["instances"][name]
    n = spec["size"]
    if spec["source"] == "vopt":
        size, *costs = map(int, data.split())
        if size != n or len(costs) != 3 * n * n:
            raise ValueError(f"Invalid vOptLib dimensions for {name}")
        return [costs[i : i + n] for i in range(0, n * n, n)]
    if spec["source"] == "eps":
        rows = [list(map(float, line.split(b","))) for line in gzip.decompress(data).splitlines()]
        if len(rows) != n or any(len(row) != n for row in rows):
            raise ValueError(f"Invalid matrix dimensions for {name}")
        if not all(math.isfinite(x) for row in rows for x in row):
            raise ValueError(f"Non-finite costs in {name}")
        return rows
    raise ValueError(f"Unknown LAP source for {name}")


def load_lap(name):
    spec = LAP["instances"][name]
    data = (CACHE / "lap" / spec["file"]).read_bytes()
    verify(data, spec["data_sha256"])
    return parse_lap(name, data)


def parse_qaplib(name, data, solution):
    """Validate the reference score using Python integers and zero-based indices."""
    spec = QAPLIB["instances"][name]
    n, *costs = map(int, data.split())
    size, optimum, *perm = map(int, solution.split())
    if n != spec["size"] or len(costs) != 2 * n * n:
        raise ValueError(f"Invalid matrix dimensions for {name}")
    if size != n or sorted(perm) != list(range(1, n + 1)):
        raise ValueError(f"Invalid reference permutation for {name}")
    p = [i - 1 for i in perm]
    if spec.get("invert"):
        p = sorted(range(n), key=p.__getitem__)
    a, b = costs[: n * n], costs[n * n :]
    score = sum(a[i * n + j] * b[u * n + v] for i, u in enumerate(p) for j, v in enumerate(p))
    if score != optimum or optimum != spec["optimum"]:
        raise ValueError(f"Invalid reference objective for {name}")
    return n, costs, optimum


def load_qaplib(name):
    spec = QAPLIB["instances"][name]
    data = (CACHE / "qaplib" / f"{name}.dat").read_bytes()
    solution = (CACHE / "qaplib" / f"{name}.sln").read_bytes()
    verify(data, spec["data_sha256"])
    verify(solution, spec["solution_sha256"])
    return parse_qaplib(name, data, solution)
