"""Shared offline data checks for the QAPLIB downloader and benchmarks."""

import hashlib
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "qaplib"
with (ROOT / "datasets" / "manifest.toml").open("rb") as f:
    QAPLIB = tomllib.load(f)["qaplib"]
INSTANCES = QAPLIB["instances"]


def verify(content, checksum):
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError("SHA-256 mismatch")


def parse_instance(name, data, solution):
    """Validate the reference score using Python integers and zero-based indices."""
    spec = INSTANCES[name]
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


def load_instance(name):
    spec = INSTANCES[name]
    data = (CACHE / f"{name}.dat").read_bytes()
    solution = (CACHE / f"{name}.sln").read_bytes()
    verify(data, spec["data_sha256"])
    verify(solution, spec["solution_sha256"])
    return parse_instance(name, data, solution)
