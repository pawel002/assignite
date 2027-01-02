"""Offline data checks shared by the downloader and assignment benchmarks."""

import gzip
import hashlib
import tomllib
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data"
with (ROOT / "datasets" / "manifest.toml").open("rb") as f:
    MANIFEST = tomllib.load(f)
QAPLIB = MANIFEST["qaplib"]
LAP = MANIFEST["lap"]
ORLIB = MANIFEST["orlib"]
FAMILIES = {"lap": LAP, "lap_sparse": ORLIB, "qap": QAPLIB}


def verify(content, checksum):
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError("SHA-256 mismatch")


def read_verified(path, checksum):
    data = path.read_bytes()
    verify(data, checksum)
    return data


def load_lap(name):
    import numpy as np

    spec = LAP["instances"][name]
    data = read_verified(CACHE / "lap" / spec["file"], spec["data_sha256"])
    if spec["source"] == "eps":
        return np.loadtxt(BytesIO(gzip.decompress(data)), delimiter=",")

    # vOptLib stores the size followed by three matrices. Use the first objective.
    n = spec["size"]
    costs = np.fromstring(data, sep=" ")
    return costs[1:].reshape(3, n, n)[0]


def load_orlib(name):
    import numpy as np
    from scipy.sparse import coo_array

    spec = ORLIB["instances"][name]
    data = read_verified(CACHE / "orlib" / f"{name}.txt", spec["data_sha256"])
    # The file stores the size, then the row, column and cost of every allowed pair.
    pairs = np.fromstring(data, sep=" ")[1:].reshape(-1, 3)
    rows, cols = pairs[:, :2].T.astype(np.int32) - 1
    return coo_array((pairs[:, 2], (rows, cols)), shape=(spec["size"], spec["size"])).tocsr()


def load_qaplib(name):
    import numpy as np

    spec = QAPLIB["instances"][name]
    data = read_verified(CACHE / "qaplib" / f"{name}.dat", spec["data_sha256"])
    n = spec["size"]
    costs = np.fromstring(data, dtype=np.int64, sep=" ")
    a, b = costs[1:].reshape(2, n, n)
    return a, b, spec["optimum"]
