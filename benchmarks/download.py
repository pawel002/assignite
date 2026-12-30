"""Download missing or damaged benchmark datasets."""

import argparse
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from benchmarks._datasets import CACHE, FAMILIES, LAP, ORLIB, QAPLIB, read_verified, verify


def fetch(source, filename, checksum):
    for mirror in source["sources"]:
        url = mirror.format(revision=source["revision"]) + "/" + filename
        try:
            with urlopen(url, timeout=15) as response:
                data = response.read()
            verify(data, checksum)
            return data
        except (OSError, HTTPException, ValueError) as error:
            print(f"{url}: {error}", file=sys.stderr)
    raise OSError(f"Could not download a verified copy of {filename}")


def download(problem, name, spec):
    if problem == "lap":
        source = LAP["sources"][spec["source"]]
        filename = spec["file"]
        path = CACHE / "lap" / filename
    elif problem == "lap_sparse":
        source = ORLIB
        filename = f"{name}.txt"
        path = CACHE / "orlib" / filename
    else:
        source = QAPLIB
        filename = f"{name}/{name}.txt"
        path = CACHE / "qaplib" / f"{name}.dat"

    checksum = spec["data_sha256"]
    if path.exists():
        try:
            read_verified(path, checksum)
            return "cached"
        except ValueError:
            print(f"{name}: checksum mismatch, downloading again", file=sys.stderr)

    data = fetch(source, filename, checksum)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        temp.write_bytes(data)
        temp.replace(path)
    return "downloaded"


def download_all(problem=None):
    failed = set()
    for family, group in FAMILIES.items():
        if problem and family != problem:
            continue
        for name, spec in group["instances"].items():
            try:
                print(f"{name}: {download(family, name, spec)}", flush=True)
            except (OSError, ValueError) as error:
                print(f"{name}: {error}", file=sys.stderr)
                failed.add(name)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=list(FAMILIES))
    sys.exit(bool(download_all(parser.parse_args().problem)))
