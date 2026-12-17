"""Download missing assignment benchmarks and repair invalid cache entries."""

import argparse
import sys
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from benchmarks._datasets import CACHE, LAP, QAPLIB, parse_lap, parse_qaplib, verify


def fetch(path, source, relative_url, checksum):
    if path.exists():
        content = path.read_bytes()
        try:
            verify(content, checksum)
        except ValueError:
            print(f"{path.name}: checksum mismatch, downloading again", file=sys.stderr)
        else:
            return content, False

    for attempt in range(2):
        if attempt:
            time.sleep(1)
        for base in source["sources"]:
            url = base.format(revision=source["revision"]) + "/" + relative_url
            try:
                with urlopen(url, timeout=15) as response:
                    content = response.read()
                verify(content, checksum)
                return content, True
            except (OSError, HTTPException, ValueError) as exc:
                print(f"{url}: {exc}", file=sys.stderr)
    raise OSError(f"Could not download a verified copy of {path.name}")


def download(problem, name, spec):
    if problem == "lap":
        source = LAP["sources"][spec["source"]]
        path = CACHE / "lap" / spec["file"]
        data, changed = fetch(path, source, spec["file"], spec["data_sha256"])
        parse_lap(name, data)
        files = [(path, data, changed)]
    else:
        dat = CACHE / "qaplib" / f"{name}.dat"
        sln = CACHE / "qaplib" / f"{name}.sln"
        data, new_data = fetch(dat, QAPLIB, f"{name}/{name}.txt", spec["data_sha256"])
        solution, new_solution = fetch(sln, QAPLIB, f"{name}/solution.txt", spec["solution_sha256"])
        parse_qaplib(name, data, solution)
        files = [(dat, data, new_data), (sln, solution, new_solution)]

    if not any(changed for _, _, changed in files):
        return "cached"
    # Validate the whole instance before replacing any cached files.
    with TemporaryDirectory(dir=CACHE) as tmp:
        for path, content, changed in files:
            if changed:
                path.parent.mkdir(exist_ok=True)
                temp = Path(tmp) / path.name
                temp.write_bytes(content)
                temp.replace(path)
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=["lap", "qap"], help="Download only this family")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    failed = False
    for problem, group in [("lap", LAP), ("qap", QAPLIB)]:
        if args.problem and problem != args.problem:
            continue
        for name, spec in group["instances"].items():
            try:
                print(f"{name}: {download(problem, name, spec)}")
            except (OSError, ValueError) as exc:
                print(f"{name}: {exc}", file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
