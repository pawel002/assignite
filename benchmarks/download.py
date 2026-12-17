"""Download missing QAPLIB inputs and repair invalid cache entries."""

import sys
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from benchmarks._qaplib import CACHE, INSTANCES, QAPLIB, parse_instance, verify


def fetch(path, relative_url, checksum):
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
        for source in QAPLIB["sources"]:
            url = source.format(revision=QAPLIB["revision"]) + "/" + relative_url
            try:
                with urlopen(url, timeout=15) as response:
                    content = response.read()
                verify(content, checksum)
                return content, True
            except (OSError, HTTPException, ValueError) as exc:
                print(f"{url}: {exc}", file=sys.stderr)
    raise OSError(f"Could not download a verified copy of {path.name}")


def download(name, spec):
    dat = CACHE / f"{name}.dat"
    sln = CACHE / f"{name}.sln"
    data, new_data = fetch(dat, f"{name}/{name}.txt", spec["data_sha256"])
    solution, new_solution = fetch(sln, f"{name}/solution.txt", spec["solution_sha256"])
    parse_instance(name, data, solution)
    if not (new_data or new_solution):
        return "cached"
    # Validate both files before replacing anything, even on a partial download.
    with TemporaryDirectory(dir=CACHE) as tmp:
        for path, content, changed in [(dat, data, new_data), (sln, solution, new_solution)]:
            if changed:
                temp = Path(tmp) / path.name
                temp.write_bytes(content)
                temp.replace(path)
    return "downloaded"


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, spec in INSTANCES.items():
        try:
            print(f"{name}: {download(name, spec)}")
        except (OSError, ValueError) as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
