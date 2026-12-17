"""Download missing or damaged benchmark datasets."""

import argparse
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from benchmarks import _datasets as datasets


def fetch(source, filename, checksum):
    for mirror in source["sources"]:
        url = mirror.format(revision=source["revision"]) + "/" + filename
        try:
            with urlopen(url, timeout=15) as response:
                data = response.read()
            datasets.verify(data, checksum)
            return data
        except (OSError, HTTPException, ValueError) as error:
            print(f"{url}: {error}", file=sys.stderr)
    raise OSError(f"Could not download a verified copy of {filename}")


def download(problem, name, spec):
    load = datasets.load_lap if problem == "lap" else datasets.load_qaplib
    try:
        load(name)
        return "cached"
    except FileNotFoundError:
        pass
    except ValueError as error:
        print(f"{name}: {error}, downloading again", file=sys.stderr)

    if problem == "lap":
        folder = datasets.CACHE / "lap"
        source = datasets.LAP["sources"][spec["source"]]
        data = fetch(source, spec["file"], spec["data_sha256"])
        datasets.parse_lap(name, data)
        files = {spec["file"]: data}
    else:
        folder = datasets.CACHE / "qaplib"
        data = fetch(datasets.QAPLIB, f"{name}/{name}.txt", spec["data_sha256"])
        solution = fetch(datasets.QAPLIB, f"{name}/solution.txt", spec["solution_sha256"])
        datasets.parse_qaplib(name, data, solution)
        files = {f"{name}.dat": data, f"{name}.sln": solution}

    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        for filename, content in files.items():
            path = Path(tmp) / filename
            path.write_bytes(content)
            path.replace(folder / filename)
    return "downloaded"


def download_all(problem=None):
    failed = set()
    for family, group in [("lap", datasets.LAP), ("qap", datasets.QAPLIB)]:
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
    parser.add_argument("--problem", choices=["lap", "qap"])
    sys.exit(bool(download_all(parser.parse_args().problem)))
