"""Adds one documentation build to the GitHub Pages site.

The site (the gh-pages branch) keeps one folder per version:

    dev/            built from main
    0.1.0/, ...     built from release tags
    stable/         a copy of the newest release
    switcher.json   the version menu read by the theme
    index.html      redirects to stable/ (or dev/ before the first release)

Usage: python tools/deploy_docs.py --site SITE_DIR --build HTML_DIR --version dev|X.Y.Z
"""

import argparse
import json
import shutil
from pathlib import Path

BASE_URL = "https://pawel002.github.io/assignite"

REDIRECT = """<!DOCTYPE html>
<html>
  <head>
    <meta charset="utf-8">
    <meta http-equiv="refresh" content="0; url={target}/">
    <link rel="canonical" href="{base}/{target}/">
    <title>assignite documentation</title>
  </head>
  <body><a href="{target}/">assignite documentation</a></body>
</html>
"""


def release_key(name):
    """Sort key for release folders such as '0.10.1'; None for anything else."""
    parts = name.split(".")
    return tuple(int(part) for part in parts) if all(part.isdigit() for part in parts) else None


def replace_folder(source, destination):
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--site", type=Path, required=True, help="checkout of the gh-pages branch")
    parser.add_argument("--build", type=Path, required=True, help="Sphinx HTML output")
    parser.add_argument("--version", required=True, help="'dev' or a release such as 0.1.0")
    args = parser.parse_args()

    if args.version != "dev" and release_key(args.version) is None:
        parser.error(f"version must be 'dev' or a release like 0.1.0, got {args.version!r}")

    replace_folder(args.build, args.site / args.version)

    releases = sorted(
        (path.name for path in args.site.iterdir() if path.is_dir() and release_key(path.name)),
        key=release_key,
        reverse=True,
    )
    newest = releases[0] if releases else None
    if args.version == newest:
        replace_folder(args.build, args.site / "stable")

    switcher = [{"name": "dev", "version": "dev", "url": f"{BASE_URL}/dev/"}]
    for release in releases:
        entry = {"name": release, "version": release, "url": f"{BASE_URL}/{release}/"}
        if release == newest:
            entry["name"] = f"{release} (stable)"
            entry["preferred"] = True
        switcher.append(entry)
    (args.site / "switcher.json").write_text(json.dumps(switcher, indent=2) + "\n")

    target = "stable" if newest else "dev"
    (args.site / "index.html").write_text(REDIRECT.format(target=target, base=BASE_URL))
    # Serve folders starting with an underscore (Sphinx's _static) as they are.
    (args.site / ".nojekyll").touch()


if __name__ == "__main__":
    main()
