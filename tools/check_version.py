"""Checks that pyproject.toml and meson.build declare the same version.

With --tag (e.g. --tag v0.1.0), also checks that the release tag matches it.
"""

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="release tag, expected to be 'v' + the version")
    args = parser.parse_args()

    pyproject_version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    match = re.search(
        r"project\([^)]*?version:\s*'([^']+)'", (ROOT / "meson.build").read_text(), re.DOTALL
    )
    meson_version = match.group(1) if match else None

    errors = []
    if meson_version != pyproject_version:
        errors.append(
            f"pyproject.toml has {pyproject_version!r} but meson.build has {meson_version!r}"
        )
    if args.tag is not None and args.tag != f"v{pyproject_version}":
        errors.append(f"tag {args.tag!r} does not match version {pyproject_version!r}")

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
