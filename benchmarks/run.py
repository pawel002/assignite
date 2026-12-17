"""Build the current checkout and run the community benchmarks."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Skip external datasets")
    parser.parse_args()
    env = HERE / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    os.environ["UV_PROJECT_ENVIRONMENT"] = str(env)
    os.environ.pop("VIRTUAL_ENV", None)
    os.chdir(HERE.parent)
    output = HERE / "results" / "community"
    output.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {output}", flush=True)
    for name in ("summary.csv", "summary.md", "report.json"):
        (output / name).unlink(missing_ok=True)
    sync = ["uv", "sync", "--quiet", "--locked", "--group", "bench", "--python", "3.13"]
    with (output / "errors.log").open("w") as log:
        try:
            subprocess.run([*sync, "--no-install-project"], check=True, stderr=log)
            subprocess.run(
                [*sync, "--no-editable", "--reinstall-package", "assignite"], check=True, stderr=log
            )
            return subprocess.run(
                [python, HERE / "community.py", *sys.argv[1:]], stderr=log
            ).returncode
        except (OSError, subprocess.CalledProcessError) as exc:
            print(exc, file=log)
            return 1


if __name__ == "__main__":
    status = main()
    if status:
        print("Benchmark failed. See benchmarks/results/community/errors.log", file=sys.stderr)
    sys.exit(status)
