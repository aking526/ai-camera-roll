"""Compile the five-minute Beamer presentation with Tectonic."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only-cached", action="store_true", help="Use only cached TeX packages."
    )
    args = parser.parse_args()

    deck_dir = Path(__file__).resolve().parent
    source = deck_dir / "ai-camera-roll-demo.tex"
    with TemporaryDirectory(dir=deck_dir) as temp_dir:
        command = ["tectonic", "--outdir", temp_dir]
        if args.only_cached:
            command.append("--only-cached")
        subprocess.run([*command, source.name], cwd=deck_dir, check=True)
        output = source.with_suffix(".pdf")
        (Path(temp_dir) / output.name).replace(output)
    print(output)


if __name__ == "__main__":
    main()
