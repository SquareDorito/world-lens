"""Unpack world_lens_bundle.zip downloaded from Google Colab into the local repo safely."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ALLOWED_PREFIXES = ("checkpoints/", "artifacts/", "data/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack Colab-trained world-lens checkpoints & artifacts.")
    parser.add_argument(
        "bundle",
        type=Path,
        nargs="?",
        default=Path.home() / "Downloads" / "world_lens_bundle.zip",
        help="Path to world_lens_bundle.zip (default: ~/Downloads/world_lens_bundle.zip)",
    )
    args = parser.parse_args()

    bundle = args.bundle.expanduser().resolve()
    if not bundle.exists():
        raise FileNotFoundError(f"Bundle not found: {bundle}")

    repo_root = Path.cwd().resolve()
    extracted = []
    with zipfile.ZipFile(bundle, "r") as zf:
        for member in zf.namelist():
            if not member.startswith(ALLOWED_PREFIXES) or ".." in Path(member).parts:
                raise ValueError(f"Refusing unexpected archive entry: {member}")
            dest = (repo_root / member).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
            extracted.append(member)

    print(f"[unpack] Extracted {len(extracted)} files from {bundle.name}:")
    for name in extracted:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
