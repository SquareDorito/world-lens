"""Unpack world_lens_bundle.zip from local disk or GitHub Releases ('latest-weights')."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path

ALLOWED_PREFIXES = ("checkpoints/", "artifacts/", "data/", "web/public/models/", "web/public/data/")


def unpack_zip(bundle: Path) -> list[str]:
    repo_root = Path.cwd().resolve()
    extracted: list[str] = []
    with zipfile.ZipFile(bundle, "r") as zf:
        for member in zf.namelist():
            if not member.startswith(ALLOWED_PREFIXES) or ".." in Path(member).parts:
                raise ValueError(f"Refusing unexpected archive entry: {member}")
            dest = (repo_root / member).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member))
            extracted.append(member)
    return extracted


def main() -> None:
    parser = argparse.ArgumentParser(description="Unpack Colab-trained world-lens checkpoints & artifacts.")
    parser.add_argument(
        "bundle",
        type=Path,
        nargs="?",
        default=Path.home() / "Downloads" / "world_lens_bundle.zip",
        help="Path to local world_lens_bundle.zip (default: ~/Downloads/world_lens_bundle.zip)",
    )
    parser.add_argument(
        "--from-github",
        action="store_true",
        help="Download world_lens_bundle.zip from GitHub Release 'latest-weights' via gh CLI",
    )
    parser.add_argument("--tag", type=str, default="latest-weights", help="GitHub Release tag")
    args = parser.parse_args()

    if args.from_github:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_bundle = Path(tmpdir) / "world_lens_bundle.zip"
            subprocess.run(
                [
                    "gh",
                    "release",
                    "download",
                    args.tag,
                    "--pattern",
                    "world_lens_bundle.zip",
                    "--output",
                    str(tmp_bundle),
                    "--clobber",
                ],
                check=True,
            )
            extracted = unpack_zip(tmp_bundle)
            source_label = f"GitHub Release '{args.tag}'"
    else:
        bundle = args.bundle.expanduser().resolve()
        if not bundle.exists():
            raise FileNotFoundError(f"Bundle not found: {bundle}")
        extracted = unpack_zip(bundle)
        source_label = bundle.name

    print(f"[unpack] Extracted {len(extracted)} files from {source_label}:")
    for name in extracted:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
