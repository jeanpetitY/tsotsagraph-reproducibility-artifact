"""Download and verify the official LogMap 4.0 standalone distribution."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path


LOGMAP_VERSION = "4.0"
LOGMAP_RELEASE = "logmap-matcher-july-2021"
LOGMAP_ARCHIVE = "logmap-matcher-standalone-july-2021.zip"
LOGMAP_URL = (
    "https://github.com/ernestojimenezruiz/logmap-matcher/releases/download/"
    f"{LOGMAP_RELEASE}/{LOGMAP_ARCHIVE}"
)
LOGMAP_SHA256 = "b807c02092e420562e0e010fedfc04f146bca3deb2dbc076ac9caab4237cd3f2"


def main() -> None:
    """Download the pinned archive, verify it, and extract the distribution."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="tools/logmap-4.0")
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    jar_file = output_dir / "logmap-matcher-4.0.jar"
    if jar_file.is_file():
        print(f"LogMap {LOGMAP_VERSION} already exists at {output_dir}")
        return

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="logmap-download-") as temporary:
        archive = Path(temporary) / LOGMAP_ARCHIVE
        print(f"Downloading LogMap {LOGMAP_VERSION} from its official release")
        urllib.request.urlretrieve(LOGMAP_URL, archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != LOGMAP_SHA256:
            raise RuntimeError(
                f"Unexpected LogMap archive checksum: {digest}; "
                f"expected {LOGMAP_SHA256}"
            )
        extracted = Path(temporary) / "extracted"
        with zipfile.ZipFile(archive) as package:
            package.extractall(extracted)
        if not (extracted / "logmap-matcher-4.0.jar").is_file():
            raise RuntimeError("The verified archive contains no LogMap JAR.")
        if output_dir.exists():
            shutil.rmtree(output_dir)
        shutil.copytree(extracted, output_dir)
    print(f"Installed verified LogMap {LOGMAP_VERSION} at {output_dir}")


if __name__ == "__main__":
    main()
