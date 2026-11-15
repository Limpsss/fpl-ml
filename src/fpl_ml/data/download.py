"""Downloads a fpl-data release into data/raw/<release>/ and checks it against its manifest.

    python -m fpl_ml.data.download
"""

import hashlib
import json
import subprocess

import pandas as pd

from fpl_ml.config import DATA_RELEASE, DATA_REPO, RAW_DIR

SUPPORTED_SCHEMA_VERSIONS = {1}


def load_table(name: str, release: str = DATA_RELEASE) -> pd.DataFrame:
    """e.g. load_table("fpl_player_match")"""
    return pd.read_parquet(RAW_DIR / release / f"{name}.parquet")


def verify(release: str = DATA_RELEASE) -> None:
    target = RAW_DIR / release
    manifest = json.loads((target / "manifest.json").read_text())
    if manifest["schema_version"] not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"{release} has schema version {manifest['schema_version']}; "
                         f"fpl-ml supports {SUPPORTED_SCHEMA_VERSIONS}")
    for name, expected in manifest["files"].items():
        if hashlib.sha256((target / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} in {target} doesn't match the manifest; delete the folder and download again")
    print(f"{release}: {len(manifest['files'])} files verified")


def download(release: str = DATA_RELEASE) -> None:
    target = RAW_DIR / release
    if (target / "manifest.json").exists():
        print(f"{release} already downloaded to {target}")
    else:
        subprocess.run(["gh", "release", "download", release, "--repo", DATA_REPO, "--dir", str(target)],
                       check=True)
    verify(release)


if __name__ == "__main__":
    download()
