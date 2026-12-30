"""Verify the original HolosTTS ONNX bundle. Network access requires --download."""

import argparse
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

REPO = "patriotyk/HolosTTS"
REVISION = "5d40fbaa99e55ebd3359a161bc86728ffdbd5c5f"
FILES = {
    "decoder.onnx": "8de4592bea18d15398a949a60ea794c3affec31845623179f5245d48e301c800",
    "encoder.onnx": "948e4ebcc0fac1c8a31f5804d65459275a841cffff78e75d11b4fb14ae183060",
    "prosody.onnx": "ac5ca06e46b4e4c44670ecb94744e4f5d4214931bfb070b1c63e9f50dbe5e901",
    "holos_onnx.json": "d83ca98a93515eef8bb85276bf5ae7710f07f6da39b87be3e6fedbfca4476919",
    "voices.npz": "5124ef2311e03c89228cc62ffdf8cefd88f8c07f0d8161063a03538af8f1b436",
}


def check(path, expected):
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Set HOLOS_MODEL_DIR or run bundle.py --download."
        )
    with path.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(
            f"{path} has SHA-256 {digest}, expected {expected}. No files were replaced."
        )


def directory():
    default = Path(__file__).resolve().parent / "models" / "onnx"
    return Path(os.environ.get("HOLOS_MODEL_DIR", default)).expanduser().resolve()


@lru_cache(maxsize=1)
def model_path():
    root = directory()
    for name, expected in FILES.items():
        check(root / name, expected)
    return root


def download():
    from huggingface_hub import hf_hub_download

    root = directory()
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = root / name
        if dest.exists() or dest.is_symlink():
            check(dest, expected)
            continue
        src = hf_hub_download(repo_id=REPO, revision=REVISION, filename=f"onnx/{name}")
        with TemporaryDirectory(dir=root) as tmp:
            part = Path(tmp) / name
            shutil.copyfile(src, part)
            check(part, expected)
            os.link(
                part, dest
            )  # Atomic create, refuse to overwrite a concurrent download.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing files from the author's pinned Hugging Face revision.",
    )
    if parser.parse_args().download:
        download()
    print(
        f"{REPO} @ {REVISION}\n{model_path()}\nVerified {len(FILES)} SHA-256 checksums."
    )
