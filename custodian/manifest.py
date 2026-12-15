"""Loading and writing the private task manifest, salt and durable files with strict permissions."""
import os
from pathlib import Path

from rek.contracts import canonical_json, loads_strict

MANIFEST_NAME = "manifest.json"
SALT_NAME = "salt.hex"


def write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def load_manifest(private_dir) -> dict:
    return loads_strict((Path(private_dir) / MANIFEST_NAME).read_bytes())


def manifest_bytes(private_dir) -> bytes:
    return canonical_json(load_manifest(private_dir))


def load_salt(private_dir) -> bytes:
    return bytes.fromhex((Path(private_dir) / SALT_NAME).read_text().strip())


def entry(private_dir, tid: str) -> dict:
    return load_manifest(private_dir)["targets"][tid]
