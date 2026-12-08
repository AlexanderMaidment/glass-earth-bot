"""
Make the shadow's keys (shadow.py, shadow_seal.py). Alex runs this once, on
his own computer:

    python scripts/shadow_keypair.py --out-dir <a folder outside any git work tree>

It writes two files there, each the base64 of 32 random bytes:
- shadow_seal_private_key.txt: the X25519 private key that opens the boxes
  on the shadow-log branch. It stays on that computer and never goes to
  GitHub.
- shadow_handoff_key.txt: the key the shadow's cards and loop jobs share.
  Store it as the repository secret GLASS_EARTH_SHADOW_HANDOFF_KEY, then
  delete the file.

It prints only the public key, for the repository variable
GLASS_EARTH_SHADOW_SEAL_PUBLIC_KEY. It refuses a folder inside a git work
tree, so that a key cannot be committed by mistake, and it never overwrites
a file.
"""

from __future__ import annotations

import argparse
import base64
import os
import secrets
import sys
from pathlib import Path
from typing import Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey  # noqa: E402

import shadow_seal  # noqa: E402

PRIVATE_KEY_FILE = "shadow_seal_private_key.txt"
HANDOFF_KEY_FILE = "shadow_handoff_key.txt"


def work_tree_of(folder: Path) -> Path | None:
    """The git work tree that holds the folder (a .git folder or file in it or above it), or None."""
    for place in (folder, *folder.parents):
        if (place / ".git").exists():
            return place
    return None


def _write_new(path: Path, text: str) -> None:
    """Write a file that must not exist yet, readable by its owner only where the system allows."""
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(handle, "w", encoding="ascii", newline="\n") as file:
        file.write(text + "\n")


def make_keys(out_dir: Path) -> str:
    """Writes the private key and a fresh handoff key; returns the public key as base64 text."""
    folder = out_dir.expanduser().resolve()
    tree = work_tree_of(folder)
    if tree is not None:
        raise ValueError(f"{folder} is inside the git work tree {tree}. Choose a folder outside any work tree.")
    targets = [folder / PRIVATE_KEY_FILE, folder / HANDOFF_KEY_FILE]
    for target in targets:
        if target.exists():
            raise ValueError(f"{target} exists already. This script never overwrites a key.")
    folder.mkdir(parents=True, exist_ok=True)
    private = X25519PrivateKey.generate()
    public_text = base64.b64encode(shadow_seal.raw_public(private.public_key())).decode("ascii")
    _write_new(targets[0], base64.b64encode(shadow_seal.raw_private(private)).decode("ascii"))
    _write_new(targets[1], base64.b64encode(secrets.token_bytes(shadow_seal.KEY_BYTES)).decode("ascii"))
    return public_text


def main(argv: Sequence[str] | None = None, *, out: Callable[[str], object] = print) -> int:
    parser = argparse.ArgumentParser(description="Make the shadow's seal key pair and handoff key.")
    parser.add_argument("--out-dir", type=Path, required=True, help="a folder outside any git work tree")
    args = parser.parse_args(argv)
    try:
        public_text = make_keys(args.out_dir)
    except (ValueError, OSError) as error:
        print(f"shadow_keypair: {error}", file=sys.stderr)
        return 2
    out(public_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
