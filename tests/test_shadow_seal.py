"""
The shadow log's seal (shadow_seal.py) and the script that makes its keys
(scripts/shadow_keypair.py): a record sealed to a public key opens only with
its private key and its own hash, a public line shows six fields, each seal
has a fresh salt, the box key is bound to both public keys, and a key setting
is base64 of 32 bytes. Every key and record here is SYNTHETIC.
"""

import support  # noqa: F401  isort: skip  (the repository on sys.path, every network connection refused)

import base64
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

import shadow_seal
from sealed_ledger import BOX_LINE_FIELDS, SEALED_LINE_FIELDS, canonical_json, sha256_hex
from shadow_seal import (
    SEAL_INFO,
    SHADOW_LEDGER_VERSION,
    ShadowSealError,
    box_key,
    open_shadow_box,
    private_key_from_text,
    public_key_from_text,
    raw_public,
    seal_shadow_record,
)
from support import REPO

SPEC = importlib.util.spec_from_file_location("shadow_keypair", REPO / "scripts" / "shadow_keypair.py")
shadow_keypair = importlib.util.module_from_spec(SPEC)
sys.modules["shadow_keypair"] = shadow_keypair
SPEC.loader.exec_module(shadow_keypair)

NOW = datetime(2026, 12, 14, 9, 30, tzinfo=timezone.utc)
# SYNTHETIC private keys: 32 readable bytes each, never a real key.
ALEX = X25519PrivateKey.from_private_bytes(b"SYNTHETIC-shadow-seal-key-tests!")
OTHER = X25519PrivateKey.from_private_bytes(b"SYNTHETIC-other-seal-key-tests!!")


def record(question_id: int = 6001) -> dict:
    return {
        "ledger_version": SHADOW_LEDGER_VERSION,
        "recorded_at_utc": "2026-12-14T09:29:00Z",
        "question_id": question_id,
        "post_id": 601,
        "url": "https://www.metaculus.com/questions/601/",
        "type": "binary",
        "run_mode": "shadow",
        "final_forecast": {"probability_yes": 0.35},
        "reasoning": "SYNTHETIC reasoning.",
    }


class Seal(unittest.TestCase):
    def test_seal_round_trip_with_the_private_key(self):
        sealed = seal_shadow_record(record(), ALEX.public_key(), now=NOW)
        opened = open_shadow_box(sealed.line["seal_sha256"], sealed.box_line["box"], ALEX)
        self.assertEqual(opened, sealed.record)
        self.assertEqual(opened["final_forecast"], {"probability_yes": 0.35})
        self.assertEqual(opened["ledger_version"], "shadow-1")
        self.assertEqual(len(opened["salt"]), 64)
        # A record without its time takes the time of sealing.
        bare = {key: value for key, value in record().items() if key != "recorded_at_utc"}
        sealed = seal_shadow_record(bare, ALEX.public_key(), now=NOW)
        self.assertEqual(sealed.line["recorded_at_utc"], "2026-12-14T09:30:00Z")
        self.assertEqual(open_shadow_box(sealed.line["seal_sha256"], sealed.box_line["box"], ALEX)["recorded_at_utc"],
                         "2026-12-14T09:30:00Z")

    def test_sealed_line_has_exactly_the_six_fields(self):
        sealed = seal_shadow_record(record(), ALEX.public_key(), now=NOW)
        self.assertEqual(tuple(sealed.line), SEALED_LINE_FIELDS)
        self.assertEqual(len(SEALED_LINE_FIELDS), 6)
        self.assertEqual(tuple(sealed.box_line), BOX_LINE_FIELDS)
        self.assertEqual(
            sealed.line,
            {
                "ledger_version": "shadow-1",
                "sealed": True,
                "question_id": 6001,
                "url": "https://www.metaculus.com/questions/601/",
                "recorded_at_utc": "2026-12-14T09:29:00Z",
                "seal_sha256": sha256_hex(canonical_json(sealed.record)),
            },
        )
        self.assertNotIn("0.35", str(sealed.line))
        self.assertNotIn("SYNTHETIC reasoning", str(sealed.line) + sealed.box_line["box"])
        with self.assertRaises(ShadowSealError):
            seal_shadow_record(record(), b"\x00" * 32, now=NOW)  # bytes are not a public key

    def test_box_fails_with_another_key_or_a_changed_hash(self):
        sealed = seal_shadow_record(record(), ALEX.public_key(), now=NOW)
        seal, box = sealed.line["seal_sha256"], sealed.box_line["box"]
        with self.assertRaises(ShadowSealError):
            open_shadow_box(seal, box, OTHER)
        other_seal = seal_shadow_record(record(6002), ALEX.public_key(), now=NOW).line["seal_sha256"]
        with self.assertRaises(ShadowSealError):
            open_shadow_box(other_seal, box, ALEX)
        for bad in ("", "A" * 64, seal.upper(), seal[:-1]):
            with self.assertRaises(ShadowSealError):
                open_shadow_box(bad, box, ALEX)
        data = bytearray(base64.b64decode(box))
        data[-1] ^= 1
        with self.assertRaises(ShadowSealError):
            open_shadow_box(seal, base64.b64encode(bytes(data)).decode("ascii"), ALEX)
        for bad_box in ("not base64!", base64.b64encode(b"short").decode("ascii"), None):
            with self.assertRaises(ShadowSealError):
                open_shadow_box(seal, bad_box, ALEX)

    def test_salt_changes_the_hash_each_time(self):
        first = seal_shadow_record(record(), ALEX.public_key(), now=NOW)
        second = seal_shadow_record(record(), ALEX.public_key(), now=NOW)
        self.assertNotEqual(first.record["salt"], second.record["salt"])
        self.assertNotEqual(first.line["seal_sha256"], second.line["seal_sha256"])
        self.assertNotEqual(first.box_line["box"], second.box_line["box"])
        for sealed in (first, second):
            self.assertEqual(open_shadow_box(sealed.line["seal_sha256"], sealed.box_line["box"], ALEX)["salt"],
                             sealed.record["salt"])

    def test_hkdf_info_binds_both_public_keys(self):
        ephemeral = X25519PrivateKey.from_private_bytes(b"SYNTHETIC-ephemeral-key-tests!!!")
        shared = ephemeral.exchange(ALEX.public_key())
        eph, alex, other = raw_public(ephemeral.public_key()), raw_public(ALEX.public_key()), raw_public(OTHER.public_key())
        expected = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=SEAL_INFO + eph + alex).derive(shared)
        self.assertEqual(box_key(shared, eph, alex), expected)
        self.assertEqual(SEAL_INFO, b"glass-earth shadow seal v1")
        self.assertNotEqual(box_key(shared, eph, other), expected)
        self.assertNotEqual(box_key(shared, alex, eph), expected)
        self.assertNotEqual(box_key(shared, other, alex), expected)
        # A box whose ephemeral public key is swapped for another does not open.
        sealed = seal_shadow_record(record(), ALEX.public_key(), now=NOW)
        data = base64.b64decode(sealed.box_line["box"])
        swapped = raw_public(OTHER.public_key()) + data[32:]
        with self.assertRaises(ShadowSealError):
            open_shadow_box(sealed.line["seal_sha256"], base64.b64encode(swapped).decode("ascii"), ALEX)

    def test_public_key_setting_must_be_32_bytes_base64(self):
        raw = raw_public(ALEX.public_key())
        for text in (base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode(),
                     base64.b64encode(raw).decode().rstrip("=") + "\n"):
            self.assertEqual(raw_public(public_key_from_text(text)), raw)
        secret_like = "SYNTHETIC-not-a-key-" + "x" * 20
        for text in (None, "", "   ", base64.b64encode(raw[:31]).decode(), base64.b64encode(raw + b"!").decode(),
                     "not base64 at all", secret_like):
            with self.assertRaises(ShadowSealError) as caught:
                public_key_from_text(text)
            self.assertNotIn(secret_like, str(caught.exception))
            self.assertIn(shadow_seal.PUBLIC_KEY_ENV, str(caught.exception))


class KeyPairScript(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def run_script(self, folder: Path):
        said: list[str] = []
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = shadow_keypair.main(["--out-dir", str(folder)], out=said.append)
        return code, said, errors.getvalue()

    def test_refuses_a_folder_inside_a_work_tree(self):
        (self.root / "repo" / ".git").mkdir(parents=True)
        for folder in (self.root / "repo", self.root / "repo" / "keys" / "new"):
            code, said, errors = self.run_script(folder)
            self.assertEqual(code, 2)
            self.assertEqual(said, [])
            self.assertIn("work tree", errors)
        self.assertEqual(sorted(p.name for p in (self.root / "repo").iterdir()), [".git"])
        # A worktree's .git is a file, not a folder: refused the same way.
        (self.root / "worktree").mkdir()
        (self.root / "worktree" / ".git").write_text("gitdir: SYNTHETIC\n", encoding="utf-8")
        self.assertEqual(self.run_script(self.root / "worktree" / "keys")[0], 2)
        # This repository's own folder is refused.
        self.assertEqual(self.run_script(REPO / "scripts")[0], 2)

    def test_writes_keys_that_open_a_seal_and_prints_only_the_public_key(self):
        if shadow_keypair.work_tree_of(self.root.resolve()) is not None:
            self.skipTest("the temporary folder is inside a git work tree on this computer")
        folder = self.root / "keys"
        code, said, errors = self.run_script(folder)
        self.assertEqual((code, errors), (0, ""))
        self.assertEqual(len(said), 1)
        public = public_key_from_text(said[0])
        private_text = (folder / shadow_keypair.PRIVATE_KEY_FILE).read_text(encoding="ascii")
        handoff_text = (folder / shadow_keypair.HANDOFF_KEY_FILE).read_text(encoding="ascii")
        self.assertNotIn(private_text.strip(), said[0])
        self.assertNotIn(handoff_text.strip(), said[0])
        self.assertEqual(len(base64.b64decode(handoff_text.strip(), validate=True)), 32)
        private = private_key_from_text(private_text)
        self.assertEqual(raw_public(private.public_key()), raw_public(public))
        sealed = seal_shadow_record(record(), public, now=NOW)
        self.assertEqual(open_shadow_box(sealed.line["seal_sha256"], sealed.box_line["box"], private), sealed.record)
        # It never overwrites a key.
        code, said, errors = self.run_script(folder)
        self.assertEqual((code, said), (2, []))
        self.assertIn("never overwrites", errors)
        self.assertEqual((folder / shadow_keypair.PRIVATE_KEY_FILE).read_text(encoding="ascii"), private_text)


if __name__ == "__main__":
    unittest.main()
