"""
Seals for the shadow log (shadow.py).

The scheme is sealed_ledger.py's: the record gets a fresh random salt of 32
bytes, seal_sha256 is the SHA-256 of the record as canonical JSON
(sealed_ledger.canonical_json), and a public line shows only
SEALED_LINE_FIELDS. The one change is the key. A live run seals with a
secret key the workflow holds; the shadow seals to Alex's X25519 public key,
so the workflow that writes a box holds no key that opens it:

1. make an ephemeral X25519 key pair;
2. shared = X25519(the ephemeral private key, the recipient's public key);
3. key = HKDF-SHA256(shared, salt None, info = SEAL_INFO + the ephemeral
   public key + the recipient's public key, 32 bytes);
4. the box is base64 of the ephemeral public key (32 bytes), a random
   12-byte nonce, and the AES-GCM ciphertext with its tag, with
   seal_sha256's hex text (ASCII) as associated data.

The box line is {"seal_sha256", "box"}. Boxes are never revealed in public.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import secrets
from datetime import datetime
from typing import Any, Mapping

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from sealed_ledger import (
    NONCE_BYTES,
    PUBLIC_FIELDS,
    SALT_BYTES,
    SEALED_LINE_FIELDS,
    TAG_BYTES,
    Sealed,
    canonical_json,
    sha256_hex,
    utc_text,
)

SHADOW_LEDGER_VERSION = "shadow-1"
SEAL_INFO = b"glass-earth shadow seal v1"
PUBLIC_KEY_ENV = "GLASS_EARTH_SHADOW_SEAL_PUBLIC_KEY"
KEY_BYTES = 32
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_SALT_HEX = re.compile(r"[0-9a-f]{%d}" % (2 * SALT_BYTES))
_KEY_TEXT = re.compile(r"[A-Za-z0-9+/_-]+={0,2}")
_SURROGATE = re.compile("[\ud800-\udfff]")


class ShadowSealError(ValueError):
    """A key, a record or a box that the shadow's seal cannot use."""


def key_bytes_from_text(text: Any, name: str) -> bytes:
    """32 bytes from base64 text (standard or URL-safe alphabet). The error never repeats the text."""
    if not isinstance(text, str) or not _KEY_TEXT.fullmatch(text.strip()):
        raise ShadowSealError(f"{name} must be base64 of {KEY_BYTES} bytes")
    cleaned = text.strip().replace("-", "+").replace("_", "/")
    try:
        raw = base64.b64decode(cleaned + "=" * (-len(cleaned) % 4), validate=True)
    except (binascii.Error, ValueError):
        raise ShadowSealError(f"{name} must be base64 of {KEY_BYTES} bytes") from None
    if len(raw) != KEY_BYTES:
        raise ShadowSealError(f"{name} must be base64 of {KEY_BYTES} bytes, not {len(raw)}")
    return raw


def public_key_from_text(text: Any) -> X25519PublicKey:
    """Alex's public key from GLASS_EARTH_SHADOW_SEAL_PUBLIC_KEY: base64 of the 32 raw bytes."""
    return X25519PublicKey.from_public_bytes(key_bytes_from_text(text, PUBLIC_KEY_ENV))


def private_key_from_text(text: Any) -> X25519PrivateKey:
    """The private key as scripts/shadow_keypair.py writes it: base64 of the 32 raw bytes."""
    return X25519PrivateKey.from_private_bytes(key_bytes_from_text(text, "the shadow's private key"))


def raw_public(key: X25519PublicKey) -> bytes:
    return key.public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)


def raw_private(key: X25519PrivateKey) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )


def box_key(shared: bytes, ephemeral_public: bytes, recipient_public: bytes) -> bytes:
    """HKDF-SHA256 over the shared secret, bound to both public keys."""
    return HKDF(
        algorithm=hashes.SHA256(),
        length=KEY_BYTES,
        salt=None,
        info=SEAL_INFO + ephemeral_public + recipient_public,
    ).derive(shared)


def without_surrogates(value: Any) -> Any:
    """
    The value with every string in it, keys too, fit for UTF-8. A JSON escape can carry half of a UTF-16 pair
    into the model's text or a tool call, and canonical_json cannot encode one. Two halves that are a pair
    become their character; a half alone becomes U+FFFD. A string that holds none is returned as it is.
    """
    if isinstance(value, str):
        if _SURROGATE.search(value) is None:
            return value
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    if isinstance(value, Mapping):
        return {without_surrogates(key): without_surrogates(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_surrogates(item) for item in value]
    return value


def seal_shadow_record(record: Mapping[str, Any], public_key: X25519PublicKey, *, now: datetime) -> Sealed:
    """
    Seal one shadow record to the public key. The record gets a fresh salt
    (and recorded_at_utc from `now` if it has none); the sealed line shows
    only SEALED_LINE_FIELDS, with ledger_version "shadow-1". No lone
    surrogate stops a record being sealed (without_surrogates).
    """
    if not isinstance(public_key, X25519PublicKey):
        raise ShadowSealError("The shadow seals only to an X25519 public key")
    sealed_record = without_surrogates(record)
    sealed_record["ledger_version"] = SHADOW_LEDGER_VERSION
    if not sealed_record.get("recorded_at_utc"):
        sealed_record["recorded_at_utc"] = utc_text(now)
    sealed_record["salt"] = secrets.token_hex(SALT_BYTES)
    plaintext = canonical_json(sealed_record)
    seal_sha256 = sha256_hex(plaintext)
    ephemeral = X25519PrivateKey.generate()
    ephemeral_public = raw_public(ephemeral.public_key())
    key = box_key(ephemeral.exchange(public_key), ephemeral_public, raw_public(public_key))
    nonce = secrets.token_bytes(NONCE_BYTES)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, seal_sha256.encode("ascii"))
    values = {
        **{name: sealed_record.get(name) for name in PUBLIC_FIELDS},
        "sealed": True,
        "seal_sha256": seal_sha256,
    }
    return Sealed(
        line={name: values[name] for name in SEALED_LINE_FIELDS},
        box_line={
            "seal_sha256": seal_sha256,
            "box": base64.b64encode(ephemeral_public + nonce + ciphertext).decode("ascii"),
        },
        record=sealed_record,
    )


def open_shadow_box(seal_sha256: Any, box: Any, private_key: X25519PrivateKey) -> dict[str, Any]:
    """
    The record in a box, after checking that it opens with the private key
    and this seal_sha256, that its SHA-256 is seal_sha256, that it is in
    canonical form and that it holds a salt. Raises ShadowSealError otherwise.
    """
    if not isinstance(seal_sha256, str) or not _SHA256_HEX.fullmatch(seal_sha256):
        raise ShadowSealError("seal_sha256 is not a SHA-256 hash in lowercase hex")
    try:
        data = base64.b64decode(box, validate=True)
    except (binascii.Error, ValueError, TypeError):
        raise ShadowSealError("the box is not base64") from None
    if len(data) < KEY_BYTES + NONCE_BYTES + TAG_BYTES:
        raise ShadowSealError("the box is too short")
    ephemeral_public = data[:KEY_BYTES]
    nonce = data[KEY_BYTES : KEY_BYTES + NONCE_BYTES]
    recipient_public = raw_public(private_key.public_key())
    try:
        shared = private_key.exchange(X25519PublicKey.from_public_bytes(ephemeral_public))
        key = box_key(shared, ephemeral_public, recipient_public)
        plaintext = AESGCM(key).decrypt(nonce, data[KEY_BYTES + NONCE_BYTES :], seal_sha256.encode("ascii"))
    except (InvalidTag, ValueError):
        raise ShadowSealError("the box does not open with this key and seal, or it was changed") from None
    if sha256_hex(plaintext) != seal_sha256:
        raise ShadowSealError("the record's SHA-256 does not match seal_sha256")
    try:
        record = json.loads(plaintext.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ShadowSealError("the record is not JSON") from None
    if not isinstance(record, dict) or canonical_json(record) != plaintext:
        raise ShadowSealError("the record is not in canonical form")
    if not isinstance(record.get("salt"), str) or not _SALT_HEX.fullmatch(record["salt"]):
        raise ShadowSealError(f"the record has no salt of {SALT_BYTES} bytes")
    return record
