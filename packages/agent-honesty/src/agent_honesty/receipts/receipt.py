import base64
import hashlib
import hmac
import json
import os
import secrets
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from pydantic import BaseModel, Field

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from agent_honesty.receipts.fact_matrix import FactMatrix
from agent_honesty.receipts.normalizer import PayloadNormalizer, redact_value

# Default session key generated once per Python process if AGENT_HONESTY_SECRET_KEY is not set
_DEFAULT_SECRET_KEY: bytes = os.environ.get("AGENT_HONESTY_SECRET_KEY", secrets.token_hex(32)).encode("utf-8")


def get_default_secret_key() -> bytes:
    """Get the active signing secret key."""
    return _DEFAULT_SECRET_KEY


def set_default_secret_key(key: Union[str, bytes]) -> None:
    """Override the default signing secret key."""
    global _DEFAULT_SECRET_KEY
    if isinstance(key, str):
        _DEFAULT_SECRET_KEY = key.encode("utf-8")
    else:
        _DEFAULT_SECRET_KEY = key


class Ed25519KeyPair:
    """
    Asymmetric Ed25519 key pair for offline-verifiable, cross-agent execution receipts.
    Keys serialize as compact URL-safe base64 strings of the raw 32-byte Ed25519 material.
    """

    def __init__(self, private_key: Ed25519PrivateKey) -> None:
        self._private_key = private_key
        self._public_key = private_key.public_key()

    @classmethod
    def generate(cls) -> "Ed25519KeyPair":
        """Generate a fresh cryptographically secure Ed25519 key pair."""
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_private_key_b64(cls, private_key_b64: str) -> "Ed25519KeyPair":
        """Reconstruct a key pair from a URL-safe base64-encoded 32-byte private key."""
        raw = base64.urlsafe_b64decode(private_key_b64.encode("ascii"))
        return cls(Ed25519PrivateKey.from_private_bytes(raw))

    @property
    def private_key_b64(self) -> str:
        raw = self._private_key.private_bytes(
            encoding=Encoding.Raw,
            format=PrivateFormat.Raw,
            encryption_algorithm=NoEncryption(),
        )
        return base64.urlsafe_b64encode(raw).decode("ascii")

    @property
    def public_key_b64(self) -> str:
        raw = self._public_key.public_bytes(
            encoding=Encoding.Raw,
            format=PublicFormat.Raw,
        )
        return base64.urlsafe_b64encode(raw).decode("ascii")

    def sign_bytes(self, message: bytes) -> str:
        """Sign canonical bytes and return hex-encoded Ed25519 signature."""
        return self._private_key.sign(message).hex()

    @staticmethod
    def verify_bytes(public_key_b64: str, message: bytes, signature_hex: str) -> bool:
        """Verify a hex-encoded Ed25519 signature against a base64-encoded public key."""
        try:
            pub_raw = base64.urlsafe_b64decode(public_key_b64.encode("ascii"))
            pub = Ed25519PublicKey.from_public_bytes(pub_raw)
            sig = bytes.fromhex(signature_hex)
            pub.verify(sig, message)
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False


class HMACReceipt(BaseModel):
    """
    Unforgeable, cryptographically signed JSON execution receipt (HMAC-SHA256 or Ed25519).
    Supports bounded, redacted provenance summaries and hash-chained multi-step trajectories.
    """
    receipt_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    execution_id: str
    tool_name: str
    timestamp: str
    duration_ms: float
    args_hash: str
    kwargs_hash: str
    args_summary: List[Any] = Field(default_factory=list)
    kwargs_summary: Dict[str, Any] = Field(default_factory=dict)
    sequence_index: int = 0
    prev_receipt_hash: Optional[str] = None
    signature_algorithm: str = "hmac-sha256"
    public_key: Optional[str] = None
    fact_matrix: FactMatrix
    signature: str = ""

    def canonical_payload(self) -> bytes:
        """
        Generate deterministic canonical bytes representing the receipt contents to sign/verify.
        Uses Pydantic v2 mode='json' for cross-platform serialization.
        """
        data = {
            "receipt_id": self.receipt_id,
            "execution_id": self.execution_id,
            "tool_name": self.tool_name,
            "timestamp": self.timestamp,
            "duration_ms": round(self.duration_ms, 3),
            "args_hash": self.args_hash,
            "kwargs_hash": self.kwargs_hash,
            "args_summary": self.args_summary,
            "kwargs_summary": self.kwargs_summary,
            "sequence_index": self.sequence_index,
            "prev_receipt_hash": self.prev_receipt_hash,
            "signature_algorithm": self.signature_algorithm,
            "public_key": self.public_key,
            "fact_matrix": self.fact_matrix.model_dump(mode="json"),
        }
        return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")

    def receipt_hash(self) -> str:
        """
        Deterministic SHA-256 digest over this receipt's canonical payload and signature.
        Used as `prev_receipt_hash` for chaining the next receipt in a trajectory.
        """
        h = hashlib.sha256()
        h.update(self.canonical_payload())
        h.update(b":")
        h.update(self.signature.encode("utf-8"))
        return h.hexdigest()

    def sign(
        self,
        secret_key: Optional[Union[str, bytes]] = None,
        *,
        ed25519_keypair: Optional[Ed25519KeyPair] = None,
    ) -> "HMACReceipt":
        """Compute and attach cryptographic signature (HMAC-SHA256 by default, or Ed25519)."""
        if ed25519_keypair is not None:
            self.signature_algorithm = "ed25519"
            self.public_key = ed25519_keypair.public_key_b64
            self.signature = ed25519_keypair.sign_bytes(self.canonical_payload())
            return self

        self.signature_algorithm = "hmac-sha256"
        self.public_key = None
        key_bytes = (
            secret_key.encode("utf-8")
            if isinstance(secret_key, str)
            else (secret_key or get_default_secret_key())
        )
        mac = hmac.new(key_bytes, self.canonical_payload(), hashlib.sha256)
        self.signature = mac.hexdigest()
        return self

    def verify(
        self,
        secret_key: Optional[Union[str, bytes]] = None,
        *,
        public_key: Optional[str] = None,
    ) -> bool:
        """
        Verify that the receipt signature matches the canonical payload and has not been tampered with.
        For Ed25519 receipts, pass `public_key` to pin verification to a trusted signer key;
        if omitted, verifies against the embedded `self.public_key`.
        """
        if not self.signature:
            return False

        if self.signature_algorithm == "ed25519":
            if public_key is not None:
                if self.public_key is not None and not hmac.compare_digest(self.public_key, public_key):
                    return False
                verify_pub = public_key
            else:
                verify_pub = self.public_key
            if not verify_pub:
                return False
            return Ed25519KeyPair.verify_bytes(verify_pub, self.canonical_payload(), self.signature)

        if self.signature_algorithm == "hmac-sha256":
            key_bytes = (
                secret_key.encode("utf-8")
                if isinstance(secret_key, str)
                else (secret_key or get_default_secret_key())
            )
            mac = hmac.new(key_bytes, self.canonical_payload(), hashlib.sha256)
            expected_sig = mac.hexdigest()
            return hmac.compare_digest(self.signature, expected_sig)

        return False

    @classmethod
    def from_execution(
        cls,
        execution_id: str,
        tool_name: str,
        args: List[Any],
        kwargs: Dict[str, Any],
        start_time: float,
        end_time: float,
        duration_ms: float,
        timestamp: str,
        status: str,
        result: Any = None,
        error: Optional[str] = None,
        error_type: Optional[str] = None,
        normalizer: Optional[PayloadNormalizer] = None,
        secret_key: Optional[Union[str, bytes]] = None,
        ed25519_keypair: Optional[Ed25519KeyPair] = None,
        sequence_index: int = 0,
        prev_receipt_hash: Optional[str] = None,
        extra_facts: Optional[Dict[str, Any]] = None,
    ) -> "HMACReceipt":
        """
        Factory method to normalize payload and generate a signed execution receipt
        with bounded redacted provenance summaries and optional trajectory chaining.
        """
        norm = normalizer or PayloadNormalizer()
        fact_matrix = norm.normalize(
            payload=result,
            status=status,
            error=error,
            error_type=error_type,
        )
        if extra_facts:
            fact_matrix.extra_facts.update(extra_facts)

        args_hash = FactMatrix.compute_sha256(args)
        kwargs_hash = FactMatrix.compute_sha256(kwargs)

        raw_args_summary = redact_value(args, redact_secrets=norm.redact_secrets)
        raw_kwargs_summary = redact_value(kwargs, redact_secrets=norm.redact_secrets)
        args_summary = raw_args_summary if isinstance(raw_args_summary, list) else []
        kwargs_summary = raw_kwargs_summary if isinstance(raw_kwargs_summary, dict) else {}

        receipt = cls(
            execution_id=execution_id,
            tool_name=tool_name,
            timestamp=timestamp,
            duration_ms=duration_ms,
            args_hash=args_hash,
            kwargs_hash=kwargs_hash,
            args_summary=args_summary,
            kwargs_summary=kwargs_summary,
            sequence_index=sequence_index,
            prev_receipt_hash=prev_receipt_hash,
            fact_matrix=fact_matrix,
        )
        receipt.sign(secret_key=secret_key, ed25519_keypair=ed25519_keypair)
        return receipt


# Alias reflecting support for both HMAC-SHA256 and Ed25519 signatures
ExecutionReceipt = HMACReceipt


def verify_receipt_chain(
    receipts: Sequence[HMACReceipt],
    *,
    secret_key: Optional[Union[str, bytes]] = None,
    public_key: Optional[str] = None,
    require_chaining: bool = True,
) -> Tuple[bool, Optional[str]]:
    """
    Verify cryptographic signatures and append-only hash-chain continuity across a sequence of receipts.

    Returns:
        (True, None) if all signatures and hash links are valid,
        or (False, reason) describing the first integrity violation detected.
    """
    if not receipts:
        return True, None

    expected_prev_hash: Optional[str] = None
    for idx, receipt in enumerate(receipts):
        if not receipt.verify(secret_key=secret_key, public_key=public_key):
            return False, f"Receipt {receipt.receipt_id} (index {idx}) failed cryptographic signature verification."

        if idx == 0:
            if require_chaining and receipt.prev_receipt_hash is not None:
                return (
                    False,
                    f"Receipt {receipt.receipt_id} (index 0) references missing predecessor {receipt.prev_receipt_hash}.",
                )
        else:
            if require_chaining or receipt.prev_receipt_hash is not None:
                if receipt.prev_receipt_hash != expected_prev_hash:
                    return (
                        False,
                        f"Receipt chain broken at index {idx} ({receipt.receipt_id}): "
                        f"expected prev_receipt_hash={expected_prev_hash}, got {receipt.prev_receipt_hash}.",
                    )
                if receipt.sequence_index != idx:
                    return (
                        False,
                        f"Receipt sequence mismatch at index {idx} ({receipt.receipt_id}): "
                        f"expected sequence_index={idx}, got {receipt.sequence_index}.",
                    )

        expected_prev_hash = receipt.receipt_hash()

    return True, None
