"""
src/agent/wire.py

What the brain and the agent share: identities (self-signed certificates), TLS contexts that trust exactly one
certificate, and length-prefixed JSON messages. Pairing binds both certificates to the one-time code with SPAKE2, so
someone in the middle of the first connection can neither read the code nor swap a certificate.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import ipaddress
import json
import os
import socket
import ssl
import struct
from typing import Any, Dict, Optional, Tuple

PORT, PAIR_PORT, FIND_PORT = 47800, 47801, 47802
FIND_MSG = b"ASH_DISCOVER_1"
MAX_MSG = 8 * 1024 * 1024
MAX_REQUEST = 64 * 1024                  # nothing a brain asks is bigger than this


def send(sock, obj: Dict[str, Any]) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    if len(data) > MAX_MSG:
        raise ValueError("message too big")
    sock.sendall(struct.pack(">I", len(data)) + data)


def _exactly(sock, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        part = sock.recv(n - len(out))
        if not part:
            raise ConnectionError("closed")
        out += part
    return bytes(out)


def recv(sock, limit: int = MAX_MSG) -> Dict[str, Any]:
    n = struct.unpack(">I", _exactly(sock, 4))[0]
    if n > limit:
        raise ValueError("message too big")
    obj = json.loads(_exactly(sock, n).decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    return obj


def identity(folder: str, name: str) -> Tuple[str, str]:
    """(certificate path, key path), made once."""
    cert_path, key_path = os.path.join(folder, "identity.crt"), os.path.join(folder, "identity.key")
    if os.path.exists(cert_path) and os.path.exists(key_path):
        return cert_path, key_path
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    os.makedirs(folder, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    who = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name[:60] or "ash")])
    now = datetime.datetime.now(datetime.timezone.utc)
    ski = x509.SubjectKeyIdentifier.from_public_key(key.public_key())
    cert = (x509.CertificateBuilder().subject_name(who).issuer_name(who).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=2))
            .not_valid_after(now + datetime.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(ski, critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ski), critical=False)
            .sign(key, hashes.SHA256()))
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    with open(cert_path, "wb") as fh:
        fh.write(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def context(server: bool, cert: str, key: str, trust: Optional[str] = None) -> ssl.SSLContext:
    """TLS 1.3. With `trust` (a PEM certificate) the other side must prove it holds that one; without it, only for pairing."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.load_cert_chain(cert, key)
    if trust:
        ctx.load_verify_locations(cadata=trust)
        ctx.verify_mode = ssl.CERT_REQUIRED
    else:
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def proof(secret: bytes, role: str, agent_der: bytes, brain_pem: str) -> str:
    msg = role.encode() + hashlib.sha256(agent_der).digest() + hashlib.sha256(brain_pem.encode()).digest()
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def local_address(ip: str) -> bool:
    """A home-network address. Anything else is turned away: this is not for the internet."""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return a.is_private or a.is_link_local or a.is_loopback


def connect(host: str, port: int, ctx: ssl.SSLContext, timeout: float = 8.0) -> ssl.SSLSocket:
    ip = socket.gethostbyname(host)
    if not local_address(ip):
        raise OSError("not a local network address")
    raw = socket.create_connection((ip, port), timeout)
    try:
        return ctx.wrap_socket(raw)
    except Exception:
        raw.close()
        raise
