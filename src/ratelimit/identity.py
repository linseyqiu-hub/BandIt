"""
ratelimit/identity.py — who is this client? (decision 1)

The ONE place that decides a client's identity. Today: the IP address,
hashed. Later (user accounts): only client_key() changes, every caller
stays the same.

Where the IP comes from:
    uvicorn's proxy-headers support rewrites request.client.host from
    X-Forwarded-For, but ONLY when the direct peer is listed in
    FORWARDED_ALLOW_IPS (Caddy's address at launch). Untrusted peers
    can't fake it. Default trusts only 127.0.0.1.

Privacy:
    The raw IP never leaves this module. Callers get a 16-hex-char HMAC;
    logs use only its first 8 characters (log_id()).
"""

import hashlib
import hmac
from ipaddress import IPv6Address, ip_address, ip_network

from fastapi import Request

UNKNOWN_HOST = "unknown"   # no peer address (some test clients); all share one bucket


def ip_key(host: str | None, secret: bytes) -> str:
    """HMAC-SHA256(secret, normalized ip) as 16 hex chars.

    Normalization:
        - IPv4-mapped IPv6 (::ffff:1.2.3.4) → the IPv4 address
        - other IPv6 → its /64 network (one home or phone gets a whole /64,
          so keying single addresses would let one user rotate through
          billions of keys)
    """
    if not host:
        return _hmac16(secret, UNKNOWN_HOST.encode())

    try:
        ip = ip_address(host)
    except ValueError:
        # Not an IP (e.g. "testclient"). Hash the raw string; never crash here.
        return _hmac16(secret, host.encode())

    if isinstance(ip, IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        else:
            ip = ip_network(f"{ip}/64", strict=False).network_address

    return _hmac16(secret, ip.packed)


def client_key(request: Request, secret: bytes) -> str:
    """The swap point for user accounts later. Today: key by IP."""
    host = request.client.host if request.client else None
    return ip_key(host, secret)


def log_id(key: str) -> str:
    """What may appear in logs: the first 8 hex chars of the key."""
    return key[:8]


def _hmac16(secret: bytes, message: bytes) -> str:
    return hmac.new(secret, message, hashlib.sha256).hexdigest()[:16]