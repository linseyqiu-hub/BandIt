"""
Decision 1: client identity = HMAC-SHA256(secret, ip)[:16].
Pure functions — no Redis, no app.
"""

from ratelimit.identity import ip_key, log_id

SECRET = b"k" * 32


def test_ipv4_key_is_deterministic_and_hides_the_ip():
    key = ip_key("203.0.113.7", SECRET)

    assert key == ip_key("203.0.113.7", SECRET)           # same IP → same bucket
    assert len(key) == 16 and int(key, 16) >= 0            # 16 hex chars
    assert "203" not in key and "113" not in key           # no trace of the IP
    assert ip_key("203.0.113.7", b"x" * 32) != key         # secret changes every key
    assert ip_key("203.0.113.8", SECRET) != key


def test_ipv6_is_keyed_by_its_64_network():
    same_64_a = ip_key("2001:db8:1:2::1", SECRET)
    same_64_b = ip_key("2001:db8:1:2:ffff:ffff:ffff:9", SECRET)
    other_64 = ip_key("2001:db8:1:3::1", SECRET)

    assert same_64_a == same_64_b      # rotating inside one /64 doesn't help
    assert other_64 != same_64_a


def test_ipv4_mapped_ipv6_counts_as_the_ipv4_address():
    assert ip_key("::ffff:203.0.113.7", SECRET) == ip_key("203.0.113.7", SECRET)


def test_missing_or_odd_host_never_crashes():
    assert len(ip_key(None, SECRET)) == 16
    assert len(ip_key("testclient", SECRET)) == 16


def test_log_id_is_the_first_8_chars():
    key = ip_key("203.0.113.7", SECRET)
    assert log_id(key) == key[:8]
