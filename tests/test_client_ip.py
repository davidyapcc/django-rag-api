"""Signed-out rate limits key on the address the edge proxy reports, not on X-Forwarded-For."""

import pytest
from rest_framework.throttling import ScopedRateThrottle


@pytest.fixture
def one_register_an_hour(monkeypatch):
    monkeypatch.setattr(ScopedRateThrottle, "THROTTLE_RATES", {"register": "1/hour"})


def register(api, ip, forged):
    meta = {"HTTP_CF_CONNECTING_IP": ip, "HTTP_X_FORWARDED_FOR": f"{forged}, {ip}"}
    return api.post("/api/v1/auth/register/", {}, format="json", **meta).status_code


@pytest.mark.django_db
def test_forged_forwarded_for_does_not_reset_the_limit(api, settings, one_register_an_hour):
    settings.CLIENT_IP_HEADER = "HTTP_CF_CONNECTING_IP"

    assert register(api, "198.51.100.1", "203.0.113.1") == 400
    assert register(api, "198.51.100.1", "203.0.113.2") == 429
    assert register(api, "198.51.100.2", "203.0.113.2") == 400  # another visitor, own limit


@pytest.mark.django_db
def test_addresses_in_one_ipv6_block_share_a_limit(api, settings, one_register_an_hour):
    settings.CLIENT_IP_HEADER = "HTTP_CF_CONNECTING_IP"

    assert register(api, "2001:db8:1:1::1", "203.0.113.1") == 400
    assert register(api, "2001:db8:1:1:ffff::2", "203.0.113.1") == 429
    assert register(api, "2001:db8:1:2::1", "203.0.113.1") == 400


@pytest.mark.django_db
def test_header_is_ignored_unless_configured(api, settings, one_register_an_hour):
    settings.CLIENT_IP_HEADER = ""

    assert register(api, "198.51.100.1", "203.0.113.1") == 400
    assert register(api, "198.51.100.1", "203.0.113.2") == 400
