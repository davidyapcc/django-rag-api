"""Password guessing is slowed on every login form and endpoint."""

import pytest
from django.test import Client
from django.utils.crypto import get_random_string
from rest_framework.test import APIClient
from rest_framework.throttling import ScopedRateThrottle

pytestmark = pytest.mark.django_db

DOORS = ["/login/", "/admin/login/", "/api/v1/auth/token/"]


@pytest.fixture(autouse=True)
def one_login_an_hour(monkeypatch):
    monkeypatch.setattr(ScopedRateThrottle, "THROTTLE_RATES", {"login": "1/hour"})


def guess(client, url, **meta):
    form = {"username": "alice", "password": get_random_string(20)}
    return client.post(url, form, **meta).status_code


@pytest.mark.parametrize("url", DOORS)
def test_guessing_is_limited_per_address(url):
    assert guess(Client(), url) != 429
    assert guess(Client(), url) == 429
    assert guess(Client(), url, REMOTE_ADDR="198.51.100.2") != 429


def test_front_doors_share_one_limit():
    assert guess(Client(), "/login/") != 429
    assert guess(Client(), "/admin/login/") == 429
    assert guess(Client(), "/api/v1/auth/token/") == 429


@pytest.mark.parametrize("url", ["/login/", "/admin/login/"])
def test_signing_in_does_not_give_a_fresh_limit(url, user, other_user):
    assert guess(Client(), url) != 429
    for account in (user, other_user):
        client = Client()
        client.force_login(account)
        assert guess(client, url) == 429


@pytest.mark.parametrize("url", ["/login/", "/admin/login/"])
def test_viewing_the_form_is_not_counted(client, url):
    assert client.get(url).status_code == 200
    assert client.get(url).status_code == 200
    assert guess(client, url) != 429


def test_authenticated_api_caller_gets_no_fresh_limit(user, other_user):
    # Holds even if TokenView stops ignoring credentials.
    url = "/api/v1/auth/token/"
    assert guess(APIClient(), url) != 429
    for account in (user, other_user):
        client = APIClient()
        client.force_authenticate(account)
        assert guess(client, url) == 429
