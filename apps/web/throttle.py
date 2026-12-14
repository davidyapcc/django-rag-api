from functools import wraps
from typing import Any, cast

from django.http import HttpResponse
from rest_framework.throttling import ScopedRateThrottle


class _Scope:
    def __init__(self, scope: str) -> None:
        self.throttle_scope = scope


class LoginThrottle(ScopedRateThrottle):
    """Keyed on the address even when signed in: each Guest or new account would otherwise
    bring a fresh set of password guesses."""

    def get_cache_key(self, request, view):
        return self.cache_format % {"scope": self.scope, "ident": self.get_ident(request)}


def allowed(request, scope: str, throttle: type[ScopedRateThrottle] = ScopedRateThrottle) -> bool:
    """Apply the API's per-user (or per-IP when anonymous) rate limits to the web pages."""
    # ScopedRateThrottle only reads `throttle_scope` from the view.
    return throttle().allow_request(request, cast(Any, _Scope(scope)))


def limit_logins(view):
    """Count every password attempt posted to a login form against the `login` rate."""

    @wraps(view)
    def limited(request, *args, **kwargs):
        if request.method == "POST" and not allowed(request, "login", LoginThrottle):
            return HttpResponse("Too many login attempts. Try again later.", status=429)
        return view(request, *args, **kwargs)

    return limited
