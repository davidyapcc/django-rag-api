import ipaddress

from django.conf import settings


class ClientIPMiddleware:
    """Behind a proxy that reports the client's address in its own header, make that the only
    X-Forwarded-For entry: rate limits key on it, and a client can prepend anything to the list."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        ip = request.META.get(settings.CLIENT_IP_HEADER)
        if ip:
            request.META["HTTP_X_FORWARDED_FOR"] = _rate_limit_key(ip)
        return self.get_response(request)


def _rate_limit_key(ip: str) -> str:
    """One IPv6 visitor usually owns a whole /64, so that block is the client."""
    if ":" not in ip:
        return ip
    try:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False).network_address)
    except ValueError:
        return ip
