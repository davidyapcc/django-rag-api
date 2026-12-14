from django.conf import settings


class ClientIPMiddleware:
    """Behind a proxy that reports the client's address in its own header, make that the only
    X-Forwarded-For entry: rate limits key on it, and a client can prepend anything to the list."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        ip = request.META.get(settings.CLIENT_IP_HEADER)
        if ip:
            request.META["HTTP_X_FORWARDED_FOR"] = ip
        return self.get_response(request)
