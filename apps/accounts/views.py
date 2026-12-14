from rest_framework import generics, permissions
from rest_framework_simplejwt.views import TokenObtainPairView

from apps.web.throttle import LoginThrottle

from .serializers import MeSerializer, RegisterSerializer


class RegisterView(generics.CreateAPIView):
    serializer_class = RegisterSerializer
    permission_classes = [permissions.AllowAny]
    authentication_classes: list = []
    throttle_scope = "register"


class TokenView(TokenObtainPairView):
    throttle_classes = [LoginThrottle]
    throttle_scope = "login"


class MeView(generics.RetrieveAPIView):
    serializer_class = MeSerializer

    def get_object(self):
        return self.request.user
