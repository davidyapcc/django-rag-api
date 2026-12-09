from django.urls import path
from rest_framework.routers import DefaultRouter

from .views import AgentRunViewSet, AskView, QueryViewSet

router = DefaultRouter()
router.register("queries", QueryViewSet, basename="query")
router.register("agent/runs", AgentRunViewSet, basename="agent-run")

urlpatterns = [path("ask/", AskView.as_view(), name="ask"), *router.urls]
