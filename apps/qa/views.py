from django.db.models import Count, Sum
from drf_spectacular.utils import extend_schema
from rest_framework import generics, mixins, status, viewsets
from rest_framework.decorators import action
from rest_framework.request import Request
from rest_framework.response import Response

from apps.core.budget import BudgetExceededError
from rag.providers import ProviderError

from .agent import run_agent
from .models import AgentRun, Query
from .serializers import (
    AgentRunRequestSerializer,
    AgentRunSerializer,
    AskSerializer,
    QuerySerializer,
    UsageSummarySerializer,
)
from .services import DocumentNotReadyError, PredecessorNotFoundError, ask


class AskView(generics.GenericAPIView):
    serializer_class = AskSerializer
    throttle_scope = "ask"

    @extend_schema(request=AskSerializer, responses={201: QuerySerializer, 404: None, 409: None})
    def post(self, request: Request) -> Response:
        ser = self.get_serializer(data=request.data)
        ser.is_valid(raise_exception=True)
        try:
            query = ask(request.user, **ser.validated_data)
        except PredecessorNotFoundError:
            return Response({"detail": "Predecessor query not found."}, status=status.HTTP_404_NOT_FOUND)
        except DocumentNotReadyError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_409_CONFLICT)
        except BudgetExceededError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_429_TOO_MANY_REQUESTS)
        except ProviderError:
            return Response({"detail": "LLM provider unavailable"}, status=status.HTTP_502_BAD_GATEWAY)
        return Response(QuerySerializer(query).data, status=status.HTTP_201_CREATED)


class QueryViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, viewsets.GenericViewSet):
    serializer_class = QuerySerializer

    def get_queryset(self):
        return Query.objects.filter(owner=self.request.user).prefetch_related("cited_chunks__document")

    @extend_schema(responses={200: UsageSummarySerializer})
    @action(detail=False, methods=["get"])
    def usage(self, request: Request) -> Response:
        """Tokens and cost of the Owner's Queries and Agent runs together."""
        sums = {f: Sum(f) for f in ("input_tokens", "output_tokens", "embedding_tokens", "cost_usd")}
        queries, runs = (
            model.objects.filter(owner_id=request.user.pk).aggregate(n=Count("id"), **sums)
            for model in (Query, AgentRun)
        )
        data = {f: (queries[f] or 0) + (runs[f] or 0) for f in sums}
        data |= {"queries": queries["n"], "agent_runs": runs["n"]}
        return Response(UsageSummarySerializer(data).data)


class AgentRunViewSet(mixins.ListModelMixin, mixins.RetrieveModelMixin, viewsets.GenericViewSet):
    """The research agent: POST a question, and the model searches your Documents with tools
    before answering. Each run records its tool calls, Citations and cost."""

    serializer_class = AgentRunSerializer
    throttle_scope = "agent"

    def get_queryset(self):
        return AgentRun.objects.filter(owner=self.request.user).prefetch_related("cited_chunks__document")

    def get_throttles(self):
        return super().get_throttles() if self.action == "create" else []  # reads aren't throttled

    @extend_schema(
        request=AgentRunRequestSerializer,
        responses={201: AgentRunSerializer, 409: None, 429: None, 502: None},
    )
    def create(self, request: Request) -> Response:
        ser = AgentRunRequestSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        try:
            agent_run = run_agent(request.user, **ser.validated_data)
        except DocumentNotReadyError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_409_CONFLICT)
        except BudgetExceededError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_429_TOO_MANY_REQUESTS)
        except ProviderError:
            return Response({"detail": "LLM provider unavailable"}, status=status.HTTP_502_BAD_GATEWAY)
        return Response(AgentRunSerializer(agent_run).data, status=status.HTTP_201_CREATED)
