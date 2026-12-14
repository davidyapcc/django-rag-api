from rest_framework import serializers

from apps.documents.models import Chunk

from .models import AgentRun, Query


class AskSerializer(serializers.Serializer):
    question = serializers.CharField(max_length=2000)
    document_ids = serializers.ListField(child=serializers.IntegerField(), required=False, max_length=50)
    top_k = serializers.IntegerField(required=False, min_value=1, max_value=20)
    predecessor = serializers.IntegerField(
        required=False,
        min_value=1,
        source="predecessor_id",
        help_text="An earlier Query of yours; makes this Query a Follow-up.",
    )


class CitationSerializer(serializers.ModelSerializer):
    chunk_id = serializers.IntegerField(source="id")
    document_id = serializers.IntegerField()
    document_title = serializers.CharField(source="document.title")

    class Meta:
        model = Chunk
        fields = ["chunk_id", "document_id", "document_title", "index", "text"]


class QuerySerializer(serializers.ModelSerializer):
    citations = CitationSerializer(source="cited_chunks", many=True, read_only=True)

    class Meta:
        model = Query
        fields = [
            "id",
            "predecessor",
            "question",
            "standalone_question",
            "answer",
            "citations",
            "provider",
            "model",
            "input_tokens",
            "output_tokens",
            "embedding_tokens",
            "cost_usd",
            "latency_ms",
            "created_at",
        ]
        read_only_fields = fields


class UsageSummarySerializer(serializers.Serializer):
    queries = serializers.IntegerField()
    agent_runs = serializers.IntegerField()
    input_tokens = serializers.IntegerField()
    output_tokens = serializers.IntegerField()
    embedding_tokens = serializers.IntegerField()
    cost_usd = serializers.DecimalField(max_digits=14, decimal_places=8)


class AgentRunRequestSerializer(serializers.Serializer):
    question = serializers.CharField(max_length=2000)
    document_ids = serializers.ListField(child=serializers.IntegerField(), required=False, max_length=50)
    runtime = serializers.ChoiceField(
        choices=AgentRun.Runtime.choices,
        required=False,
        help_text="loop (hand-written tool loop) or langgraph; defaults to AGENT_RUNTIME.",
    )


class AgentStepSerializer(serializers.Serializer):
    step = serializers.IntegerField(help_text="The model call that asked for this tool call.")
    tool = serializers.CharField()
    arguments = serializers.DictField()
    is_error = serializers.BooleanField()
    repeated = serializers.BooleanField(
        default=False, help_text="The same call already ran in this run, so it was not run again."
    )
    result_count = serializers.IntegerField()
    latency_ms = serializers.IntegerField()


class AgentRunSerializer(serializers.ModelSerializer):
    citations = CitationSerializer(source="cited_chunks", many=True, read_only=True)
    steps = AgentStepSerializer(many=True, read_only=True)

    class Meta:
        model = AgentRun
        fields = [
            "id",
            "question",
            "answer",
            "status",
            "runtime",
            "citations",
            "steps",
            "provider",
            "model",
            "model_calls",
            "input_tokens",
            "output_tokens",
            "embedding_tokens",
            "cost_usd",
            "latency_ms",
            "created_at",
        ]
        read_only_fields = fields
