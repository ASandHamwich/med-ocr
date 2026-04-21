"""FastAPI dependency providers for API resources."""

from fastapi import Request

from src.api.pipeline.dispatcher import PipelineDispatcher


def get_pipeline_dispatcher(request: Request) -> PipelineDispatcher:
    """Return pipeline dispatcher initialized during app startup."""
    return request.app.state.pipeline_dispatcher
