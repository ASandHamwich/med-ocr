"""FastAPI dependency providers for API resources."""

from dataclasses import dataclass

from fastapi import Request

from src.api.pipeline.dispatcher import PipelineDispatcher


@dataclass(frozen=True)
class EvaluationSettings:
    """
    Runtime settings controlling request-level evaluation persistence.

    Attributes:
        enabled (bool): Whether to persist evaluation rows for incoming requests.
        db_path (str): SQLite database path for evaluation storage.
    """

    enabled: bool
    db_path: str


def get_pipeline_dispatcher(request: Request) -> PipelineDispatcher:
    """
    Resolve the startup-initialized pipeline dispatcher from FastAPI app state.

    Args:
        request (Request): Incoming FastAPI request object.

    Returns:
        PipelineDispatcher: Dispatcher that routes to OCR or LLM pipeline.
    """
    return request.app.state.pipeline_dispatcher


def get_evaluation_settings(request: Request) -> EvaluationSettings:
    """
    Resolve evaluation persistence settings from FastAPI app state.

    Args:
        request (Request): Incoming FastAPI request object.

    Returns:
        EvaluationSettings: Effective evaluation tracking configuration.
    """
    return EvaluationSettings(
        enabled=bool(getattr(request.app.state, "evaluation_enabled", True)),
        db_path=str(
            getattr(request.app.state, "evaluation_db_path", "data/evaluation.sqlite3")
        ),
    )
