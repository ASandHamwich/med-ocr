"""FastAPI application entrypoint and startup resource initialization."""

from contextlib import asynccontextmanager
from typing import AsyncIterator, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from src.api.errors import error_response
from src.api.pipeline.dispatcher import PipelineDispatcher, PipelineName
from src.api.pipeline.llm_pipeline import LLMPipeline
from src.api.pipeline.ocr_pipeline import OCRPipeline
from src.api.routes import router
from src.classification.document_classifier import DocumentClassifier
from src.evaluation.db import get_connection
from src.ocr.engine.build import build_ocr_engine
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Configure logging and initialize shared resources for API request handling.

    Args:
        app (FastAPI): FastAPI application instance.

    Yields:
        None: Returns control to FastAPI after startup setup.
    """
    # Set up logging
    logger = setup_logging()
    logger.info("Initialising resources...")

    # Set up OCR engine (PaddleOCR or Tesseract, accordingly to config)
    ocr_config = load_yaml_config("config/ocr.yaml")
    app.state.ocr_engine = build_ocr_engine(ocr_config)
    
    # Initialise document classifier
    classifier_config = load_yaml_config("config/document_classifier.yaml")
    app.state.classifier = DocumentClassifier(classifier_config)

    # Initialise OCR pipeline
    app.state.preprocessing_config = load_yaml_config("config/preprocessing.yaml")
    app.state.ocr_pipeline = OCRPipeline(
        ocr_engine=app.state.ocr_engine,
        classifier=app.state.classifier,
        preprocessing_config=app.state.preprocessing_config,
        document_loading_config=ocr_config.get("ocr", {}).get("document_loading", {}),
    )

    # Initialise LLM pipeline
    app.state.llm_pipeline = LLMPipeline(
        llm_config=ocr_config.get("llm", {}),
        document_loading_config=ocr_config.get("ocr", {}).get("document_loading", {}),
    )
    
    # Set default pipeline according to config
    default_pipeline = (
        str(ocr_config.get("api", {}).get("default_pipeline", "ocr")).strip().lower()
    )
    if default_pipeline not in {"ocr", "llm"}:
        raise ValueError("config api.default_pipeline must be either 'ocr' or 'llm'")
    
    # Set pipeline dispatcher
    app.state.pipeline_dispatcher = PipelineDispatcher(
        ocr_pipeline=app.state.ocr_pipeline,
        llm_pipeline=app.state.llm_pipeline,
        default_pipeline=cast(PipelineName, default_pipeline),
    )
    app.state.default_pipeline = default_pipeline

    # Initialise evaluation persistence (enabled by default).
    evaluation_config = ocr_config.get("evaluation", {})
    app.state.evaluation_enabled = bool(evaluation_config.get("enabled", True))
    app.state.evaluation_db_path = str(
        evaluation_config.get("db_path", "data/evaluation.sqlite3")
    )
    if app.state.evaluation_enabled:
        evaluation_connection = get_connection(
            app.state.evaluation_db_path,
            initialize=True,
        )
        evaluation_connection.close()
        logger.info(
            "Evaluation tracking enabled | db_path=%s",
            app.state.evaluation_db_path,
        )
    else:
        logger.info("Evaluation tracking disabled in configuration.")

    logger.info(
        "Resources initialised; service ready. Begin by sending documents to /ocr (default pipeline=%s).",
        app.state.default_pipeline,
    )
    yield
    logger.info("Server closing...")


app = FastAPI(lifespan=lifespan)
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    """
    Enforce standardized API error payload for request validation failures.

    File-field validation issues are mapped to `file_missing` (400). 
    All other validation failures are collapsed to internal server error.
    """
    logger.exception(
        "Request validation failed | path=%s",
        request.url.path,
        exc_info=exc,
    )

    has_file_error = any(
        "file" in {str(part) for part in error.get("loc", ())}
        for error in exc.errors()
    )
    if has_file_error:
        return error_response(400, "file_missing")

    return error_response(500, "internal_server_error")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """
    Enforce standardized API error payload for uncaught runtime exceptions.

    Public response is intentionally minimal; full traceback remains in logs.
    """
    logger.exception("Unhandled API exception | path=%s", request.url.path, exc_info=exc)
    return error_response(500, "internal_server_error")
