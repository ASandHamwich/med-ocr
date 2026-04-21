"""Unit tests for API pipeline dispatcher selection and routing."""

from __future__ import annotations

from src.api.pipeline.dispatcher import PipelineDispatcher


class _FakePipeline:
    """Simple fake pipeline returning deterministic output for dispatcher tests."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: int = 0

    def run_uploaded_document(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
    ) -> tuple[str, dict, float]:
        self.calls += 1
        return self.name, {"filename": filename, "content_type": content_type}, 0.12


def test_dispatcher_routes_to_requested_pipeline() -> None:
    ocr_pipeline = _FakePipeline("ocr")
    llm_pipeline = _FakePipeline("llm")
    dispatcher = PipelineDispatcher(
        ocr_pipeline=ocr_pipeline,
        llm_pipeline=llm_pipeline,
        default_pipeline="ocr",
    )

    doc_type, payload, elapsed = dispatcher.run_uploaded_document(
        "llm",
        file_bytes=b"abc",
        filename="sample.pdf",
        content_type="application/pdf",
    )

    assert doc_type == "llm"
    assert payload["filename"] == "sample.pdf"
    assert payload["content_type"] == "application/pdf"
    assert elapsed == 0.12
    assert ocr_pipeline.calls == 0
    assert llm_pipeline.calls == 1
