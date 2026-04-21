"""Unit tests for API pipeline dispatcher selection and routing."""

from __future__ import annotations

from src.api.pipeline.dispatcher import PipelineDispatcher


class _FakePipeline:
    """Simple fake pipeline returning deterministic output for dispatcher tests."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: int = 0
        self.last_trace_id: str | None = None

    def run_uploaded_document(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        *,
        trace_id: str | None = None,
    ) -> tuple[str, dict, float, dict[str, float]]:
        self.calls += 1
        self.last_trace_id = trace_id
        return (
            self.name,
            {"filename": filename, "content_type": content_type, "trace_id": trace_id},
            0.12,
            {"document_loading": 0.01, "classification": 0.02},
        )


def test_dispatcher_routes_to_requested_pipeline() -> None:
    ocr_pipeline = _FakePipeline("ocr")
    llm_pipeline = _FakePipeline("llm")
    dispatcher = PipelineDispatcher(
        ocr_pipeline=ocr_pipeline,
        llm_pipeline=llm_pipeline,
        default_pipeline="ocr",
    )

    doc_type, payload, elapsed, stage_timings = dispatcher.run_uploaded_document(
        "llm",
        file_bytes=b"abc",
        filename="sample.pdf",
        content_type="application/pdf",
        trace_id="trace-123",
    )

    assert doc_type == "llm"
    assert payload["filename"] == "sample.pdf"
    assert payload["content_type"] == "application/pdf"
    assert payload["trace_id"] == "trace-123"
    assert elapsed == 0.12
    assert stage_timings["document_loading"] == 0.01
    assert stage_timings["classification"] == 0.02
    assert ocr_pipeline.calls == 0
    assert llm_pipeline.calls == 1
    assert llm_pipeline.last_trace_id == "trace-123"
