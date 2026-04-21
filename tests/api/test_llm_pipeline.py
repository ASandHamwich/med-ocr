"""Unit tests for LLM pipeline orchestration."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from PIL import Image

from src.api.pipeline.llm_pipeline import LLMPipeline


class _FakeLLMClient:
    """Fake LLM client returning queued JSON payloads."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = responses
        self.calls: int = 0

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        page_images: list[Image.Image],
    ) -> dict[str, Any]:
        assert system_prompt
        assert user_prompt
        assert page_images
        payload = self.responses[self.calls]
        self.calls += 1
        return payload


def _image() -> Image.Image:
    """Create a small RGB image for pipeline tests."""
    return Image.new("RGB", (80, 80), color="white")


def _png_bytes() -> bytes:
    """Encode a test image into PNG bytes."""
    buffer = BytesIO()
    _image().save(buffer, format="PNG")
    return buffer.getvalue()


def test_llm_pipeline_runs_classification_and_extraction() -> None:
    client = _FakeLLMClient(
        responses=[
            {"document_type": "receipt"},
            {
                "claimant_name": "JOHN DOE",
                "claimant_address": "123 SAMPLE ST",
                "claimant_date_of_birth": "01/01/1990",
                "provider_name": "Sample Clinic",
                "tax_amount": "3.65",
                "total_amount": "49.28",
            },
        ]
    )
    pipeline = LLMPipeline(
        llm_config={"enabled": True, "max_pages": 2},
        llm_client=client,
    )

    doc_type, final_json, elapsed, stage_timings = pipeline.run([_image()])

    assert doc_type == "receipt"
    assert final_json["claimant_name"] == "JOHN DOE"
    assert final_json["provider_name"] == "Sample Clinic"
    assert final_json["tax_amount"] == 365
    assert final_json["total_amount"] == 4928
    assert elapsed >= 0.0
    assert stage_timings["classification"] >= 0.0
    assert stage_timings["extraction"] >= 0.0
    assert stage_timings["normalization"] >= 0.0
    assert client.calls == 2


def test_llm_pipeline_returns_unsupported_without_extraction_call() -> None:
    client = _FakeLLMClient(responses=[{"document_type": "unsupported"}])
    pipeline = LLMPipeline(
        llm_config={"enabled": True},
        llm_client=client,
    )

    doc_type, final_json, elapsed, stage_timings = pipeline.run([_image()])

    assert doc_type == "unsupported"
    assert final_json == {}
    assert elapsed >= 0.0
    assert stage_timings["classification"] >= 0.0
    assert client.calls == 1


def test_llm_pipeline_can_load_uploaded_image_document() -> None:
    client = _FakeLLMClient(
        responses=[
            {"document_type": "referral_letter"},
            {
                "claimant_name": "JOHN DOE",
                "provider_name": "Healthway Screening @ Centrepoint",
                "signature_presence": False,
                "total_amount_paid": None,
                "total_approved_amount": None,
                "total_requested_amount": None,
            },
        ]
    )
    pipeline = LLMPipeline(
        llm_config={"enabled": True},
        llm_client=client,
    )

    doc_type, final_json, _, stage_timings = pipeline.run_uploaded_document(
        file_bytes=_png_bytes(),
        filename="sample.png",
        content_type="image/png",
    )

    assert doc_type == "referral_letter"
    assert final_json["claimant_name"] == "JOHN DOE"
    assert final_json["signature_presence"] is False
    assert stage_timings["document_loading"] >= 0.0
    assert stage_timings["classification"] >= 0.0
