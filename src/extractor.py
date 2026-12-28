import base64
import os
import time
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

from src.schemas import ReceiptExtraction

load_dotenv()

EXTRACTION_PROMPT = (
    "Extract all fields from this receipt image accurately. "
    "Return line items with exact prices, subtotal, tax, and total. "
    "If a field is unreadable or missing, return null. "
    "Set confidence between 0.0 and 1.0 based on image legibility."
)


class ExtractionResult(BaseModel):
    receipt: ReceiptExtraction
    provider: str
    model: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


def _extract_with_openai(image_bytes: bytes, mime_type: str, model: str) -> ExtractionResult:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in your .env file.")

    client = OpenAI(api_key=api_key)
    b64_img = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64_img}"

    start = time.perf_counter()
    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": EXTRACTION_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        response_format=ReceiptExtraction,
        temperature=0.0,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    message = response.choices[0].message
    if message.parsed is None:
        raise RuntimeError(f"OpenAI refused or failed to parse receipt: {message.refusal}")

    usage = response.usage
    return ExtractionResult(
        receipt=message.parsed,
        provider="openai",
        model=model,
        latency_ms=round(latency_ms, 1),
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
    )


def _extract_with_gemini(image_bytes: bytes, mime_type: str, model: str) -> ExtractionResult:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in your .env file.")

    client = genai.Client(api_key=api_key)

    start = time.perf_counter()
    response = client.models.generate_content(
        model=model,
        contents=[
            EXTRACTION_PROMPT,
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ReceiptExtraction,
            temperature=0.0,
        ),
    )
    latency_ms = (time.perf_counter() - start) * 1000

    parsed = ReceiptExtraction.model_validate_json(response.text)
    usage = response.usage_metadata
    return ExtractionResult(
        receipt=parsed,
        provider="gemini",
        model=model,
        latency_ms=round(latency_ms, 1),
        input_tokens=usage.prompt_token_count if usage else 0,
        output_tokens=usage.candidates_token_count if usage else 0,
    )


def extract_receipt(
    image_bytes: bytes,
    mime_type: str = "image/png",
    provider: str = "openai",
    model: Optional[str] = None,
) -> ExtractionResult:
    provider = provider.lower()
    if provider == "openai":
        return _extract_with_openai(image_bytes, mime_type, model or "gpt-4o-mini")
    if provider == "gemini":
        return _extract_with_gemini(image_bytes, mime_type, model or "gemini-3.5-flash-lite")
    raise ValueError(f"Unsupported provider: {provider}. Use 'openai' or 'gemini'.")
