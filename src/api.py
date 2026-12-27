from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.agent import AuditResponse, audit_receipt

app = FastAPI(
    title="Receipt Policy Agent",
    description="Vision-LLM receipt extraction with deterministic corporate spend guardrails.",
    version="0.1.0",
)

ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}


@app.get("/")
def root():
    return {
        "name": "Receipt Policy Agent",
        "health": "/health",
        "docs": "/docs",
        "audit": "POST /audit",
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/audit", response_model=AuditResponse)
async def audit_receipt_endpoint(
    file: UploadFile = File(...),
    provider: str = Query(default="openai", description="Model provider: 'openai' or 'gemini'"),
    model: Optional[str] = Query(default=None, description="Optional model override"),
):
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Use PNG, JPEG, or WebP.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return audit_receipt(
            image_bytes=image_bytes,
            mime_type=file.content_type,
            provider=provider,
            model=model,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audit pipeline failed: {e}")
