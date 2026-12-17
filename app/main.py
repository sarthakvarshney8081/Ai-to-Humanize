"""FastAPI server for HumanizeFlow self-hosted article humanizer."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.humanizer import humanize_docx, humanize_text

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Ai-to-Humanize API",
    description="Self-hosted deterministic article and document humanizer.",
    version="1.0.0",
)


class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=250_000)
    register: Literal["academic", "editorial", "business", "casual"] = "academic"
    intensity: int = Field(85, ge=0, le=100)
    strip_watermarks: bool = True
    replace_cliches: bool = True
    vary_rhythm: bool = True
    word_count_parity: bool = False
    synonym_swapping: bool = True
    phrase_rewriting: bool = True
    determiner_swapping: bool = True
    voice_transformations: bool = True
    sentence_fusion: bool = True
    transition_injection: bool = True
    clause_reorder: bool = True
    appositive_insertion: bool = True
    discourse_rotation: bool = True
    contractions_swapping: bool = True
    ngram_breaking: bool = True
    randomize_alignment: bool = False
    protected_terms: Optional[List[str]] = None
    use_gemini: bool = False
    gemini_api_key: Optional[str] = None


@app.get("/api/health")
def health_check() -> dict:
    """Health probe for Docker and load balancers."""
    return {"status": "ok", "engine": "HumanizeFlow Core 1.0"}


@app.post("/api/humanize")
def api_humanize(req: HumanizeRequest) -> dict:
    """Humanize plain text or article content."""
    try:
        result = humanize_text(
            text=req.text,
            register=req.register,
            intensity=req.intensity,
            strip_watermarks=req.strip_watermarks,
            replace_cliches=req.replace_cliches,
            vary_rhythm=req.vary_rhythm,
            word_count_parity=req.word_count_parity,
            synonym_swapping=req.synonym_swapping,
            phrase_rewriting=req.phrase_rewriting,
            determiner_swapping=req.determiner_swapping,
            voice_transformations=req.voice_transformations,
            sentence_fusion=req.sentence_fusion,
            transition_injection=req.transition_injection,
            clause_reorder=req.clause_reorder,
            appositive_insertion=req.appositive_insertion,
            discourse_rotation=req.discourse_rotation,
            contractions_swapping=req.contractions_swapping,
            ngram_breaking=req.ngram_breaking,
            randomize_alignment=req.randomize_alignment,
            protected_terms=req.protected_terms,
            use_gemini=req.use_gemini,
            gemini_api_key=req.gemini_api_key,
        )
        return asdict(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/humanize/file")
async def api_humanize_file(
    file: UploadFile = File(...),
    register: str = Form("academic"),
    intensity: int = Form(75),
    strip_watermarks: bool = Form(True),
    replace_cliches: bool = Form(True),
    vary_rhythm: bool = Form(True),
    word_count_parity: bool = Form(False),
    download: bool = Form(False),
):
    """Humanize an uploaded .txt, .md, .tex, or .docx document."""
    filename = file.filename or "document.txt"
    ext = os.path.splitext(filename)[1].lower()
    raw = await file.read()

    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if ext == ".docx":
        out_bytes, summary = humanize_docx(
            raw,
            register=register,
            intensity=intensity,
            strip_watermarks=strip_watermarks,
            replace_cliches=replace_cliches,
            vary_rhythm=vary_rhythm,
            word_count_parity=word_count_parity,
        )
        if download:
            stem = os.path.splitext(filename)[0]
            return Response(
                content=out_bytes,
                media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                headers={"Content-Disposition": f'attachment; filename="{stem}_humanized.docx"'},
            )
        return JSONResponse(asdict(summary))

    if ext in {".txt", ".md", ".tex", ".csv", ""}:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        result = humanize_text(
            text=text,
            register=register,
            intensity=intensity,
            strip_watermarks=strip_watermarks,
            replace_cliches=replace_cliches,
            vary_rhythm=vary_rhythm,
            word_count_parity=word_count_parity,
        )
        if download:
            stem = os.path.splitext(filename)[0]
            return Response(
                content=result.text.encode("utf-8"),
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{stem}_humanized{ext or ".txt"}"'},
            )
        return JSONResponse(asdict(result))

    raise HTTPException(
        status_code=415,
        detail=f"Unsupported file format '{ext}'. Supported: .txt, .md, .tex, .docx",
    )


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
