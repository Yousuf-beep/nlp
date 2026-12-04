"""Curanote REST API (FastAPI). Vercel serverless entry point; also runs locally with uvicorn.

Local:   uvicorn api.index:app --reload     ->  http://localhost:8000  (UI)  /docs (OpenAPI)
Vercel:  vercel.json routes /api/* here and serves the UI from /public.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import Depends, FastAPI, Header, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from curanote import db  # noqa: E402
from curanote.engine import VERSION, get_engine, to_fhir  # noqa: E402
from curanote.samples import SAMPLES  # noqa: E402

API_KEY = os.environ.get("CURANOTE_API_KEY")

app = FastAPI(
    title="Curanote Clinical NLP API",
    version=VERSION,
    description="Extracts diseases, symptoms, medications, allergies and treatment recommendations from "
                "unstructured clinical notes, with assertion status, relations and ICD-10-CM / SNOMED CT / "
                "RxNorm / LOINC coding. Exports FHIR R4.",
    docs_url="/api/docs", openapi_url="/api/openapi.json",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_db_ready = False


def database():
    global _db_ready
    if not _db_ready:
        db.init_db()
        _db_ready = True


def require_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=50_000, description="Unstructured clinical note")
    title: str | None = Field(None, max_length=200)
    save: bool = Field(True, description="Persist the (de-identified) analysis to the database")
    deidentify: bool = Field(True, description="Mask PHI (names, dates, phone numbers, MRN, emails) before processing")


@app.get("/api/health")
def health():
    return {"status": "ok", "engine_version": VERSION, "database": db.BACKEND,
            "concepts": len(get_engine().concepts)}


@app.post("/api/analyze", dependencies=[Depends(require_key)])
def analyze(req: AnalyzeRequest):
    result = get_engine().analyze(req.text, deidentify_phi=req.deidentify)
    if req.save:
        database()
        title = req.title or (result["summary"]["problems"][0]["name"] if result["summary"]["problems"] else "Clinical note")
        result["id"] = db.save_analysis(title, result)
        result["title"] = title
    return result


@app.post("/api/fhir", dependencies=[Depends(require_key)])
def fhir_from_text(req: AnalyzeRequest):
    return to_fhir(get_engine().analyze(req.text, deidentify_phi=req.deidentify))


@app.get("/api/analyses", dependencies=[Depends(require_key)])
def list_analyses(limit: int = Query(50, ge=1, le=500)):
    database()
    return db.list_analyses(limit)


@app.get("/api/analyses/{analysis_id}", dependencies=[Depends(require_key)])
def get_analysis(analysis_id: int):
    database()
    r = db.get_analysis(analysis_id)
    if not r:
        raise HTTPException(404, "Analysis not found")
    return r


@app.get("/api/analyses/{analysis_id}/fhir", dependencies=[Depends(require_key)])
def get_analysis_fhir(analysis_id: int):
    return to_fhir(get_analysis(analysis_id))


@app.delete("/api/analyses/{analysis_id}", dependencies=[Depends(require_key)])
def delete_analysis(analysis_id: int):
    database()
    if not db.delete_analysis(analysis_id):
        raise HTTPException(404, "Analysis not found")
    return {"deleted": analysis_id}


@app.get("/api/stats", dependencies=[Depends(require_key)])
def stats():
    database()
    return db.stats()


@app.get("/api/samples")
def samples():
    return SAMPLES


@app.get("/api/terminology")
def terminology(q: str = Query(..., min_length=2), type: str | None = None, limit: int = Query(20, le=100)):
    """Terminology browser: search concepts by name, synonym, abbreviation or code."""
    ql = q.lower()
    out = []
    for c in get_engine().concepts:
        if type and c["type"] != type.upper():
            continue
        hay = [c["name"].lower(), *c["syn"], *(a.lower() for a in c["abbr"]), *(v.lower() for v in c["codes"].values())]
        if any(ql in h for h in hay):
            out.append({"key": c["key"], "type": c["type"], "name": c["name"], "codes": c["codes"],
                        "synonyms": c["syn"][:6], "abbreviations": c["abbr"]})
        if len(out) >= limit:
            break
    return out


# Local development: serve the static frontend (on Vercel /public is served by the CDN).
PUBLIC = ROOT / "public"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(PUBLIC / "index.html")
