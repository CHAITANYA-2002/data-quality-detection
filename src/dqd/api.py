"""FastAPI scoring service.

One design note worth stating: the request model deliberately does **not** type
its fields strictly. A validator that rejects ``"price": "unknown"`` at the API
boundary would reject exactly the records this service exists to detect. Missing
*keys* are a malformed request (HTTP 422); wrong *values* are data (HTTP 200 with
a defect verdict).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from dqd import __version__
from dqd.config import load_settings
from dqd.model import DetectionModel
from dqd.rules import RuleEngine
from dqd.schema import HOUSING_SCHEMA

__all__ = ["app", "HousingRecord", "DetectRequest", "get_model"]

MAX_RECORDS = 10_000

CellValue = float | int | str | bool | None


class HousingRecord(BaseModel):
    """One record as it arrives - values are untrusted by design."""

    model_config = ConfigDict(extra="forbid")

    price: CellValue = Field(..., description="Listing price. May be junk; that is the point.")
    area: CellValue
    bedrooms: CellValue
    bathrooms: CellValue
    stories: CellValue
    mainroad: CellValue
    guestroom: CellValue
    basement: CellValue
    hotwaterheating: CellValue
    airconditioning: CellValue
    parking: CellValue
    prefarea: CellValue
    furnishingstatus: CellValue


class DetectRequest(BaseModel):
    """A batch to score. Duplicate detection is scoped to this batch."""

    model_config = ConfigDict(extra="forbid")

    records: list[HousingRecord] = Field(..., min_length=1, max_length=MAX_RECORDS)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    check_duplicates: bool = True


class RecordVerdict(BaseModel):
    """Per-record answer, including why."""

    index: int
    verdict: str
    is_defective: bool
    rule_violation: bool
    rules_fired: list[str]
    model_violation: bool
    defect_probability: float


class DetectResponse(BaseModel):
    threshold: float
    n_records: int
    n_defective: int
    results: list[RecordVerdict]


class ValidateResponse(BaseModel):
    n_records: int
    n_violations: int
    by_rule: dict[str, int]
    violations: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool


app = FastAPI(
    title="Data Quality Detection",
    version=__version__,
    summary="Schema rules plus a learned residual detector for tabular records.",
)


@lru_cache(maxsize=1)
def _load_model() -> DetectionModel:
    directory = os.getenv("DQD_ARTIFACTS") or str(load_settings().paths.artifacts)
    return DetectionModel.load(Path(directory))


def get_model() -> DetectionModel:
    """FastAPI dependency: the trained detector, loaded once per process.

    Raises:
        HTTPException: 503 when no trained model is available yet.
    """
    try:
        return _load_model()
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error


def _to_frame(records: list[HousingRecord]) -> pd.DataFrame:
    frame = pd.DataFrame([record.model_dump() for record in records])
    return frame.loc[:, list(HOUSING_SCHEMA.columns)]


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness plus whether a trained model is loadable."""
    try:
        _load_model()
        loaded = True
    except FileNotFoundError:
        loaded = False
    return HealthResponse(status="ok", version=__version__, model_loaded=loaded)


@app.get("/model", tags=["ops"])
def model_info(model: DetectionModel = Depends(get_model)) -> dict[str, Any]:
    """Metadata for the currently served model."""
    metadata = model.metadata
    return {
        "model_name": metadata.model_name,
        "dqd_version": metadata.dqd_version,
        "trained_at": metadata.trained_at,
        "n_train_rows": metadata.n_train_rows,
        "positive_rate": metadata.positive_rate,
        "n_features": len(metadata.feature_names),
        "threshold": metadata.threshold,
    }


@app.post("/validate", response_model=ValidateResponse, tags=["detection"])
def validate(request: DetectRequest) -> ValidateResponse:
    """Tier 1 only: deterministic contract checks, no model required."""
    frame = _to_frame(request.records)
    report = RuleEngine(check_duplicates=request.check_duplicates).evaluate(frame)
    violations = report.violations()
    return ValidateResponse(
        n_records=len(frame),
        n_violations=int(report.predictions.sum()),
        by_rule=report.rule_flags.sum().astype(int).to_dict(),
        violations=violations.to_dict(orient="records"),
    )


@app.post("/detect", response_model=DetectResponse, tags=["detection"])
def detect(
    request: DetectRequest, model: DetectionModel = Depends(get_model)
) -> DetectResponse:
    """Full two-tier detection with a per-record explanation."""
    frame = _to_frame(request.records)
    verdicts = model.detect(
        frame, threshold=request.threshold, check_duplicates=request.check_duplicates
    )
    results = [
        RecordVerdict(
            index=int(index),
            verdict=str(row["verdict"]),
            is_defective=bool(row["is_defective"]),
            rule_violation=bool(row["rule_violation"]),
            rules_fired=[part for part in str(row["rules_fired"]).split(", ") if part],
            model_violation=bool(row["model_violation"]),
            defect_probability=float(row["defect_probability"]),
        )
        for index, row in verdicts.iterrows()
    ]
    return DetectResponse(
        threshold=request.threshold if request.threshold is not None else model.threshold,
        n_records=len(results),
        n_defective=sum(result.is_defective for result in results),
        results=results,
    )
