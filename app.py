"""FastAPI app for real-time lead scoring and persistence."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import TIMESTAMP, Column, Float, Integer, MetaData, String, Table, create_engine

from routing import route_lead
from scoring import LeadScorer

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/lead_scoring")

metadata = MetaData()
scored_leads = Table(
    "scored_leads",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("campaign_name", String(255), nullable=False),
    Column("city", String(100), nullable=True),
    Column("timestamp", TIMESTAMP, nullable=False),
    Column("score", Integer, nullable=False),
    Column("probability", Float, nullable=False),
    Column("priority", String(20), nullable=False),
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
app = FastAPI(title="Lead Scoring AI", version="1.0.0")


class ScoreLeadRequest(BaseModel):
    campaign_name: str = Field(..., examples=["Mum_Ser_Implant_LeadForm_IVF_Exact"])
    timestamp: datetime
    city: Optional[str] = None


class ScoreLeadResponse(BaseModel):
    score: int
    probability: float
    priority: str


@app.on_event("startup")
def startup_event() -> None:
    metadata.create_all(engine)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/score-lead", response_model=ScoreLeadResponse)
def score_lead(payload: ScoreLeadRequest) -> ScoreLeadResponse:
    try:
        scorer = LeadScorer()
        result = scorer.score(
            campaign_name=payload.campaign_name,
            timestamp=payload.timestamp.isoformat(),
            city=payload.city,
        )
        routing = route_lead(result["score"])

        with engine.begin() as conn:
            conn.execute(
                scored_leads.insert().values(
                    campaign_name=payload.campaign_name,
                    city=payload.city,
                    timestamp=payload.timestamp,
                    score=result["score"],
                    probability=result["probability"],
                    priority=routing["priority"],
                )
            )

        return ScoreLeadResponse(
            score=result["score"],
            probability=result["probability"],
            priority=routing["priority"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}") from exc
