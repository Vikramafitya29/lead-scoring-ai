"""Lead routing rules based on score."""

from __future__ import annotations

from typing import Dict


def route_lead(score: int) -> Dict[str, str | int]:
    if score > 80:
        return {"priority": "HIGH", "sla_minutes": 2, "queue": "immediate_call"}
    if 50 <= score <= 80:
        return {"priority": "MEDIUM", "sla_minutes": 15, "queue": "standard_call"}
    return {"priority": "LOW", "sla_minutes": 0, "queue": "nurture_queue"}
