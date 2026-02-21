"""Campaign name parser for healthcare inbound leads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

INTENT_HINTS = {
    "exact": "HIGH",
    "impl": "HIGH",
    "ivf": "HIGH",
    "search": "HIGH",
    "leadform": "MEDIUM",
    "broad": "LOW",
    "display": "LOW",
    "awareness": "LOW",
}

INTENT_PRIORITY = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}

CAMPAIGN_HINTS = {
    "search": "SEARCH",
    "leadform": "LEAD_FORM",
    "remarketing": "REMARKETING",
    "retargeting": "REMARKETING",
    "meta": "SOCIAL",
    "fb": "SOCIAL",
}

CITY_HINTS = {
    "mum": "Mumbai",
    "mumbai": "Mumbai",
    "del": "Delhi",
    "delhi": "Delhi",
    "blr": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyd": "Hyderabad",
    "kol": "Kolkata",
    "che": "Chennai",
}

PRODUCT_HINTS = {
    "ivf": "IVF",
    "implant": "Implant",
    "gd": "General Dentistry",
    "ortho": "Orthodontics",
    "cosmetic": "Cosmetic Dentistry",
}


@dataclass
class CampaignAttributes:
    city: str
    product: str
    campaign_type: str
    intent_level: str

    def as_dict(self) -> Dict[str, str]:
        return {
            "city": self.city,
            "product": self.product,
            "campaign_type": self.campaign_type,
            "intent_level": self.intent_level,
        }


def _tokenize(campaign_name: str) -> List[str]:
    tokens = campaign_name.replace("-", "_").split("_")
    return [t.strip().lower() for t in tokens if t.strip()]


def _first_match(tokens: List[str], mapping: Dict[str, str], default: str) -> str:
    for token in tokens:
        if token in mapping:
            return mapping[token]
    return default


def _resolve_intent(tokens: List[str]) -> str:
    detected = [INTENT_HINTS[t] for t in tokens if t in INTENT_HINTS]
    if not detected:
        return "MEDIUM"
    return max(detected, key=lambda level: INTENT_PRIORITY[level])


def parse_campaign(campaign_name: str) -> Dict[str, str]:
    """Extract structured fields from campaign names like:
    - Mum_Ser_Implant_LeadForm_IVF_Exact
    - Delhi_GD_Search_Lead
    """
    tokens = _tokenize(campaign_name)

    city = _first_match(tokens, CITY_HINTS, default="Unknown")
    product = _first_match(tokens, PRODUCT_HINTS, default="Unknown")
    campaign_type = _first_match(tokens, CAMPAIGN_HINTS, default="GENERIC")
    intent_level = _resolve_intent(tokens)

    attrs = CampaignAttributes(
        city=city,
        product=product,
        campaign_type=campaign_type,
        intent_level=intent_level,
    )
    return attrs.as_dict()
