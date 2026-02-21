"""Utility to generate synthetic historical data for quick local testing."""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import pandas as pd

campaigns = [
    "Mum_Ser_Implant_LeadForm_IVF_Exact",
    "Delhi_GD_Search_Lead",
    "BLR_Ortho_Meta_LeadForm_Broad",
    "Hyd_IVF_Search_Exact",
    "Mum_Cosmetic_Meta_LeadForm",
]
sources = ["Meta", "GoogleSearch"]
cities = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad"]
products = ["IVF", "Implant", "General Dentistry", "Orthodontics", "Cosmetic Dentistry"]

rows = []
base = datetime(2024, 1, 1, 9, 0, 0)
for i in range(1000):
    campaign = random.choice(campaigns)
    source = random.choice(sources)
    product = random.choice(products)
    city = random.choice(cities)
    ts = base + timedelta(minutes=15 * i)
    score = 0.35
    if "Exact" in campaign or "Search" in campaign:
        score += 0.2
    if source == "GoogleSearch":
        score += 0.03
    if city in {"Mumbai", "Delhi"}:
        score += 0.05
    show_status = 1 if random.random() < min(score, 0.92) else 0
    rows.append(
        {
            "lead_id": i + 1,
            "campaign_name": campaign,
            "city": city,
            "timestamp": ts.isoformat(),
            "source": source,
            "product": product,
            "show_status": show_status,
        }
    )

pd.DataFrame(rows).to_csv("historical_leads.csv", index=False)
print("historical_leads.csv generated")
