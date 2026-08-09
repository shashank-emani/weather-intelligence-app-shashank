import hashlib
import logging
from datetime import datetime, timezone

import requests

BASE = "https://api.weather.gov"
USER_AGENT = "databricks-weather-intelligence-assignment"

COORDS = {
    "Chicago, IL": (41.8781, -87.6298),
    "Austin, TX": (30.2672, -97.7431),
    "New York, NY": (40.7128, -74.0060),
    "Los Angeles, CA": (34.0522, -118.2437),
    "Seattle, WA": (47.6062, -122.3321),
    "Miami, FL": (25.7617, -80.1918),
    "Denver, CO": (39.7392, -104.9903),
    "Atlanta, GA": (33.7490, -84.3880),
    "Boston, MA": (42.3601, -71.0589),
    "Dallas, TX": (32.7767, -96.7970),
}

log = logging.getLogger("weather-client")


def dt(value):
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    ) if value else None


def fid(location, period):
    raw = (
        f"{location}|{period.get('number')}|"
        f"{period.get('startTime')}|{period.get('endTime')}"
    )
    return "forecast_" + hashlib.sha256(raw.encode()).hexdigest()


class WeatherClient:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "application/geo+json",
            }
        )

    def get(self, path, params=None):
        url = path if path.startswith("http") else BASE + path
        response = self.s.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()

    def grid(self, lat, lon):
        return self.get(
            f"/points/{lat:.4f},{lon:.4f}"
        )["properties"]["forecast"]

    def alerts(self, lat, lon, location):
        data = self.get(
            "/alerts/active",
            params={"point": f"{lat:.4f},{lon:.4f}"},
        )

        out = []

        for feature in data.get("features", []):
            properties = feature.get("properties") or {}

            description = (
                properties.get("description") or ""
            ).strip()

            instruction = (
                properties.get("instruction") or ""
            ).strip()

            text = "\n\n".join(
                x
                for x in (
                    description,
                    "Instructions: " + instruction
                    if instruction else "",
                )
                if x
            ).strip()

            if not text:
                continue

            alert_id = feature.get("id") or properties.get("id")

            if alert_id:
                document_id = "alert_" + str(alert_id)
            else:
                raw = (
                    f"{location}|{properties.get('event')}|"
                    f"{properties.get('sent')}|"
                    f"{properties.get('expires')}"
                )
                document_id = (
                    "alert_"
                    + hashlib.sha256(raw.encode()).hexdigest()
                )

            out.append(
                {
                    "id": document_id,
                    "location": location,
                    "source_type": "alert",
                    "headline": (
                        properties.get("headline")
                        or properties.get("event")
                    ),
                    "narrative_text": text,
                    "issued_at": dt(properties.get("sent")),
                    "effective_at": dt(
                        properties.get("effective")
                        or properties.get("onset")
                    ),
                    "payload": feature,
                    "synced_at": datetime.now(timezone.utc),
                }
            )

        return out

    def forecast(self, url, location):
        data = self.get(url)
        out = []

        for period in data.get("properties", {}).get(
            "periods", []
        ):
            text = (
                period.get("detailedForecast") or ""
            ).strip()

            if not text:
                continue

            out.append(
                {
                    "id": fid(location, period),
                    "location": location,
                    "source_type": "forecast",
                    "headline": period.get("name"),
                    "narrative_text": text,
                    "issued_at": None,
                    "effective_at": dt(
                        period.get("startTime")
                    ),
                    "payload": period,
                    "synced_at": datetime.now(timezone.utc),
                }
            )

        return out

    def fetch_documents(self, locations, limit=50):
        out = []

        for location in locations:
            if location not in COORDS:
                raise ValueError(
                    f"Unsupported location: {location}. "
                    "Add coordinates in weather_client.py."
                )

            lat, lon = COORDS[location]

            log.info("Fetching %s", location)

            forecast_url = self.grid(lat, lon)

            try:
                out.extend(
                    self.alerts(lat, lon, location)
                )
            except requests.RequestException:
                log.exception(
                    "Alert fetch failed for %s",
                    location,
                )

            out.extend(
                self.forecast(
                    forecast_url,
                    location,
                )
            )

            if len(out) >= limit:
                break

        return out[:limit]
