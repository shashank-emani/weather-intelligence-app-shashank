import hashlib, logging
from datetime import datetime, timezone
import requests

BASE = "https://api.weather.gov"
USER_AGENT = "databricks-weather-intelligence-assignment"
COORDS = {
    "Chicago, IL": (41.8781,-87.6298), "Austin, TX": (30.2672,-97.7431),
    "New York, NY": (40.7128,-74.0060), "Los Angeles, CA": (34.0522,-118.2437),
    "Seattle, WA": (47.6062,-122.3321), "Miami, FL": (25.7617,-80.1918),
    "Denver, CO": (39.7392,-104.9903), "Atlanta, GA": (33.7490,-84.3880),
    "Boston, MA": (42.3601,-71.0589), "Dallas, TX": (32.7767,-96.7970)
}
log = logging.getLogger("weather-client")

def dt(v):
    return datetime.fromisoformat(v.replace("Z","+00:00")) if v else None

def fid(location, period):
    raw=f"{location}|{period.get('number')}|{period.get('startTime')}|{period.get('endTime')}"
    return "forecast_" + hashlib.sha256(raw.encode()).hexdigest()

class WeatherClient:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent":USER_AGENT,"Accept":"application/geo+json"})

    def get(self, path, params=None):
        url = path if path.startswith("http") else BASE + path
        r=self.s.get(url,params=params,timeout=30)
        r.raise_for_status()
        return r.json()

    def grid(self, lat, lon):
        p=self.get(f"/points/{lat:.4f},{lon:.4f}")["properties"]
        return p["forecast"]

    def alerts(self, lat, lon, location):
        data=self.get("/alerts/active",params={"point":f"{lat:.4f},{lon:.4f}"})
        out=[]
        for f in data.get("features",[]):
            p=f.get("properties") or {}
            desc=(p.get("description") or "").strip()
            ins=(p.get("instruction") or "").strip()
            text="\n\n".join(x for x in (desc, "Instructions: "+ins if ins else "") if x).strip()
            if not text: continue
            aid=f.get("id") or p.get("id")
            if aid:
                did="alert_"+str(aid)
            else:
                raw=f"{location}|{p.get('event')}|{p.get('sent')}|{p.get('expires')}"
                did="alert_"+hashlib.sha256(raw.encode()).hexdigest()
            out.append({"id":did,"location":location,"source_type":"alert",
                        "headline":p.get("headline") or p.get("event"),
                        "narrative_text":text,"issued_at":dt(p.get("sent")),
                        "effective_at":dt(p.get("effective") or p.get("onset")),
                        "payload":f,"synced_at":datetime.now(timezone.utc)})
        return out

    def forecast(self, url, location):
        data=self.get(url)
        out=[]
        for p in data.get("properties",{}).get("periods",[]):
            text=(p.get("detailedForecast") or "").strip()
            if not text: continue
            out.append({"id":fid(location,p),"location":location,"source_type":"forecast",
                        "headline":p.get("name"),"narrative_text":text,"issued_at":None,
                        "effective_at":dt(p.get("startTime")),"payload":p,
                        "synced_at":datetime.now(timezone.utc)})
        return out

    def fetch_documents(self, locations, limit=50):
        out=[]
        for location in locations:
            if location not in COORDS:
                raise ValueError(f"Unsupported location: {location}. Add coordinates in weather_client.py.")
            lat,lon=COORDS[location]
            log.info("Fetching %s",location)
            forecast_url=self.grid(lat,lon)
            try: out.extend(self.alerts(lat,lon,location))
            except requests.RequestException:
                log.exception("Alert fetch failed for %s",location)
            out.extend(self.forecast(forecast_url,location))
            if len(out)>=limit: break
        return out[:limit]
