"""
NASA natural-event image dataset builder
========================================

Builds a labelled satellite-image dataset with four classes:
    storm      - tropical cyclones (IBTrACS, hurricane strength)
    volcano    - volcanic eruptions (Smithsonian GVP spreadsheet, or EONET as fallback)
    wildfire   - wildfires (NASA EONET)
    background - random places/dates far from any labelled event

Images come from NASA GIBS (WMS), one image per (event, date, layer).

Usage (run in a terminal, from the folder that holds this file)
-----
    pip install -r requirements.txt
    python pattern_recognition.py --gvp GVP_Eruption_List.xlsx --gvp-volcanoes GVP_Volcano_List.xls
    python pattern_recognition.py --per-class 50           # small quick test run
    python pattern_recognition.py --stage labels           # only build labels.csv
    python pattern_recognition.py --stage images           # only download images
    python pattern_recognition.py --layers true,721,so2    # add SO2 layer

--gvp-volcanoes is only needed when the eruption spreadsheet has no
Latitude/Longitude columns: coordinates are then looked up by Volcano Number.

Output (in --out, default ./data)
------
    raw/                       downloaded IBTrACS / EONET files
    labels.csv                 one row per image to fetch (class, event_id, date, lat, lon, split)
    images/<layer>/<split>/<class>/<event_id>_<date>.jpg
    manifest.csv               download + quality-filter status per image

Splits are assigned per EVENT (not per image) so the same storm/eruption
never appears in both train and test.
"""

import argparse
import hashlib
import io
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

# ----------------------------------------------------------------------------- config

IBTRACS_URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-"
               "climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.since1980.list.v04r01.csv")
EONET_URL = "https://eonet.gsfc.nasa.gov/api/v3/events"
GIBS_WMS = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"

LAYERS = {
    "true": "MODIS_Terra_CorrectedReflectance_TrueColor",
    "721":  "MODIS_Terra_CorrectedReflectance_Bands721",
    "367":  "MODIS_Terra_CorrectedReflectance_Bands367",
    "so2":  "OMI_SO2_Middle_Troposphere",   # available from late 2004; check GIBS if renamed
}

# Half-width of the image box in degrees, per class (storms are big, fires are small)
BOX_HALF = {"storm": 3.0, "volcano": 0.75, "wildfire": 0.75, "background": 1.5}

SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / val / test, by event
HEADERS = {"User-Agent": "student-pattern-recognition-project/1.0"}


# ----------------------------------------------------------------------------- helpers

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def download(url, dest: Path, params=None, force=False):
    if dest.exists() and not force:
        log(f"  already have {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"  downloading {url}")
    with requests.get(url, params=params, headers=HEADERS, stream=True, timeout=300) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    return dest


def split_for(event_id: str, seed: int) -> str:
    h = int(hashlib.md5(f"{seed}:{event_id}".encode()).hexdigest(), 16) / 16**32
    a, b, _ = SPLIT_FRACTIONS
    return "train" if h < a else ("val" if h < a + b else "test")


def cap_per_event(df, max_per_event, seed):
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled[shuffled.groupby("event_id").cumcount() < max_per_event]


def sample_class(df, n, seed):
    return df.sample(min(len(df), n), random_state=seed) if len(df) > n else df


def polygon_centroid(coords):
    ring = np.array(coords[0], dtype=float)
    return float(ring[:, 1].mean()), float(ring[:, 0].mean())  # lat, lon


# ----------------------------------------------------------------------------- labels: storms

def storm_labels(raw: Path, start_year: int, min_wind: float) -> pd.DataFrame:
    log("Storms (IBTrACS)")
    path = download(IBTRACS_URL, raw / "ibtracs.since1980.csv")
    cols = ["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON", "USA_WIND", "WMO_WIND"]
    # Row 2 of the file holds units, so skip it
    df = pd.read_csv(path, usecols=cols, skiprows=[1], low_memory=False,
                     na_values=[" ", ""], keep_default_na=True)
    for c in ["SEASON", "LAT", "LON", "USA_WIND", "WMO_WIND"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["wind"] = df["USA_WIND"].fillna(df["WMO_WIND"])
    df["time"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    df = df[(df["SEASON"] >= start_year) & (df["wind"] >= min_wind)].dropna(subset=["time", "LAT", "LON"])
    df["date"] = df["time"].dt.strftime("%Y-%m-%d")
    # one point per storm per day: the one closest to 12:00 UTC (MODIS Terra overpass ~10:30 local)
    df["dist_noon"] = (df["time"].dt.hour - 12).abs()
    df = df.sort_values("dist_noon").drop_duplicates(["SID", "date"])
    out = pd.DataFrame({
        "class": "storm", "event_id": "storm_" + df["SID"].astype(str),
        "event_name": df["NAME"].astype(str), "date": df["date"],
        "lat": df["LAT"], "lon": df["LON"], "source": "IBTrACS",
    })
    log(f"  {out['event_id'].nunique()} storms, {len(out)} storm-days")
    return out


# ----------------------------------------------------------------------------- labels: volcanoes

def _read_spreadsheetml(path: Path) -> pd.DataFrame:
    """Excel 2003 'XML Spreadsheet' (what the GVP website exports as .xls)."""
    import re
    import xml.etree.ElementTree as ET
    ns = "{urn:schemas-microsoft-com:office:spreadsheet}"
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:          # accented names saved as Windows-1252
        text = data.decode("cp1252", errors="replace")
    # GVP exports aren't always valid XML, so tidy up before parsing:
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text.lstrip("﻿"))           # drop encoding claim
    text = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", "&amp;", text)  # bare &
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)                  # control characters
    text = re.sub(r"<(?![A-Za-z/!?])", "&lt;", text)                          # bare < in text
    table = ET.fromstring(text).find(f".//{ns}Worksheet/{ns}Table")
    rows = []
    for row in table.iter(f"{ns}Row"):
        vals, col = [], 0
        for cell in row.iter(f"{ns}Cell"):
            idx = cell.get(f"{ns}Index")
            if idx:                                  # skipped (empty) cells
                vals += [None] * (int(idx) - 1 - col)
                col = int(idx) - 1
            data = cell.find(f"{ns}Data")
            vals.append(data.text if data is not None else None)
            col += 1
        rows.append(vals)
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [None] * (width - len(r)) for r in rows])


def _read_html_table(path: Path) -> pd.DataFrame:
    """A web-page table saved with an .xls name (no extra libraries needed)."""
    from html.parser import HTMLParser
    class P(HTMLParser):
        def __init__(self):
            super().__init__(); self.rows, self.row, self.cell = [], None, None
        def handle_starttag(self, tag, attrs):
            if tag == "tr": self.row = []
            elif tag in ("td", "th") and self.row is not None: self.cell = ""
        def handle_endtag(self, tag):
            if tag in ("td", "th") and self.cell is not None:
                self.row.append(self.cell.strip() or None); self.cell = None
            elif tag == "tr" and self.row is not None:
                self.rows.append(self.row); self.row = None
        def handle_data(self, d):
            if self.cell is not None: self.cell += d
    p = P(); p.feed(path.read_text(encoding="utf-8", errors="replace"))
    width = max((len(r) for r in p.rows), default=0)
    return pd.DataFrame([r + [None] * (width - len(r)) for r in p.rows])


def _read_any_table(path: Path) -> pd.DataFrame:
    """Read a spreadsheet with no header applied, whatever its real format is
    (the file extension isn't trusted: GVP '.xls' files are often XML or HTML)."""
    # Returns a list of tables: one per sheet, because the data isn't always on the first sheet
    head = path.read_bytes()[:2048]
    if head.startswith(b"PK"):                       # real .xlsx
        return list(pd.read_excel(path, header=None, engine="openpyxl", sheet_name=None).values())
    if head.startswith(b"\xd0\xcf\x11\xe0"):         # real old-style .xls
        return list(pd.read_excel(path, header=None, engine="xlrd", sheet_name=None).values())
    text = head.decode("utf-8", errors="replace").lstrip("﻿ \r\n\t").lower()
    if "urn:schemas-microsoft-com:office:spreadsheet" in text or text.startswith("<?xml"):
        return [_read_spreadsheetml(path)]
    if text.startswith("<"):
        return [_read_html_table(path)]
    return [pd.read_csv(path, header=None, sep=None, engine="python", encoding_errors="replace")]


def _key(v) -> str:
    return "".join(ch for ch in str(v).lower() if ch.isalnum())


def _apply_header(sheets: list, path: Path) -> pd.DataFrame:
    """Find the sheet and row holding the column names. GVP files put citation and
    title rows above the table, sometimes many of them."""
    for raw in sheets:
        for i in range(min(100, len(raw))):
            keys = {_key(v) for v in raw.iloc[i].values}
            if keys & {"volcanoname", "volcanonumber", "vnum"}:
                df = raw.iloc[i + 1:].reset_index(drop=True)
                df.columns = [str(c) for c in raw.iloc[i].values]
                return df.dropna(how="all")
    preview = [" | ".join(str(v) for v in raw.iloc[r].values if pd.notna(v))[:120]
               for raw in sheets[:3] for r in range(min(5, len(raw)))]
    raise SystemExit(f"Couldn't find a header row with 'Volcano Name' or 'Volcano Number' in "
                     f"{path.name} ({len(sheets)} sheet(s)). First rows look like:\n  " + "\n  ".join(preview))


def _read_gvp(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Can't find {path}. Put the file in the same folder you run this script from.")
    try:
        sheets = _read_any_table(path)
    except ImportError as e:  # .xls needs xlrd, .xlsx needs openpyxl
        raise SystemExit(f"Can't read {path.name}: {e}\nRun: py -m pip install -r requirements.txt")
    except Exception as e:
        raise SystemExit(f"Can't read {path.name} ({type(e).__name__}: {e}).\n"
                         "Try opening it in Excel and saving it as .xlsx, then use that file.")
    df = _apply_header(sheets, path)
    # Accept small spelling differences ("Volcano_Number", "volcano number", "Lat", ...)
    canon = {"volcanoname": "Volcano Name", "volcanonumber": "Volcano Number", "volcanono": "Volcano Number",
             "vnum": "Volcano Number", "eruptionnumber": "Eruption Number", "eruptionno": "Eruption Number",
             "vei": "VEI", "maxvei": "VEI", "startyear": "Start Year", "startmonth": "Start Month",
             "startday": "Start Day", "latitude": "Latitude", "lat": "Latitude", "longitude": "Longitude",
             "lon": "Longitude", "long": "Longitude", "eruptioncategory": "Eruption Category"}
    def norm(c):
        key = "".join(ch for ch in str(c).lower() if ch.isalnum())
        return canon.get(key, str(c).strip())
    df.columns = [norm(c) for c in df.columns]
    return df.loc[:, ~df.columns.duplicated()]


def volcano_coords_gvp(path: Path) -> pd.DataFrame:
    """Volcano Number -> Latitude/Longitude from the GVP volcano list."""
    df = _read_gvp(path)
    missing = [c for c in ["Latitude", "Longitude"] if c not in df.columns]
    if missing or not ({"Volcano Number", "Volcano Name"} & set(df.columns)):
        raise SystemExit(f"GVP volcano list needs Volcano Number (or Volcano Name), Latitude and "
                         f"Longitude columns. Columns found: {list(df.columns)}")
    keep = [c for c in ["Volcano Number", "Volcano Name", "Latitude", "Longitude"] if c in df.columns]
    df = df[keep].copy()
    for c in ["Latitude", "Longitude"] + (["Volcano Number"] if "Volcano Number" in df.columns else []):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["Latitude", "Longitude"])


def volcano_labels_gvp(xlsx: Path, start_year: int, min_vei: int, days_after: int,
                       volcano_list: Path = None) -> pd.DataFrame:
    log(f"Volcanoes (GVP spreadsheet: {xlsx.name})")
    df = _read_gvp(xlsx)
    has_coords = "Latitude" in df.columns and "Longitude" in df.columns
    if has_coords:
        for c in ["Latitude", "Longitude"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        has_coords = df[["Latitude", "Longitude"]].notna().all(axis=1).all()
    if volcano_list is not None and has_coords:
        log("  eruption file already has coordinates, volcano list not needed")
    elif volcano_list is not None:
        coords = volcano_coords_gvp(volcano_list)
        if "Volcano Number" in df.columns and "Volcano Number" in coords.columns:
            key = "Volcano Number"
            df[key] = pd.to_numeric(df[key], errors="coerce")
            coords = coords.drop(columns=["Volcano Name"], errors="ignore")
        elif "Volcano Name" in df.columns and "Volcano Name" in coords.columns:
            key = "_name_key"
            df[key] = df["Volcano Name"].astype(str).str.strip().str.lower()
            coords[key] = coords["Volcano Name"].astype(str).str.strip().str.lower()
            coords = coords.drop(columns=["Volcano Name", "Volcano Number"], errors="ignore")
        else:
            raise SystemExit("Can't match eruptions to the volcano list: no shared Volcano Number or "
                             f"Volcano Name column.\nEruption file columns: {list(df.columns)}")
        log(f"  adding coordinates from {volcano_list.name} (matched on {key.strip('_').replace('_key', '')})")
        coords = coords.drop_duplicates(key)
        df = df.merge(coords, on=key, how="left", suffixes=("", "_vlist"))
        if "Latitude_vlist" in df.columns:   # eruption file had some coords: fill gaps only
            for c in ["Latitude", "Longitude"]:
                df[c] = df[c].fillna(df[f"{c}_vlist"])
        log(f"  {df['Latitude'].notna().sum()} of {len(df)} eruptions matched to coordinates")
    need = ["Volcano Name", "Eruption Number", "VEI", "Start Year", "Start Month", "Start Day",
            "Latitude", "Longitude"]
    if volcano_list is None and ("Latitude" not in df.columns or "Longitude" not in df.columns):
        raise SystemExit("Eruption spreadsheet has no Latitude/Longitude. Also pass the GVP volcano "
                         "list with --gvp-volcanoes so coordinates can be looked up.")
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"GVP spreadsheet is missing columns {missing}. Columns found: {list(df.columns)}")
    if "Eruption Category" in df.columns:
        df = df[df["Eruption Category"].astype(str).str.contains("Confirmed", case=False)]
    for c in ["VEI", "Start Year", "Start Month", "Start Day", "Latitude", "Longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["Start Year"] >= start_year) & (df["VEI"] >= min_vei) &
            (df["Start Month"] >= 1) & (df["Start Day"] >= 1)].dropna(subset=["Latitude", "Longitude"])
    rows = []
    for _, r in df.iterrows():
        try:
            d0 = pd.Timestamp(int(r["Start Year"]), int(r["Start Month"]), int(r["Start Day"]))
        except ValueError:
            continue
        for k in range(days_after + 1):
            rows.append({"class": "volcano", "event_id": f"volcano_{int(r['Eruption Number'])}",
                         "event_name": r["Volcano Name"], "date": (d0 + pd.Timedelta(days=k)).strftime("%Y-%m-%d"),
                         "lat": r["Latitude"], "lon": r["Longitude"], "source": "GVP"})
    out = pd.DataFrame(rows)
    log(f"  {out['event_id'].nunique() if len(out) else 0} eruptions, {len(out)} eruption-days")
    return out


# ----------------------------------------------------------------------------- labels: EONET

def eonet_events(raw: Path, category: str, start: str) -> list:
    """Fetch EONET events one year at a time: asking for 20+ years at once makes the
    NASA server time out (HTTP 504). Each year is saved, so a rerun only fetches what's missing."""
    old = raw / f"eonet_{category}.json"            # single-file cache from older runs
    if old.exists():
        return json.loads(old.read_text(encoding="utf-8"))["events"]
    events, failed = {}, []
    for year in range(int(start[:4]), time.gmtime().tm_year + 1):
        params = {"category": category, "status": "all",
                  "start": max(start, f"{year}-01-01"), "end": f"{year}-12-31"}
        dest = raw / f"eonet_{category}_{year}.json"
        for attempt in range(4):
            try:
                download(EONET_URL, dest, params=params)
                break
            except requests.RequestException as e:
                if attempt == 3:
                    log(f"  {year}: NASA EONET didn't answer ({e.__class__.__name__}), giving up on this year")
                    continue
                wait = 5 * 2 ** attempt
                log(f"  {year}: NASA EONET didn't answer ({e.__class__.__name__}), retrying in {wait}s")
                time.sleep(wait)
        else:
            failed.append(year)
            continue
        for ev in json.loads(dest.read_text(encoding="utf-8")).get("events", []):
            events[ev["id"]] = ev                   # events spanning New Year appear twice
    if failed:
        log(f"  WARNING: skipped years {failed} (EONET kept failing). Run the script again later "
            f"to fill them in; years already downloaded are kept.")
    return list(events.values())


def eonet_labels(raw: Path, category: str, cls: str, start: str) -> pd.DataFrame:
    log(f"{cls.capitalize()} (EONET {category})")
    rows = []
    for ev in eonet_events(raw, category, start):
        for g in ev.get("geometry", []):
            if g["type"] == "Point":
                lon, lat = g["coordinates"][:2]
            elif g["type"] == "Polygon":
                lat, lon = polygon_centroid(g["coordinates"])
            else:
                continue
            rows.append({"class": cls, "event_id": f"{cls}_{ev['id']}", "event_name": ev["title"],
                         "date": g["date"][:10], "lat": lat, "lon": lon, "source": "EONET"})
    out = pd.DataFrame(rows).drop_duplicates(["event_id", "date"]) if rows else pd.DataFrame(rows)
    log(f"  {out['event_id'].nunique() if len(out) else 0} events, {len(out)} event-days")
    return out


# ----------------------------------------------------------------------------- labels: background

def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2 +
         np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def background_labels(events: pd.DataFrame, n: int, seed: int, min_km=500) -> pd.DataFrame:
    log("Background (random places/dates away from events)")
    rng = random.Random(seed)
    dates = events["date"].tolist()
    by_date = {d: g[["lat", "lon"]].to_numpy() for d, g in events.groupby("date")}
    rows, tries = [], 0
    while len(rows) < n and tries < n * 50:
        tries += 1
        d = rng.choice(dates)                      # same date distribution as events
        lat = math.degrees(math.asin(rng.uniform(-0.87, 0.87)))   # ~ +/-60 deg, area-uniform
        lon = rng.uniform(-179, 179)
        pts = by_date.get(d)
        if pts is not None and (haversine_km(lat, lon, pts[:, 0], pts[:, 1]) < min_km).any():
            continue
        rows.append({"class": "background", "event_id": f"bg_{len(rows):05d}", "event_name": "",
                     "date": d, "lat": round(lat, 3), "lon": round(lon, 3), "source": "random"})
    log(f"  {len(rows)} background samples")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage: labels

def build_labels(a) -> pd.DataFrame:
    raw = a.out / "raw"
    parts = [storm_labels(raw, a.start_year, a.min_wind)]
    if a.gvp:
        vlist = Path(a.gvp_volcanoes) if a.gvp_volcanoes else None
        parts.append(volcano_labels_gvp(Path(a.gvp), a.start_year, a.min_vei, a.volcano_days, vlist))
    else:
        log("No --gvp file given: falling back to EONET volcanoes (far fewer events)")
        parts.append(eonet_labels(raw, "volcanoes", "volcano", f"{a.start_year}-01-01"))
    parts.append(eonet_labels(raw, "wildfires", "wildfire", f"{a.start_year}-01-01"))
    ev = pd.concat([p for p in parts if len(p)], ignore_index=True)
    ev = ev[ev["date"] >= f"{a.start_year}-01-01"]

    # Balance: cap days per event, then cap images per class
    balanced = []
    for cls, g in ev.groupby("class"):
        g = cap_per_event(g, a.max_per_event, a.seed)
        balanced.append(sample_class(g, a.per_class, a.seed))
    ev = pd.concat(balanced, ignore_index=True)

    bg = background_labels(ev, a.per_class, a.seed)
    labels = pd.concat([ev, bg], ignore_index=True)
    labels["lon"] = ((labels["lon"] + 180) % 360) - 180
    labels["split"] = labels["event_id"].map(lambda e: split_for(e, a.seed))
    labels = labels.sort_values(["class", "event_id", "date"]).reset_index(drop=True)

    a.out.mkdir(parents=True, exist_ok=True)
    labels.to_csv(a.out / "labels.csv", index=False)
    log("labels.csv written:")
    print(pd.crosstab(labels["class"], labels["split"], margins=True).to_string())
    print("\nEvents per class:\n" + labels.groupby("class")["event_id"].nunique().to_string())
    return labels


# ----------------------------------------------------------------------------- stage: images

def bbox(lat, lon, half):
    lat0, lat1 = max(lat - half, -90), min(lat + half, 90)
    lon0, lon1 = lon - half, lon + half
    if lon0 < -180: lon0, lon1 = -180, -180 + 2 * half      # shift box instead of wrapping
    if lon1 > 180:  lon0, lon1 = 180 - 2 * half, 180
    return f"{lat0},{lon0},{lat1},{lon1}"                   # WMS 1.3.0 + EPSG:4326 = lat,lon order


def quality(img: Image.Image, cls: str, layer_key: str):
    a = np.asarray(img.convert("L"), dtype=np.uint8)
    black = (a < 8).mean()
    white = (a > 225).mean()
    if layer_key == "so2":
        return "ok", black, white                           # data layer: don't filter on brightness
    if black > 0.30:
        return "reject_nodata", black, white                # swath gap / missing data
    if cls != "storm" and white > 0.80:
        return "reject_cloud", black, white                 # storms are meant to be white
    return "ok", black, white


def fetch_one(row, layer_key, layer, out_dir: Path, size, retries=3):
    path = out_dir / layer_key / row["split"] / row["class"] / f"{row['event_id']}_{row['date']}.jpg"
    rec = {"event_id": row["event_id"], "date": row["date"], "class": row["class"],
           "split": row["split"], "layer": layer_key, "path": str(path)}
    if path.exists():
        return {**rec, "status": "ok_cached"}
    params = {"SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0", "LAYERS": layer,
              "CRS": "EPSG:4326", "BBOX": bbox(row["lat"], row["lon"], BOX_HALF[row["class"]]),
              "WIDTH": size, "HEIGHT": size, "FORMAT": "image/jpeg", "TIME": row["date"]}
    for attempt in range(retries):
        try:
            r = requests.get(GIBS_WMS, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200 and r.headers.get("Content-Type", "").startswith("image"):
                img = Image.open(io.BytesIO(r.content))
                status, black, white = quality(img, row["class"], layer_key)
                if status == "ok":
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(r.content)
                return {**rec, "status": status, "black": round(black, 3), "white": round(white, 3)}
            err = f"http_{r.status_code}"
        except Exception as e:  # network hiccup
            err = type(e).__name__
        time.sleep(2 ** attempt)
    return {**rec, "status": f"error_{err}"}


def download_images(a, labels: pd.DataFrame):
    img_dir = a.out / "images"
    keys = [k.strip() for k in a.layers.split(",")]
    records = []
    for key in keys:
        layer = LAYERS.get(key, key)                        # allow raw GIBS layer names too
        rows = labels.to_dict("records")
        if key == "so2":
            rows = [r for r in rows if r["date"] >= "2004-10-01"]
        log(f"Layer {key} ({layer}): {len(rows)} images")
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = [pool.submit(fetch_one, r, key, layer, img_dir, a.size) for r in rows]
            for i, f in enumerate(as_completed(futs), 1):
                records.append(f.result())
                if i % 100 == 0 or i == len(futs):
                    ok = sum(r["status"].startswith("ok") for r in records if r["layer"] == key)
                    log(f"  {i}/{len(futs)} done, {ok} kept")
    if not records:
        log("No images to download.")
        return
    man = pd.DataFrame(records)
    man.to_csv(a.out / "manifest.csv", index=False)
    log("manifest.csv written. Status per layer/class:")
    man["kept"] = man["status"].str.startswith("ok")
    print(man.pivot_table(index=["layer", "class"], columns="kept", values="event_id",
                          aggfunc="count", fill_value=0).to_string())


# ----------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--stage", choices=["all", "labels", "images"], default="all")
    p.add_argument("--gvp", help="path to the GVP eruptions .xlsx (optional; EONET used if omitted)")
    p.add_argument("--gvp-volcanoes", help="path to the GVP volcano list (.xls/.xlsx); supplies "
                                           "coordinates when the eruption file has none")
    p.add_argument("--layers", default="true,721", help="comma list: true,721,367,so2 or raw GIBS names")
    p.add_argument("--start-year", type=int, default=2003)
    p.add_argument("--min-wind", type=float, default=64, help="knots; 64 = hurricane strength")
    p.add_argument("--min-vei", type=int, default=2)
    p.add_argument("--volcano-days", type=int, default=4, help="days after eruption start to include")
    p.add_argument("--max-per-event", type=int, default=5, help="max images per single event")
    p.add_argument("--per-class", type=int, default=800, help="max images per class")
    p.add_argument("--size", type=int, default=512, help="image width/height in pixels")
    p.add_argument("--workers", type=int, default=4, help="parallel downloads (be polite to NASA)")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    if a.stage in ("all", "labels"):
        labels = build_labels(a)
    else:
        if not (a.out / "labels.csv").exists():
            raise SystemExit(f"{a.out / 'labels.csv'} not found. Run with --stage labels first.")
        labels = pd.read_csv(a.out / "labels.csv")
    if a.stage in ("all", "images"):
        download_images(a, labels)
    log("Done.")


if __name__ == "__main__":
    sys.exit(main())