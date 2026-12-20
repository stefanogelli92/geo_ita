"""Optional, local postal evidence. A CAP alone never identifies an address."""
from collections import defaultdict
from pathlib import Path
import re
from zipfile import ZipFile

import geopandas as gpd
import pandas as pd

from geo_ita.src._administrative_history import normalize_code


def _cap(value):
    if pd.isna(value) or not str(value).strip():
        return None
    text = str(value).strip()
    if not isinstance(value, str):
        text = text.removesuffix(".0")
    return text if re.fullmatch("[0-9]{5}", text) else ""


class PostalIndex:
    """Load once and reuse across checks. Codes must refer to the same snapshot."""

    def __init__(self, source=None):
        if source is None:
            from geo_ita.src._postal_update import active_path
            source = active_path()
        if isinstance(source, pd.DataFrame):
            data = source
        elif Path(source).suffix.lower() == ".zip":
            with ZipFile(source) as archive, archive.open("csv/gi_cap.csv") as f:
                data = pd.read_csv(f, sep=";", dtype=str, keep_default_na=False)
        else:
            data = pd.read_csv(Path(source), sep=None, engine="python", dtype=str, keep_default_na=False)
        code = "codice_comune" if "codice_comune" in data else "codice_istat"
        if data.empty or code not in data or "cap" not in data:
            raise ValueError("Expected cap and codice_comune or codice_istat in a nonempty reference")
        pairs = defaultdict(set)
        self.codes = set()
        for i, (raw, key) in enumerate(zip(data.cap, data[code]), 1):
            cap, municipality = _cap(raw), normalize_code(key)
            if not cap or municipality is None:
                raise ValueError(f"Invalid CAP reference record {i}")
            pairs[cap].add(municipality)
            self.codes.add(municipality)
        self.by_cap = {k: frozenset(v) for k, v in pairs.items()}

    def status(self, value, code=None):
        cap = _cap(value)
        if not cap:
            return "missing" if cap is None else "malformed"
        if cap not in self.by_cap:
            return "unknown_cap"
        code = normalize_code(code)
        if code is None:
            return "no_match"
        if code not in self.codes:
            return "uncovered_code"
        choices = self.by_cap[cap]
        if code not in choices:
            return "conflict"
        return "compatible" if len(choices) == 1 else "compatible_shared"


def _zones(source, geometry, caps):
    zones = source if isinstance(source, gpd.GeoDataFrame) else gpd.read_file(Path(source))
    if (zones.empty or zones.crs is None or "cap" not in zones
            or not zones.geom_type.isin(["Polygon", "MultiPolygon"]).all()
            or zones.is_empty.any() or not zones.is_valid.all()):
        raise ValueError("Expected valid CAP polygons with a CRS and a cap column")
    zones = gpd.GeoDataFrame({"zone": zones.cap.map(_cap)}, geometry=zones.geometry).reset_index(drop=True)
    if not zones.zone.map(bool).all():
        raise ValueError("Invalid polygon CAP")
    points = gpd.GeoDataFrame(geometry=gpd.GeoSeries(geometry.values, crs="EPSG:4326"))
    valid = points.is_valid & ~points.is_empty & points.geometry.x.between(-180, 180) & points.geometry.y.between(-90, 90)
    hits = gpd.sjoin(points[valid].to_crs(zones.crs), zones, predicate="intersects")
    hits["inside"] = hits.geometry.reset_index(drop=True).within(
        zones.geometry.take(hits.index_right).reset_index(drop=True)).to_numpy()
    result = pd.Series("outside_coverage", index=points.index)
    result[~valid] = "invalid_point"
    if not hits.empty:
        grouped = hits.groupby(level=0)
        zone = grouped.zone.first()
        expected = caps.map(_cap).reindex(zone.index)
        result.loc[zone.index] = "conflict"
        result.loc[zone.index[zone.eq(expected)]] = "compatible"
        result.loc[zone.index[~expected.map(bool)]] = "no_cap"
        ambiguous = grouped.zone.nunique().gt(1) | ~grouped.inside.all()
        result.loc[zone.index[ambiguous]] = "ambiguous"
    return result


def apply_postal(frame, column, index, boundaries, city_codes, point_codes, correction):
    """Check matched candidates before counting solved issues."""
    caps = frame[column]
    codes = city_codes if city_codes is not None else point_codes
    if codes is None:
        codes = [None] * len(frame)
    if index is None:
        frame["cap_status"] = caps.map(lambda v: "missing" if _cap(v) is None else
                                       "malformed" if not _cap(v) else "format_only")
    else:
        frame["cap_status"] = [index.status(c, k) for c, k in zip(caps, codes)]
    issues = frame.cap_status.isin(["missing", "malformed", "unknown_cap", "uncovered_code", "conflict"])
    conflict = frame.cap_status.eq("conflict")
    if index is not None and point_codes is not None:
        frame["cap_point_status"] = [index.status(c, k) for c, k in zip(caps, point_codes)]
        issues |= frame.cap_point_status.isin(["uncovered_code", "conflict"])
        conflict |= frame.cap_point_status.eq("conflict")
    if boundaries is not None:
        frame["cap_zone_status"] = _zones(boundaries, frame.geometry, caps)
        issues |= frame.cap_zone_status.isin(["conflict", "ambiguous", "invalid_point"])
        conflict |= frame.cap_zone_status.isin(["conflict", "ambiguous"])
    frame["cap_check"] = issues
    frame["cap_veto"] = False
    if correction in frame:
        # Keep the proposed value for the audit, never present it as a safe correction.
        veto = conflict & frame[correction].notna()
        frame["cap_veto"] = veto
        frame["cap_rejected_proposal"] = frame[correction].where(veto)
        frame.loc[veto, correction] = None
