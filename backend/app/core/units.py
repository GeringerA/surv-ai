"""Surveying linear unit conversion, LAS VLR unit detection, and DXF INSUNITS metadata."""

import re
import struct
from typing import Dict, Optional

US_SURVEY_FOOT_TO_M: float = 1200.0 / 3937.0  # Exact: 0.3048006096012192 m
INTL_FOOT_TO_M: float = 0.3048

SURVEY_UNIT_ORDER = ("intl_ft", "us_ft", "m")
DEFAULT_SURVEY_UNIT: str = "intl_ft"

SURVEY_UNITS: Dict[str, Dict[str, object]] = {
    "intl_ft": {"meters_per_unit": INTL_FOOT_TO_M, "short": "ft", "label": "International Foot", "dxf_insunits": 2, "dxf_measurement": 0},
    "us_ft": {"meters_per_unit": US_SURVEY_FOOT_TO_M, "short": "sft", "label": "US Survey Foot", "dxf_insunits": 21, "dxf_measurement": 0},
    "m": {"meters_per_unit": 1.0, "short": "m", "label": "Meters", "dxf_insunits": 6, "dxf_measurement": 1},
}

_INTL_FT_ALIASES = frozenset(("intl_ft", "foot", "ft", "international_foot", "intl-ft", "9002"))
_US_FT_ALIASES = frozenset(("us_ft", "us_survey_foot", "foot_us", "sft", "us-ft", "9003"))
_M_ALIASES = frozenset(("m", "meter", "meters", "metre", "metres", "9001"))


def normalize_unit(unit: Optional[str]) -> str:
    """Normalize a linear unit string to 'intl_ft', 'us_ft', or 'm' (default: 'intl_ft')."""
    key = (unit or "").strip().lower()
    if key in _INTL_FT_ALIASES:
        return "intl_ft"
    if key in _US_FT_ALIASES:
        return "us_ft"
    if key in _M_ALIASES:
        return "m"
    return key if key in SURVEY_UNITS else DEFAULT_SURVEY_UNIT


def unit_to_meters_factor(unit: Optional[str]) -> float:
    """Multiply a measurement in `unit` by this factor to get meters."""
    return float(SURVEY_UNITS[normalize_unit(unit)]["meters_per_unit"])


def meters_to_unit_factor(unit: Optional[str]) -> float:
    """Multiply a measurement in meters by this factor to get `unit`."""
    return 1.0 / unit_to_meters_factor(unit)


def _match_unit_text(text: str, check_epsg: bool = False) -> Optional[str]:
    low = text.lower()
    if any(k in low for k in ("us survey foot", "us_survey_foot", "foot_us", "survey foot", "0.3048006096")) or (
        check_epsg and re.search(r"epsg[\"':,\s]+9003\b", low)
    ) or (not check_epsg and "9003" in low):
        return "us_ft"
    if any(k in low for k in ("international foot", "international_foot", 'unit["foot"', '"foot"', "0.3048")) or (
        check_epsg and re.search(r"epsg[\"':,\s]+9002\b", low)
    ) or (not check_epsg and "9002" in low):
        return "intl_ft"
    return None


def detect_las_header_linear_unit(header) -> str:
    """Inspect a laspy LasHeader CRS/WKT/GeoTIFF VLRs to detect linear unit ('m', 'us_ft', or 'intl_ft')."""
    try:
        crs = header.parse_crs()
        if crs is not None:
            axis_info = getattr(crs, "axis_info", None)
            if axis_info:
                uname = (axis_info[0].unit_name or "").lower()
                cf = getattr(axis_info[0], "unit_conversion_factor", None)
                if any(k in uname for k in ("us survey", "us_survey", "foot_us")) or (cf is not None and abs(float(cf) - US_SURVEY_FOOT_TO_M) < 1e-8):
                    return "us_ft"
                if "foot" in uname or "ft" in uname or (cf is not None and abs(float(cf) - INTL_FOOT_TO_M) < 1e-6):
                    return "intl_ft"
            if hit := _match_unit_text(crs.to_wkt()):
                return hit
    except Exception:
        pass

    try:
        for vlr in getattr(header, "vlrs", []) or []:
            rec_id = getattr(vlr, "record_id", None)
            raw = getattr(vlr, "record_data", b"") or getattr(vlr, "record_data_bytes", lambda: b"")()
            if callable(raw):
                raw = raw()
            if not isinstance(raw, (bytes, bytearray)) or not raw:
                continue
            if rec_id == 34735 and len(raw) >= 8:
                shorts = struct.unpack(f"<{len(raw) // 2}H", raw[: (len(raw) // 2) * 2])
                for k in range(shorts[3] if len(shorts) >= 4 else 0):
                    base = 4 + k * 4
                    if base + 3 >= len(shorts):
                        break
                    key_id, tiff_tag, _, val_offset = shorts[base : base + 4]
                    if key_id in (3076, 4099) and tiff_tag == 0 and val_offset in (9002, 9003):
                        return "us_ft" if val_offset == 9003 else "intl_ft"
            if hit := _match_unit_text(raw.decode("utf-8", errors="ignore"), check_epsg=True):
                return hit
    except Exception:
        pass

    return "m"


def detect_las_linear_unit(las) -> str:
    """Inspect LAS file header CRS/WKT/GeoTIFF VLRs to detect linear unit."""
    return detect_las_header_linear_unit(las.header)
