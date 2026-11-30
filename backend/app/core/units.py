"""Surveying linear unit conversion, LAS VLR unit detection, and DXF INSUNITS metadata."""

import re
import struct
from typing import Dict, Optional

US_SURVEY_FOOT_TO_M: float = 1200.0 / 3937.0  # Exact: 0.3048006096012192 m
INTL_FOOT_TO_M: float = 0.3048

SURVEY_UNITS: Dict[str, Dict[str, object]] = {
    "m": {
        "meters_per_unit": 1.0,
        "short": "m",
        "label": "Meters",
        "dxf_insunits": 6,
        "dxf_measurement": 1,
    },
    "us_ft": {
        "meters_per_unit": US_SURVEY_FOOT_TO_M,
        "short": "sft",
        "label": "US Survey Foot",
        "dxf_insunits": 21,
        "dxf_measurement": 0,
    },
    "intl_ft": {
        "meters_per_unit": INTL_FOOT_TO_M,
        "short": "ft",
        "label": "International Foot",
        "dxf_insunits": 2,
        "dxf_measurement": 0,
    },
}


def normalize_unit(unit: Optional[str]) -> str:
    """Normalize a linear unit string to 'm', 'us_ft', or 'intl_ft'."""
    if not unit:
        return "m"
    key = unit.strip().lower()
    if key in ("us_ft", "us_survey_foot", "foot_us", "sft", "us-ft", "9003"):
        return "us_ft"
    if key in ("intl_ft", "foot", "ft", "international_foot", "intl-ft", "9002"):
        return "intl_ft"
    if key in SURVEY_UNITS:
        return key
    return "m"


def unit_to_meters_factor(unit: Optional[str]) -> float:
    """Multiply a measurement in `unit` by this factor to get meters."""
    u = normalize_unit(unit)
    return float(SURVEY_UNITS[u]["meters_per_unit"])


def meters_to_unit_factor(unit: Optional[str]) -> float:
    """Multiply a measurement in meters by this factor to get `unit`."""
    return 1.0 / unit_to_meters_factor(unit)


def detect_las_header_linear_unit(header) -> str:
    """Inspect a laspy LasHeader CRS/WKT/GeoTIFF VLRs to detect linear unit ('m', 'us_ft', or 'intl_ft')."""
    # 1. Try pyproj CRS parsing via laspy header if available
    try:
        crs = header.parse_crs()
        if crs is not None:
            axis_info = getattr(crs, "axis_info", None)
            if axis_info:
                uname = (axis_info[0].unit_name or "").lower()
                cf = getattr(axis_info[0], "unit_conversion_factor", None)
                if "us survey" in uname or "us_survey" in uname or "foot_us" in uname:
                    return "us_ft"
                if cf is not None and abs(float(cf) - US_SURVEY_FOOT_TO_M) < 1e-8:
                    return "us_ft"
                if "foot" in uname or "ft" in uname:
                    return "intl_ft"
                if cf is not None and abs(float(cf) - INTL_FOOT_TO_M) < 1e-6:
                    return "intl_ft"
            wkt_str = crs.to_wkt().lower()
            if any(k in wkt_str for k in ("us survey foot", "foot_us", "us_survey_foot", "0.3048006096", "9003")):
                return "us_ft"
            if any(k in wkt_str for k in ("international foot", '"foot"', "0.3048", "9002")):
                return "intl_ft"
    except Exception:
        pass

    # 2. Fallback: inspect raw VLR bytes (WKT record 2112 / GeoTIFF GeoKeyDirectoryTag 34735)
    try:
        for vlr in getattr(header, "vlrs", []) or []:
            rec_id = getattr(vlr, "record_id", None)
            raw = getattr(vlr, "record_data", b"") or getattr(vlr, "record_data_bytes", lambda: b"")()
            if callable(raw):
                raw = raw()

            # GeoTIFF GeoKeyDirectoryTag (record_id 34735): sequence of uint16 quads
            if rec_id == 34735 and isinstance(raw, (bytes, bytearray)) and len(raw) >= 8:
                n_shorts = len(raw) // 2
                shorts = struct.unpack(f"<{n_shorts}H", raw[: n_shorts * 2])
                num_keys = shorts[3] if len(shorts) >= 4 else 0
                for k in range(num_keys):
                    base = 4 + k * 4
                    if base + 3 >= len(shorts):
                        break
                    key_id, tiff_tag, _cnt, val_offset = shorts[base : base + 4]
                    # 3076 = ProjLinearUnitsGeoKey, 4099 = VerticalUnitsGeoKey
                    if key_id in (3076, 4099) and tiff_tag == 0:
                        if val_offset == 9003:
                            return "us_ft"
                        if val_offset == 9002:
                            return "intl_ft"

            if isinstance(raw, (bytes, bytearray)) and raw:
                text = raw.decode("utf-8", errors="ignore").lower()
                if any(k in text for k in ("us survey foot", "us_survey_foot", "foot_us", "survey foot", "0.3048006096")):
                    return "us_ft"
                if re.search(r"epsg[\"':,\s]+9003\b", text):
                    return "us_ft"
                if any(k in text for k in ("international foot", "international_foot", "unit[\"foot\"", "0.3048")):
                    return "intl_ft"
                if re.search(r"epsg[\"':,\s]+9002\b", text):
                    return "intl_ft"
    except Exception:
        pass

    return "m"


def detect_las_linear_unit(las) -> str:
    """Inspect LAS file header CRS/WKT/GeoTIFF VLRs to detect linear unit."""
    return detect_las_header_linear_unit(las.header)
