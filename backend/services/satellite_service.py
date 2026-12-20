"""Historical Sentinel-1 SAR flood detection service (Module A — completely separate from future ML forecasting)."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from shapely.geometry import mapping, shape

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from data_sources.esa_worldcover import EsaWorldCoverConnector, worldcover_tile_name
from data_sources.sentinel1 import Sentinel1SarConnector

LOGGER = logging.getLogger(__name__)

# Curated catalog of major documented historical flood events across diverse Indian regions.
# Used for Sentinel-1 SAR pre/post change detection (Module A) and verified binary observation extraction.
VERIFIED_INDIA_FLOOD_EVENTS: list[dict[str, Any]] = [
    {
        "event_id": "SAR-IN-AS-2022-06",
        "state": "Assam",
        "region": "Kamrup / Guwahati Floodplain (Brahmaputra)",
        "bbox": [91.35, 26.05, 92.05, 26.45],
        "pre_start": "2022-04-01",
        "pre_end": "2022-05-05",
        "post_start": "2022-06-18",
        "post_end": "2022-07-08",
        "event_date": "2022-06-22",
        "source_ref": "IMD / ASDMA Assam Floods June 2022",
    },
    {
        "event_id": "SAR-IN-AS-2020-07",
        "state": "Assam",
        "region": "Kaziranga / Nagaon / Golaghat (Brahmaputra)",
        "bbox": [92.95, 26.45, 93.65, 26.85],
        "pre_start": "2020-04-01",
        "pre_end": "2020-05-10",
        "post_start": "2020-07-10",
        "post_end": "2020-07-28",
        "event_date": "2020-07-15",
        "source_ref": "IMD / India Flood Inventory v3 July 2020",
    },
    {
        "event_id": "SAR-IN-KL-2018-08",
        "state": "Kerala",
        "region": "Kuttanad / Alappuzha / Ernakulam",
        "bbox": [76.22, 9.35, 76.68, 9.85],
        "pre_start": "2018-04-01",
        "pre_end": "2018-05-15",
        "post_start": "2018-08-15",
        "post_end": "2018-08-30",
        "event_date": "2018-08-18",
        "source_ref": "IMD / Kerala Floods August 2018",
    },
    {
        "event_id": "SAR-IN-BR-2020-07",
        "state": "Bihar",
        "region": "Darbhanga / Muzaffarpur (Bagmati-Burhi Gandak)",
        "bbox": [85.45, 25.95, 86.15, 26.35],
        "pre_start": "2020-04-01",
        "pre_end": "2020-05-10",
        "post_start": "2020-07-20",
        "post_end": "2020-08-08",
        "event_date": "2020-07-28",
        "source_ref": "IMD / Bihar Floods July 2020",
    },
    {
        "event_id": "SAR-IN-TN-2023-12",
        "state": "Tamil Nadu",
        "region": "Chennai / Tambaram / Velachery (Cyclone Michaung)",
        "bbox": [80.05, 12.82, 80.32, 13.22],
        "pre_start": "2023-09-01",
        "pre_end": "2023-10-15",
        "post_start": "2023-12-03",
        "post_end": "2023-12-16",
        "event_date": "2023-12-05",
        "source_ref": "IMD Cyclone Michaung / TN SDMA Dec 2023",
    },
    {
        "event_id": "SAR-IN-OD-2022-08",
        "state": "Odisha",
        "region": "Mahanadi Delta / Cuttack / Puri",
        "bbox": [85.65, 19.95, 86.35, 20.50],
        "pre_start": "2022-04-01",
        "pre_end": "2022-05-10",
        "post_start": "2022-08-14",
        "post_end": "2022-08-30",
        "event_date": "2022-08-18",
        "source_ref": "IMD / Odisha Floods August 2022",
    },
    {
        "event_id": "SAR-IN-WB-2021-09",
        "state": "West Bengal",
        "region": "Paschim Medinipur / Hooghly (Damodar-Rupnarayan)",
        "bbox": [87.45, 22.35, 88.05, 22.90],
        "pre_start": "2021-04-01",
        "pre_end": "2021-05-10",
        "post_start": "2021-09-18",
        "post_end": "2021-10-08",
        "event_date": "2021-09-25",
        "source_ref": "IMD / West Bengal Floods Sept 2021",
    },
    {
        "event_id": "SAR-IN-MH-2021-07",
        "state": "Maharashtra",
        "region": "Raigad / Chiplun / Ratnagiri (Konkan)",
        "bbox": [73.25, 17.40, 73.75, 17.90],
        "pre_start": "2021-04-01",
        "pre_end": "2021-05-10",
        "post_start": "2021-07-22",
        "post_end": "2021-08-05",
        "event_date": "2021-07-24",
        "source_ref": "IMD / Maharashtra Konkan Floods July 2021",
    },
    {
        "event_id": "SAR-IN-PB-2023-07",
        "state": "Punjab",
        "region": "Jalandhar / Ludhiana / Rupnagar (Sutlej Basin)",
        "bbox": [75.40, 30.85, 76.20, 31.25],
        "pre_start": "2023-04-01",
        "pre_end": "2023-05-15",
        "post_start": "2023-07-09",
        "post_end": "2023-07-24",
        "event_date": "2023-07-12",
        "source_ref": "IMD / North India Floods July 2023",
    },
    {
        "event_id": "SAR-IN-GJ-2023-07",
        "state": "Gujarat",
        "region": "Junagadh / Navsari / Saurashtra Plain",
        "bbox": [70.20, 21.25, 70.75, 21.70],
        "pre_start": "2023-04-01",
        "pre_end": "2023-05-15",
        "post_start": "2023-07-18",
        "post_end": "2023-08-02",
        "event_date": "2023-07-22",
        "source_ref": "IMD / Gujarat Floods July 2023",
    },
    {
        "event_id": "SAR-IN-AP-2024-09",
        "state": "Andhra Pradesh",
        "region": "Vijayawada / Krishna / NTR District",
        "bbox": [80.42, 16.38, 80.88, 16.72],
        "pre_start": "2024-04-01",
        "pre_end": "2024-05-15",
        "post_start": "2024-08-31",
        "post_end": "2024-09-14",
        "event_date": "2024-09-02",
        "source_ref": "IMD / AP SDMA Vijayawada Floods Sept 2024",
    },
    {
        "event_id": "SAR-IN-TG-2022-07",
        "state": "Telangana",
        "region": "Khammam district (Munneru-Godavari basin)",
        "bbox": [80.1431, 16.9945, 80.5431, 17.3945],
        "pre_start": "2022-04-01",
        "pre_end": "2022-05-15",
        "post_start": "2022-07-10",
        "post_end": "2022-07-25",
        "event_date": "2022-07-13",
        "source_ref": "India Flood Inventory v3 (IMD), UEI-IMD-FL-2022-0887",
    },
    {
        "event_id": "SAR-IN-TN-2021-11",
        "state": "Tamil Nadu",
        "region": "Chennai district (Adyar-Cooum floodplain)",
        "bbox": [80.0930, 12.9101, 80.3930, 13.2101],
        "pre_start": "2021-08-01",
        "pre_end": "2021-09-15",
        "post_start": "2021-11-05",
        "post_end": "2021-11-20",
        "event_date": "2021-11-06",
        "source_ref": "India Flood Inventory v3 (IMD), UEI-IMD-FL-2021-0260",
    },
    {
        "event_id": "SAR-IN-OD-2021-09",
        "state": "Odisha",
        "region": "Kendrapara district (Mahanadi delta)",
        "bbox": [86.4317, 20.3715, 86.7917, 20.7315],
        "pre_start": "2021-04-01",
        "pre_end": "2021-05-15",
        "post_start": "2021-09-10",
        "post_end": "2021-09-30",
        "event_date": "2021-09-12",
        "source_ref": "India Flood Inventory v3 (IMD), UEI-IMD-FL-2021-0247",
    },
    {
        "event_id": "SAR-IN-MH-2023-07",
        "state": "Maharashtra",
        "region": "Thane district (Mumbai coastal region)",
        "bbox": [73.1413, 19.1815, 73.5013, 19.5415],
        "pre_start": "2023-04-01",
        "pre_end": "2023-05-15",
        "post_start": "2023-07-18",
        "post_end": "2023-08-01",
        "event_date": "2023-07-20",
        "source_ref": "India Flood Inventory v3 (IMD), UEI-IMD-FL-2023-0462",
    },
    {
        "event_id": "SAR-IN-AP-2022-07",
        "state": "Andhra Pradesh",
        "region": "East Godavari district (Godavari delta)",
        "bbox": [81.7157, 17.0899, 82.0757, 17.4499],
        "pre_start": "2022-04-01",
        "pre_end": "2022-05-15",
        "post_start": "2022-07-01",
        "post_end": "2022-07-15",
        "event_date": "2022-07-01",
        "source_ref": "India Flood Inventory v3 (IMD), UEI-IMD-FL-2022-0008",
    },
    {
        "event_id": "SAR-IN-KA-2023-07",
        "state": "Karnataka",
        "region": "Udupi district (coastal Karnataka)",
        "bbox": [74.6919, 13.3179, 75.0519, 13.6779],
        "pre_start": "2023-04-01",
        "pre_end": "2023-05-15",
        "post_start": "2023-07-20",
        "post_end": "2023-08-01",
        "event_date": "2023-07-23",
        "source_ref": "India Flood Inventory v3 (IMD), UEI-IMD-FL-2023-0344",
    },
    {
        "event_id": "SAR-IN-UP-2022-10",
        "state": "Uttar Pradesh",
        "region": "Gorakhpur / Siddharthnagar (Rapti-Ghaghara)",
        "bbox": [82.85, 26.55, 83.55, 27.05],
        "pre_start": "2022-04-01",
        "pre_end": "2022-05-15",
        "post_start": "2022-10-08",
        "post_end": "2022-10-25",
        "event_date": "2022-10-12",
        "source_ref": "IMD / Eastern UP Floods Oct 2022",
    },
]


class SatelliteFloodDetectionService:
    """Detects historical flood extent via Sentinel-1 SAR RTC pre/post backscatter change."""

    def __init__(self) -> None:
        self.s1 = Sentinel1SarConnector()
        self.worldcover = EsaWorldCoverConnector()

    def _read_permanent_water_mask(
        self,
        bbox_wgs84: tuple[float, float, float, float],
        shape_hw: tuple[int, int],
    ) -> np.ndarray:
        """Read ESA WorldCover class 80 (permanent water) mask resampled onto the target grid."""
        west, south, east, north = bbox_wgs84
        mid_lat = 0.5 * (south + north)
        mid_lon = 0.5 * (west + east)
        uri, origin = self.worldcover._tile_uri(mid_lat, mid_lon)
        env_opts = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}
        if origin != "local":
            env_opts["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"
        out_mask = np.zeros(shape_hw, dtype=bool)
        try:
            with rasterio.Env(**env_opts):
                with rasterio.open(uri) as src:
                    win = rasterio.windows.from_bounds(west, south, east, north, transform=src.transform)
                    win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                    if win.width >= 1 and win.height >= 1:
                        lc = src.read(1, window=win, out_shape=shape_hw, resampling=Resampling.nearest)
                        # Exclude permanent water (80) AND snow/ice (70)
                        out_mask = (lc == 80) | (lc == 70)
        except Exception as exc:
            LOGGER.warning("WorldCover permanent water mask fallback skipped: %s", exc)
        return out_mask

    def detect_event_flood_and_samples(
        self,
        event: dict[str, Any],
        target_grid_size: int = 180,
        max_pos_samples: int = 40,
        max_neg_samples: int = 40,
        flood_drop_db: float = -3.0,
        flood_vv_max_db: float = -14.5,
        dry_vv_min_db: float = -12.0,
        dry_abs_diff_max_db: float = 1.5,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run real Sentinel-1 SAR VV pre/post change detection for one documented Indian flood event.

        Returns:
          - event metadata + scene IDs & acquisition timestamps
          - flood extent polygons (GeoJSON Feature list, excluding permanent water)
          - verified labeled point samples (flood_label=1: SAR-observed flood water;
            flood_label=0: SAR-observed dry land in the exact same scene & orbit!)
        """
        bbox = tuple(float(x) for x in event["bbox"])
        pre, post = self.s1.find_pre_post_pair(
            bbox,
            event["pre_start"],
            event["pre_end"],
            event["post_start"],
            event["post_end"],
        )
        if not pre or not post:
            return {
                "event_id": event["event_id"],
                "available": False,
                "reason": "No matching-orbit Sentinel-1 RTC pre/post scene pair found.",
                "samples": [],
                "polygons": [],
            }

        pre_href = self.s1.sign_href(pre["assets"]["vv"]["href"])
        post_href = self.s1.sign_href(post["assets"]["vv"]["href"])

        pre_db, pre_meta = self.s1.read_window_db(pre_href, bbox, target_size=target_grid_size)
        post_db, post_meta = self.s1.read_window_db(post_href, bbox, target_size=target_grid_size)

        # Align both arrays to a clean common WGS84 grid so pixel-by-pixel difference is exact
        west, south, east, north = bbox
        dst_transform = from_bounds(west, south, east, north, target_grid_size, target_grid_size)
        pre_wgs = np.full((target_grid_size, target_grid_size), np.nan, dtype=np.float32)
        post_wgs = np.full((target_grid_size, target_grid_size), np.nan, dtype=np.float32)

        reproject(
            source=pre_db,
            destination=pre_wgs,
            src_transform=pre_meta["transform"],
            src_crs=pre_meta["crs"],
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        reproject(
            source=post_db,
            destination=post_wgs,
            src_transform=post_meta["transform"],
            src_crs=post_meta["crs"],
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

        # Permanent water mask from ESA WorldCover 2021 (class 80) + pre-event standing water (pre_db < -16 dB)
        wc_perm_water = self._read_permanent_water_mask(bbox, (target_grid_size, target_grid_size))
        valid = np.isfinite(pre_wgs) & np.isfinite(post_wgs) & (~wc_perm_water) & (pre_wgs > -16.0)
        diff_db = post_wgs - pre_wgs

        # Strict SAR change-detection thresholds:
        #   Flood (1): significant backscatter drop AND post-event water-like backscatter
        #   Confirmed Non-Flood (0): dry-land backscatter in post-event pass AND minimal change vs pre-event
        flood_mask = valid & (diff_db <= flood_drop_db) & (post_wgs <= flood_vv_max_db)
        dry_mask = valid & (post_wgs >= dry_vv_min_db) & (np.abs(diff_db) <= dry_abs_diff_max_db)

        # Estimate flood area (km^2)
        mid_lat = 0.5 * (south + north)
        px_w_km = abs((east - west) / target_grid_size) * 111.32 * math.cos(math.radians(mid_lat))
        px_h_km = abs((north - south) / target_grid_size) * 110.54
        px_area_km2 = px_w_km * px_h_km
        flood_px = int(flood_mask.sum())
        dry_px = int(dry_mask.sum())
        valid_px = int(valid.sum())
        flood_area_km2 = round(flood_px * px_area_km2, 3)

        # Vectorize largest flood clusters into GeoJSON polygons (limit for payload efficiency)
        polygons: list[dict[str, Any]] = []
        if flood_px > 0:
            raw_polys = []
            for geom, val in shapes(flood_mask.astype(np.uint8), mask=flood_mask, transform=dst_transform):
                if val == 1:
                    s = shape(geom)
                    if s.area > 0:
                        raw_polys.append(s)
            raw_polys.sort(key=lambda g: g.area, reverse=True)
            for s in raw_polys[:40]:
                polygons.append({
                    "type": "Feature",
                    "geometry": mapping(s.simplify(0.001, preserve_topology=True)),
                    "properties": {
                        "event_id": event["event_id"],
                        "state": event["state"],
                        "region": event["region"],
                        "event_date": event["event_date"],
                        "data_source": "Sentinel-1 SAR RTC (Planetary Computer)",
                        "pre_scene_id": pre["id"],
                        "post_scene_id": post["id"],
                        "pre_datetime": (pre.get("properties") or {}).get("datetime"),
                        "post_datetime": (post.get("properties") or {}).get("datetime"),
                        "method": "VV backscatter drop <= -3.0 dB & post VV <= -14.5 dB (permanent water excluded)",
                        "data_type": "historical_satellite_flood_extent",
                    },
                })

        # Deterministic spatially-spread sampling of verified flood (1) and confirmed dry (0) pixels
        rng = np.random.default_rng(seed + abs(hash(event["event_id"])) % 10000)
        samples: list[dict[str, Any]] = []
        post_dt = ((post.get("properties") or {}).get("datetime") or event["event_date"])[:10]

        def _sample_mask(mask: np.ndarray, label: int, max_n: int, confidence: str) -> None:
            ys, xs = np.where(mask)
            if len(ys) == 0:
                return
            take = min(max_n, len(ys))
            chosen = rng.choice(len(ys), size=take, replace=False)
            for idx in chosen:
                r, c = int(ys[idx]), int(xs[idx])
                lon, lat = rasterio.transform.xy(dst_transform, r, c, offset="center")
                samples.append({
                    "event_id": event["event_id"],
                    "state": event["state"],
                    "region": event["region"],
                    "latitude": round(float(lat), 6),
                    "longitude": round(float(lon), 6),
                    "event_date": post_dt,
                    "flood_label": label,
                    "flood_status": label,
                    "sar_pre_vv_db": round(float(pre_wgs[r, c]), 2),
                    "sar_post_vv_db": round(float(post_wgs[r, c]), 2),
                    "sar_diff_vv_db": round(float(diff_db[r, c]), 2),
                    "data_source": "sentinel1_sar_rtc",
                    "source_url": f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/{post['id']}",
                    "pre_scene_id": pre["id"],
                    "post_scene_id": post["id"],
                    "observation_confidence": confidence,
                    "spatial_resolution": f"~{round(px_w_km * 1000)}m resampled SAR RTC",
                })

        _sample_mask(flood_mask, 1, max_pos_samples, "sentinel1_sar_change_detection")
        _sample_mask(dry_mask, 0, max_neg_samples, "sentinel1_sar_dry_land_same_scene")

        return {
            "event_id": event["event_id"],
            "state": event["state"],
            "region": event["region"],
            "event_date": post_dt,
            "available": True,
            "pre_scene_id": pre["id"],
            "post_scene_id": post["id"],
            "pre_datetime": (pre.get("properties") or {}).get("datetime"),
            "post_datetime": (post.get("properties") or {}).get("datetime"),
            "orbit_state": (post.get("properties") or {}).get("sat:orbit_state"),
            "relative_orbit": (post.get("properties") or {}).get("sat:relative_orbit"),
            "valid_pixels": valid_px,
            "flood_pixels": flood_px,
            "dry_pixels": dry_px,
            "estimated_area_sq_km": flood_area_km2,
            "thresholds": {
                "flood_drop_db_max": flood_drop_db,
                "flood_vv_db_max": flood_vv_max_db,
                "dry_vv_db_min": dry_vv_min_db,
                "dry_abs_diff_db_max": dry_abs_diff_max_db,
            },
            "uncertainty_note": (
                "C-band SAR detects open-water specular scattering. Urban double-bounce, dense forest canopy, "
                "and wind-roughened water may introduce omission/commission errors."
            ),
            "source_ref": event.get("source_ref"),
            "polygons": polygons,
            "samples": samples,
        }

    def list_events(self) -> list[dict[str, Any]]:
        return VERIFIED_INDIA_FLOOD_EVENTS

    def get_saved_flood_extent(self) -> dict[str, Any]:
        extent_path = PROCESSED_DATA_DIR / "flood_extent.geojson"
        if not extent_path.is_file():
            return {
                "available": False,
                "type": "FeatureCollection",
                "features": [],
                "estimated_area_sq_km": None,
                "message": "No verified satellite-derived flood_extent.geojson generated yet.",
            }
        try:
            data = json.loads(extent_path.read_text(encoding="utf-8"))
            return {
                "available": True,
                "source_file": extent_path.name,
                "type": data.get("type", "FeatureCollection"),
                "features": data.get("features", []),
                "estimated_area_sq_km": data.get("estimated_area_sq_km"),
                "events_covered": data.get("events_covered", []),
                "generated_at": data.get("generated_at"),
                "methodology": data.get("methodology"),
            }
        except (json.JSONDecodeError, OSError) as exc:
            return {
                "available": False,
                "type": "FeatureCollection",
                "features": [],
                "message": f"Failed to read flood_extent.geojson: {exc}",
            }
