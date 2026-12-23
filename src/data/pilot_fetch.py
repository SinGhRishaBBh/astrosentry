"""Pilot dataset acquisition from Fink ZTF API and interim Parquet generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_yaml, resolve_path
from src.data.fink_client import FinkClient
from src.data.provenance import write_metadata_summary
from src.preprocessing.cleaning import clean_observations
from src.preprocessing.quality_control import evaluate_quality_table
from src.preprocessing.validation import validate_and_map_fink_records


def fetch_and_prepare_pilot(config_path: str | Path = "configs/data.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch balanced pilot dataset across 4 target classes and save interim Parquet tables."""
    cfg = load_yaml(config_path)
    pilot_cfg = cfg.get("pilot", {})
    per_class = int(pilot_cfg.get("per_class_target", 150))
    target_classes = pilot_cfg.get("target_classes", {})
    interim_dir = resolve_path(cfg.get("paths", {}).get("interim_dir", "data/interim"))
    interim_dir.mkdir(parents=True, exist_ok=True)

    client = FinkClient(config_path)
    all_cleaned_frames: list[pd.DataFrame] = []
    seen_global_ids: set[str] = set()
    class_counts: dict[str, int] = {}

    for group_name, group_info in target_classes.items():
        fink_classes = group_info.get("fink_classes", [])
        group_ids: list[str] = []

        for fc in fink_classes:
            if len(group_ids) >= per_class:
                break
            needed = per_class - len(group_ids)
            # Query enough alerts to get unique objectIds
            query_n = min(1500, max(100, needed * 8))
            try:
                rows = client.get_latests(fc, n=query_n)
            except Exception:
                continue

            for r in rows:
                oid = r.get("i:objectId")
                if oid and oid not in seen_global_ids:
                    seen_global_ids.add(oid)
                    group_ids.append(oid)
                    if len(group_ids) >= per_class:
                        break

        class_counts[group_name] = len(group_ids)
        if not group_ids:
            continue

        safe_name = group_name.lower().replace(" ", "_")
        cache_file = client.raw_dir / f"pilot_objects_{safe_name}.json"
        if cache_file.exists() and cache_file.stat().st_size > 100:
            with cache_file.open("r", encoding="utf-8") as f:
                raw_obs = json.load(f)
            cached_ids = {r.get("i:objectId") for r in raw_obs if r.get("i:objectId")}
            seen_global_ids.update(cached_ids)
            class_counts[group_name] = len(cached_ids)
            obj_group_map = {oid: group_name for oid in cached_ids}
        else:
            raw_obs = client.get_objects(
                group_ids,
                withupperlim=False,
                cache_name=f"pilot_objects_{safe_name}.json",
                batch_size=10,
            )
            obj_group_map = {oid: group_name for oid in group_ids}
        mapped_df = validate_and_map_fink_records(
            raw_obs,
            object_group_map=obj_group_map,
            source_name="Fink ZTF API",
            config_path=str(config_path),
        )
        cleaned_df = clean_observations(mapped_df, config_path=str(config_path))
        all_cleaned_frames.append(cleaned_df)

    if all_cleaned_frames:
        full_cleaned = pd.concat(all_cleaned_frames, ignore_index=True)
        # Global deduplication safety pass
        full_cleaned = clean_observations(full_cleaned, config_path=str(config_path))
    else:
        full_cleaned = pd.DataFrame()

    quality_df = evaluate_quality_table(full_cleaned, config_path=str(config_path))

    full_cleaned.to_parquet(interim_dir / "observations.parquet", index=False)
    quality_df.to_parquet(interim_dir / "quality_summary.parquet", index=False)

    summary = {
        "target_per_class": per_class,
        "fetched_objects_per_class": class_counts,
        "total_objects": int(quality_df["objectId"].nunique()) if not quality_df.empty else 0,
        "total_observations": int(len(full_cleaned)),
        "quality_tier_counts": quality_df["quality_tier"].value_counts().to_dict() if not quality_df.empty else {},
    }
    write_metadata_summary("pilot_dataset_summary.json", summary, cfg.get("paths", {}).get("metadata_dir", "data/metadata"))

    return full_cleaned, quality_df


if __name__ == "__main__":
    obs, qc = fetch_and_prepare_pilot()
    print(f"Saved {len(obs)} observations across {len(qc)} objects.")
    print(qc["quality_tier"].value_counts())
