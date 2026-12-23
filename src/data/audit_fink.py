"""Live Fink ZTF API schema and sample object audit script."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.config import load_yaml, resolve_path
from src.data.fink_client import FinkClient
from src.data.provenance import write_metadata_summary


def run_live_audit(config_path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Audit Fink /api/v1/schema and 5-10 sample objects across target classes."""
    cfg = load_yaml(config_path)
    pilot_cfg = cfg.get("pilot", {})
    sample_size = int(pilot_cfg.get("audit_sample_size", 8))
    target_classes = pilot_cfg.get("target_classes", {})
    reports_dir = resolve_path(cfg.get("paths", {}).get("reports_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)

    client = FinkClient(config_path)

    # 1. Fetch schema for /api/v1/objects
    schema = client.get_schema("/api/v1/objects", cache_name="audit_schema_objects.json")

    # 2. Sample 2 objects per target class using /api/v1/latests
    sampled_ids: list[dict[str, str]] = []
    class_probe_results: dict[str, Any] = {}

    for group_name, group_info in target_classes.items():
        fink_classes = group_info.get("fink_classes", [])
        found_for_group = []
        for fc in fink_classes:
            try:
                rows = client.get_latests(fc, n=5, cache_name=f"audit_latests_{fc.replace(' ', '_').replace('*', 'star')}.json")
                class_probe_results[fc] = len(rows)
                for r in rows:
                    oid = r.get("i:objectId")
                    if oid and oid not in [x["objectId"] for x in sampled_ids]:
                        sampled_ids.append({
                            "objectId": oid,
                            "target_group": group_name,
                            "fink_query_class": fc,
                        })
                        found_for_group.append(oid)
                        if len(found_for_group) >= 2:
                            break
            except Exception as exc:
                class_probe_results[fc] = f"error: {exc}"
            if len(found_for_group) >= 2:
                break

    sampled_ids = sampled_ids[:sample_size]
    oids = [x["objectId"] for x in sampled_ids]

    # 3. Fetch full objects for sampled IDs
    obs_rows = client.get_objects(oids, withupperlim=False, cache_name="audit_sample_objects.json")

    # 4. Inspect actual field names, fid values, magnitudes/errors, and classifications
    all_keys = Counter()
    fid_counts = Counter()
    fink_class_counts = Counter()
    mag_non_null = 0
    magerr_non_null = 0
    obj_obs_counts = Counter()

    for row in obs_rows:
        for k in row.keys():
            all_keys[k] += 1
        fid_counts[row.get("i:fid")] += 1
        fink_class_counts[row.get("v:classification")] += 1
        if row.get("i:magpsf") is not None:
            mag_non_null += 1
        if row.get("i:sigmapsf") is not None:
            magerr_non_null += 1
        oid = row.get("i:objectId")
        if oid:
            obj_obs_counts[oid] += 1

    key_fields = [
        "i:objectId",
        "i:jd",
        "i:magpsf",
        "i:sigmapsf",
        "i:fid",
        "i:ra",
        "i:dec",
        "i:rb",
        "i:drb",
        "i:isdiffpos",
        "i:nbad",
        "v:classification",
        "d:cdsxmatch",
    ]
    present_key_fields = {k: all_keys.get(k, 0) for k in key_fields}

    audit_summary = {
        "schema_top_keys": list(schema.keys()) if isinstance(schema, dict) else [],
        "class_probe_results": class_probe_results,
        "sampled_objects": sampled_ids,
        "total_observations_fetched": len(obs_rows),
        "unique_objects_fetched": len(obj_obs_counts),
        "observations_per_object": dict(obj_obs_counts),
        "fid_distribution": {str(k): v for k, v in fid_counts.items()},
        "v_classification_distribution": {str(k): v for k, v in fink_class_counts.items()},
        "magpsf_non_null": mag_non_null,
        "sigmapsf_non_null": magerr_non_null,
        "present_key_fields": present_key_fields,
        "total_distinct_fields_observed": len(all_keys),
    }

    write_metadata_summary("fink_audit.json", audit_summary, cfg.get("paths", {}).get("metadata_dir", "data/metadata"))

    # 5. Write reports/fink_audit.md
    md_lines = [
        "# Fink ZTF API Live Audit Report",
        "",
        f"- **Base URL**: `{cfg['api']['base_url']}`",
        f"- **Sampled Objects**: {len(sampled_ids)} requested, {len(obj_obs_counts)} returned",
        f"- **Total Observations**: {len(obs_rows)}",
        f"- **Distinct Fields Observed**: {len(all_keys)}",
        "",
        "## 1. Schema Endpoint (`/api/v1/schema`)",
        f"- Top-level schema sections: `{audit_summary['schema_top_keys']}`",
        "",
        "## 2. Sampled Objects & Target Class Probe",
        "| Object ID | Target Group | Query Class | Observations |",
        "|---|---|---|---|",
    ]
    for item in sampled_ids:
        oid = item["objectId"]
        md_lines.append(
            f"| `{oid}` | {item['target_group']} | `{item['fink_query_class']}` | {obj_obs_counts.get(oid, 0)} |"
        )

    md_lines.extend([
        "",
        "## 3. Key Field Verification",
        "| Fink Field | Non-Missing / Present Count | Internal Mapping |",
        "|---|---|---|",
        f"| `i:objectId` | {present_key_fields['i:objectId']} | `objectId` |",
        f"| `i:jd` | {present_key_fields['i:jd']} | `mjd` (`jd - 2400000.5`) |",
        f"| `i:magpsf` | {mag_non_null} | `mag` |",
        f"| `i:sigmapsf` | {magerr_non_null} | `magerr` |",
        f"| `i:fid` | {present_key_fields['i:fid']} | `fid` (1=g, 2=r) |",
        f"| `i:ra` | {present_key_fields['i:ra']} | `ra` |",
        f"| `i:dec` | {present_key_fields['i:dec']} | `dec` |",
        f"| `v:classification` | {present_key_fields['v:classification']} | `class` |",
        f"| `i:rb` / `i:drb` / `i:nbad` | {present_key_fields['i:rb']} / {present_key_fields['i:drb']} / {present_key_fields['i:nbad']} | `quality_flags` |",
        "",
        "## 4. Filter IDs (`i:fid`) & Classifications (`v:classification`)",
        f"- **Filter IDs**: `{audit_summary['fid_distribution']}` (1 = ZTF-g, 2 = ZTF-r)",
        f"- **Observed `v:classification` values**: `{audit_summary['v_classification_distribution']}`",
        "",
        "## 5. Class Probe Counts (`/api/v1/latests`, n=5)",
        f"```json\n{json.dumps(class_probe_results, indent=2)}\n```",
    ])

    audit_md_path = reports_dir / "fink_audit.md"
    audit_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return audit_summary


if __name__ == "__main__":
    summary = run_live_audit()
    print(json.dumps(summary, indent=2))
