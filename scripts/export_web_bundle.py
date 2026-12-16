"""Export compact binary LightGBM models, metadata, presets, and parity fixtures for andrew.fan."""

from __future__ import annotations

import gzip
import json
import struct
from datetime import date
from functools import partial
from pathlib import Path
from urllib.request import Request, urlopen

import lightgbm as lgb
import numpy as np
import polars as pl

from attempt_lab.analysis.meet_case_study import load_case, load_reference
from attempt_lab.config import LIFTS, PROCESSED_DIR, ROOT_DIR
from attempt_lab.eval.attempt_backtest import ATTEMPT_KEYS
from attempt_lab.eval.planner import prior_load_menu
from attempt_lab.eval.strength import REPORT_FILENAME as STRENGTH_V1_REPORT
from attempt_lab.eval.strength_v2 import V2_MODEL_FILENAME, V2_PRIOR_FILENAME
from attempt_lab.models.smooth_response import SPLINE_WIDTH
from attempt_lab.planning.correction import load_smooth_blend_scorer, predict_anchored_smooth
from attempt_lab.planning.lift import Objective, build_lift_tree
from attempt_lab.planning.lightgbm import score_lift_decisions
from attempt_lab.planning.loads import RecordEligibility, RecordRule

WEB_ROOT = ROOT_DIR.parent / "personal-website"
OUT_PUBLIC = WEB_ROOT / "public" / "attempt-lab"
OUT_PRESETS = WEB_ROOT / "app" / "attempt-lab" / "presets.json"
PARITY_FIXTURE = ROOT_DIR / ".local" / "web_parity_fixture.json"

PRESET_SLUGS = [
    ("qimingfan", "Qiming Fan"),
    ("williamball2", "William Ball"),
    ("austinperkins1", "Austin Perkins"),
]

COLD_START_MEANS = {
    "F": {"squat": 101.05913, "bench": 56.451391, "deadlift": 123.861599},
    "M": {"squat": 175.605362, "bench": 117.893875, "deadlift": 206.405346},
    "Mx": {"squat": 151.846832, "bench": 98.236482, "deadlift": 179.994304},
}


def _pack_booster(model_str: str, objective_code: int) -> tuple[bytes, dict]:
    booster = lgb.Booster(model_str=model_str)
    dump = booster.dump_model()
    tree_infos = dump["tree_info"]

    tree_node_offset: list[int] = []
    tree_leaf_offset: list[int] = []
    tree_root: list[int] = []
    thresholds: list[float] = []
    cat_masks: list[tuple[int, int]] = []
    leaf_values: list[float] = []
    left_child: list[int] = []
    right_child: list[int] = []
    split_feature: list[int] = []
    flags: list[int] = []

    for info in tree_infos:
        node_base = len(thresholds)
        leaf_base = len(leaf_values)
        tree_node_offset.append(node_base)
        tree_leaf_offset.append(leaf_base)

        def visit(node: dict) -> int:
            if "leaf_index" in node:
                local_leaf = len(leaf_values) - leaf_base
                leaf_values.append(float(node["leaf_value"]))
                return ~local_leaf

            local_idx = len(thresholds) - node_base
            thresholds.append(0.0)
            left_child.append(0)
            right_child.append(0)
            feat_idx = int(node["split_feature"])
            assert 0 <= feat_idx < 256
            split_feature.append(feat_idx)

            is_cat = node["decision_type"] == "=="
            default_left = bool(node.get("default_left", False))
            missing_nan = node.get("missing_type") == "NaN"
            flag = (1 if is_cat else 0) | (2 if default_left else 0) | (4 if missing_nan else 0)
            flags.append(flag)

            if is_cat:
                lo, hi = 0, 0
                for raw_c in str(node["threshold"]).split("||"):
                    c = int(raw_c)
                    if c < 0 or c >= 64:
                        raise ValueError(f"Category index {c} exceeds 64-bit mask capacity")
                    if c < 32:
                        lo |= 1 << c
                    else:
                        hi |= 1 << (c - 32)
                cat_idx = len(cat_masks)
                cat_masks.append((lo, hi))
                thresholds[node_base + local_idx] = float(cat_idx)
            else:
                thresholds[node_base + local_idx] = float(node["threshold"])

            left_ref = visit(node["left_child"])
            right_ref = visit(node["right_child"])
            left_child[node_base + local_idx] = left_ref
            right_child[node_base + local_idx] = right_ref
            return local_idx

        root_ref = visit(info["tree_structure"])
        tree_root.append(root_ref)

    num_trees = len(tree_infos)
    num_nodes = len(thresholds)
    num_leaves = len(leaf_values)
    num_cat_masks = len(cat_masks)

    buf = bytearray()
    buf.extend(np.asarray(thresholds, dtype="<f8").tobytes())
    buf.extend(np.asarray(tree_node_offset, dtype="<i4").tobytes())
    buf.extend(np.asarray(tree_leaf_offset, dtype="<i4").tobytes())
    buf.extend(np.asarray(tree_root, dtype="<i4").tobytes())
    if num_cat_masks:
        flat_masks = np.asarray([x for pair in cat_masks for x in pair], dtype="<u4")
        buf.extend(flat_masks.tobytes())
    buf.extend(np.asarray(leaf_values, dtype="<f4").tobytes())
    buf.extend(np.asarray(left_child, dtype="<i2").tobytes())
    buf.extend(np.asarray(right_child, dtype="<i2").tobytes())
    buf.extend(np.asarray(split_feature, dtype="u1").tobytes())
    buf.extend(np.asarray(flags, dtype="u1").tobytes())
    while len(buf) % 8 != 0:
        buf.append(0)

    header = {
        "numTrees": num_trees,
        "numNodes": num_nodes,
        "numLeaves": num_leaves,
        "numCatMasks": num_cat_masks,
        "objectiveCode": objective_code,
        "features": booster.feature_name(),
    }
    return bytes(buf), header


def _build_model_bundle() -> tuple[bytes, dict]:
    s1_raw = json.loads((PROCESSED_DIR / V2_MODEL_FILENAME).read_text(encoding="utf-8"))
    s1_model = s1_raw["model"]
    s1_eval = json.loads((PROCESSED_DIR / STRENGTH_V1_REPORT).read_text(encoding="utf-8"))
    s2_raw = json.loads((PROCESSED_DIR / "attempt_effort_models.json").read_text(encoding="utf-8"))
    s2_model = s2_raw["models"]["strength_relative_attempts"]
    alt_raw = json.loads(
        (PROCESSED_DIR / "model_alternatives_models.json").read_text(encoding="utf-8")
    )
    sp_model = alt_raw["models"]["monotone_spline"]

    # Objectives: 0 = regression/identity, 1 = gamma (exp), 2 = binary (sigmoid), 3 = raw_score
    specs = [
        ("stage1_mean", s1_model["mean_booster"], 0),
        ("stage1_var", s1_model["var_booster"], 1),
        ("stage2", s2_model["booster"], 2),
        ("spline_state", sp_model["state_booster"], 3),
    ]
    sections: list[bytes] = []
    meta_boosters: dict[str, dict] = {}
    dir_entries: list[tuple[int, int, int, int, int, int]] = []

    header_size = 16 + len(specs) * 24
    offset = header_size
    for name, model_str, obj_code in specs:
        sec_bytes, info = _pack_booster(model_str, obj_code)
        dir_entries.append(
            (
                offset,
                info["numTrees"],
                info["numNodes"],
                info["numLeaves"],
                info["numCatMasks"],
                info["objectiveCode"],
            )
        )
        meta_boosters[name] = info
        sections.append(sec_bytes)
        offset += len(sec_bytes)

    bin_buf = bytearray()
    bin_buf.extend(struct.pack("<4sIII", b"ATLB", 1, len(specs), 0))
    for entry in dir_entries:
        bin_buf.extend(struct.pack("<6I", *entry))
    for sec in sections:
        bin_buf.extend(sec)

    slot_cal = {
        f"{entry['lift']}:{entry['attempt_num']}": {
            "scores": entry["score_knots"],
            "probs": entry["calibrated_probabilities"],
        }
        for entry in s2_model["slot_calibration"]
    }

    meta = {
        "version": 1,
        "boosters": ["stage1_mean", "stage1_var", "stage2", "spline_state"],
        "featureNames": {name: info["features"] for name, info in meta_boosters.items()},
        "coldStartMeans": COLD_START_MEANS,
        "stage1": {
            "scaleTau": float(s1_model["scale_tau"]),
            "federationVocab": s1_model["federation_vocab"],
            "heavierBwExponents": s1_eval["bodyweight"]["directional_exponents"]["heavier"],
            "bwRatioRange": s1_eval["bodyweight"]["ratio_range"],
        },
        "stage2": {
            "federationVocab": s2_model["federation_vocab"],
            "pooledCalibration": {
                "scores": s2_model["score_knots"],
                "probs": s2_model["calibrated_probabilities"],
            },
            "slotCalibration": slot_cal,
        },
        "smooth": {
            "federationVocab": sp_model["federation_vocab"],
            "knots": sp_model.get("knots", []),
            "splineWidth": float(SPLINE_WIDTH),
            "groupCurves": sp_model["group_curves"],
            "calibration": sp_model["calibration"],
            "smoothAlpha": 0.02,
        },
    }
    return bytes(bin_buf), meta


def _fetch_presets() -> dict[str, dict]:
    presets: dict[str, dict] = {}
    for slug, label in PRESET_SLUGS:
        url = f"https://www.openpowerlifting.org/api/liftercsv/{slug}"
        req = Request(url, headers={"User-Agent": "AttemptLabExporter/1.0 (+https://andrew.fan)"})
        with urlopen(req, timeout=20) as resp:
            csv_text = resp.read().decode("utf-8-sig")
        presets[slug] = {"slug": slug, "label": label, "csv": csv_text}
    return presets


def _build_parity_fixture(presets: dict[str, dict]) -> dict:
    _, _, _, base_model = load_reference(PROCESSED_DIR)
    scorer = load_smooth_blend_scorer(PROCESSED_DIR, base_model, smooth_alpha=0.02)
    v2_priors = pl.scan_parquet(PROCESSED_DIR / V2_PRIOR_FILENAME)

    cases = [
        ("qimingfan", "Qiming Fan", "Nationals", "2026-03-14", 737.5, 315.0),
        ("williamball2", "William Ball #2", "World Classic Powerlifting Championships", "2026-06-13", 927.5, 370.0),
    ]
    from attempt_lab.config import MEETS_PARQUET

    meets_tbl = pl.scan_parquet(PROCESSED_DIR / MEETS_PARQUET.name)
    out_cases = []
    for slug, name, meet_name, meet_date_str, target_total, rec_dl in cases:
        meet_date = date.fromisoformat(meet_date_str)
        metadata, states, _ = load_case(name, PROCESSED_DIR, meet_date)
        eid = int(metadata["meet"]["entry_id"])
        meet_row = meets_tbl.filter(pl.col("meet_entry_id") == eid).collect().row(0, named=True)
        prior_rows = (
            v2_priors.filter(pl.col("meet_entry_id") == eid).sort("lift").collect().to_dicts()
        )
        stage1 = {
            r["lift"]: {"mean_kg": float(r["v2_mean_kg"]), "sd_kg": float(r["v2_sd_kg"])}
            for r in prior_rows
        }

        # Pre-meet + live-state sweeps for squat a1, deadlift a1, deadlift a3 (2.5 kg and 0.5 kg)
        sweeps = {}
        for lift_name, slot in (("squat", 1), ("bench", 2), ("deadlift", 1), ("deadlift", 3)):
            row = states.filter((pl.col("lift") == lift_name) & (pl.col("attempt_num") == slot))
            s = row.row(0, named=True)
            center = round(float(s["weight_kg"]) / 2.5) * 2.5
            weights_25 = np.arange(center - 15.0, center + 15.01, 2.5).tolist()
            min_legal = (
                float(s["prev_weight_kg"]) + (2.5 if s["prev_made"] == 1 else 0.0)
                if slot > 1 and s["prev_weight_kg"] is not None
                else 25.0
            )
            weights_25 = [w for w in weights_25 if w >= min_legal - 1e-9]
            probs_25 = predict_anchored_smooth(row, weights_25, scorer).tolist()
            sweeps[f"{lift_name}:a{slot}:grid"] = {
                "weights_kg": weights_25,
                "probs": probs_25,
                "prev_weight_kg": s["prev_weight_kg"],
                "prev_made": s["prev_made"],
                "opener_weight_kg": s["opener_weight_kg"],
                "opener_made": s["opener_made"],
            }
            if lift_name == "deadlift" and slot == 3:
                w_05 = np.arange(center - 7.5, center + 7.51, 0.5).tolist()
                w_05 = [w for w in w_05 if w >= float(s["prev_weight_kg"]) + 0.5 - 1e-9]
                p_05 = predict_anchored_smooth(row, w_05, scorer).tolist()
                sweeps["deadlift:a3:chip05"] = {"weights_kg": w_05, "probs": p_05}

        # Stage 3 DP checks on deadlift (both expected total & target) and squat (expected total)
        from attempt_lab.planning.lightgbm import decision_frame

        def _score_pchip_decisions(ctx_row, decisions):
            if not decisions:
                return np.empty(0)
            out = np.empty(len(decisions), dtype=np.float64)
            # Group by model feature equivalence class (slot, prev, opener) so LightGBM runs once per unique state!
            groups = {}
            for idx_d, dec in enumerate(decisions):
                h = dec.history
                skey = (
                    len(h),
                    h[-1] if h else None,
                    h[0] if len(h) == 2 else None,
                )
                groups.setdefault(skey, []).append((idx_d, dec))
            for items in groups.values():
                rep_dec = items[0][1]
                row_slice = decision_frame(ctx_row, [rep_dec])
                unique_ws = sorted({dec.weight_kg for _, dec in items})
                ps = predict_anchored_smooth(row_slice, unique_ws, scorer)
                pmap = dict(zip(unique_ws, ps.tolist(), strict=True))
                for orig_i, dec in items:
                    out[orig_i] = pmap[dec.weight_kg]
            return out

        dp_checks = {}
        for lift_name in LIFTS:
            ctx = states.filter((pl.col("lift") == lift_name) & (pl.col("attempt_num") == 1))
            rec = (
                RecordRule(RecordEligibility.ELIGIBLE, rec_dl)
                if lift_name == "deadlift"
                else RecordRule()
            )
            menu = prior_load_menu(ctx, rec)
            tree = build_lift_tree(menu, partial(_score_pchip_decisions, ctx))
            cap_col = {"squat": "Best3SquatKg", "bench": "Best3BenchKg", "deadlift": "Best3DeadliftKg"}
            other_banked = sum(
                float(meet_row[cap_col[l]] or 0.0)
                for l in LIFTS
                if l != lift_name and LIFTS.index(l) < LIFTS.index(lift_name)
            )
            dp_res = []
            for pen in (0.0, 250.0, 1000.0):
                plan = tree.solve(Objective(other_banked, pen))
                dp_res.append(
                    {
                        "penalty_kg": pen,
                        "opener_kg": plan.chosen.weight_kg,
                        "opener_prob": plan.chosen.make_probability,
                        "expected_total_kg": plan.chosen.value.expected_total_kg,
                        "bombout_prob": plan.chosen.value.bombout_probability,
                    }
                )
            if lift_name == "deadlift":
                tplan = tree.solve(Objective(other_banked, target_total_kg=target_total))
                dp_checks["deadlift_target"] = {
                    "target_total_kg": target_total,
                    "banked_other_kg": other_banked,
                    "opener_kg": tplan.chosen.weight_kg,
                    "target_prob": tplan.chosen.value.target_probability,
                    "expected_total_kg": tplan.chosen.value.expected_total_kg,
                }
            dp_checks[lift_name] = {
                "low_kg": menu.low_kg,
                "high_kg": menu.high_kg,
                "banked_other_kg": other_banked,
                "penalties": dp_res,
            }

        # Completed lifts & attempts observed in this meet (to recreate the exact state)
        out_cases.append(
            {
                "slug": slug,
                "name": name,
                "meet_name": meet_name,
                "meet_date": meet_date_str,
                "meet_context": {
                    "date": meet_date_str,
                    "bodyweight_kg": float(meet_row["BodyweightKg"]),
                    "sex": meet_row["Sex"],
                    "age": float(meet_row["Age"]) if meet_row["Age"] is not None else None,
                    "federation": meet_row["Federation"],
                    "parent_federation": meet_row["ParentFederation"],
                },
                "completed_lifts": {
                    "squat_best_kg": float(meet_row["Best3SquatKg"]),
                    "squat_makes_count": sum(
                        1
                        for s_i in (1, 2, 3)
                        if (meet_row[f"Squat{s_i}Kg"] or 0) > 0
                    ),
                    "bench_best_kg": float(meet_row["Best3BenchKg"]),
                    "bench_makes_count": sum(
                        1
                        for b_i in (1, 2, 3)
                        if (meet_row[f"Bench{b_i}Kg"] or 0) > 0
                    ),
                },
                "attempts": {
                    l: [
                        {
                            "weight_kg": abs(float(meet_row[f"{l.title()}{k}Kg"])),
                            "made": float(meet_row[f"{l.title()}{k}Kg"]) > 0,
                        }
                        for k in (1, 2, 3)
                        if meet_row[f"{l.title()}{k}Kg"] not in (None, 0.0)
                    ]
                    for l in LIFTS
                },
                "csv": presets[slug]["csv"],
                "stage1": stage1,
                "sweeps": sweeps,
                "dp": dp_checks,
            }
        )

    return {"cases": out_cases}


def main() -> None:
    bin_bytes, meta = _build_model_bundle()
    OUT_PUBLIC.mkdir(parents=True, exist_ok=True)
    model_bin_path = OUT_PUBLIC / "model.bin"
    meta_path = OUT_PUBLIC / "model-meta.json"
    model_bin_path.write_bytes(bin_bytes)
    meta_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")

    gz_bin = len(gzip.compress(bin_bytes, compresslevel=9))
    gz_meta = len(gzip.compress(meta_path.read_bytes(), compresslevel=9))
    print(
        f"Wrote {model_bin_path}: {len(bin_bytes)/1024:.1f} KB raw ({gz_bin/1024:.1f} KB gz)\n"
        f"Wrote {meta_path}: {meta_path.stat().st_size/1024:.1f} KB raw ({gz_meta/1024:.1f} KB gz)"
    )

    presets = _fetch_presets()
    OUT_PRESETS.parent.mkdir(parents=True, exist_ok=True)
    OUT_PRESETS.write_text(json.dumps(presets, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PRESETS} ({OUT_PRESETS.stat().st_size/1024:.1f} KB)")

    fixture = _build_parity_fixture(presets)
    PARITY_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    PARITY_FIXTURE.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(f"Wrote parity fixture -> {PARITY_FIXTURE}")


if __name__ == "__main__":
    main()
