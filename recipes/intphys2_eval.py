"""IntPhys 2 benchmark adapter & leaderboard JSONL generator for Hybrid JEPA Core."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from jepa_core.live_qa.media_analyzer import analyze_media

SPLITS = ("Debug", "Main", "HeldOut")
_VIOL_LAWS = {"VIABILITY_BARRIER", "DYNAMICS_SURPRISE", "ENERGY_DRIFT"}


def predict_intphys2_video(
    video_path: str, backbone: str = "visual_conv", offline: bool = True,
    device: str = "cpu", max_frames: int = 32, sev_threshold: float = 0.25,
) -> dict[str, Any]:
    """Classify one IntPhys 2 video as possible (1) or impossible (0) via analyze_media."""
    res = analyze_media([video_path], backbone=backbone, offline=offline, prefer_device=device, max_frames=max_frames)  # noqa: E501
    telem = dict(res.get("physics_telemetry") or {})
    law, sev = str(telem.get("violated_law", "NONE")), float(telem.get("severity", 0.0))
    anoms = [int(i) for i in (res.get("anomaly_frames") or [])]
    cam_shift, _ = bool(res.get("uniform_camera_shift", False)), float(res.get("rollout_drift", 0.0))  # noqa: E501
    ans = 1 if (cam_shift and law == "NONE") else (0 if ((law in _VIOL_LAWS or len(anoms) > 0) and sev >= sev_threshold) else 1)  # noqa: E501
    return {"model_answer": ans, "violated_law": law, "severity": sev, "anomaly_frames": anoms}

def _parse_label(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return int(raw)
    s = str(raw).strip().lower()
    if s in ("0", "false", "no") or "impossible" in s:
        return 0
    return 1 if (s in ("1", "true", "yes") or "possible" in s) else None
def _resolve_video(data_dir: Path, split: str, row_id: str, rel: str | None) -> Path | None:
    cands: list[Path] = []
    if rel:
        p = Path(rel)
        cands.extend([p] if p.is_absolute() else [data_dir / split / p, data_dir / p, data_dir / split / "Videos" / p.name, data_dir / "Videos" / p.name, data_dir / "videos" / p.name])  # noqa: E501
    cands.extend(b / f"{row_id}.mp4" for b in (data_dir / split, data_dir / split / "Videos", data_dir / split / "videos", data_dir / "Videos", data_dir / "videos", data_dir))  # noqa: E501
    return next((c for c in cands if c.is_file()), None)

def _load_meta_rows(meta_path: Path) -> list[dict[str, Any]]:
    suf = meta_path.suffix.lower()
    if suf == ".csv":
        with meta_path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if suf == ".jsonl":
        return [json.loads(ln) for ln in meta_path.read_text("utf-8").splitlines() if ln.strip()]
    obj = json.loads(meta_path.read_text("utf-8"))
    rows = obj if isinstance(obj, list) else (obj.get("data") or obj.get("rows") or [])
    return [dict(r) for r in rows if isinstance(r, dict)]
def _scan_intphys2_items(data_dir: Path, split: str) -> list[tuple[str, Path, int | None]]:
    s_dir = data_dir / split
    cands = [s_dir / "metadata.csv", s_dir / "metadata.jsonl", data_dir / f"{split}.csv", data_dir / f"{split}.jsonl", data_dir / f"{split}.json", data_dir / "metadata.csv", data_dir / "metadata.jsonl"]  # noqa: E501
    if s_dir.is_dir():
        cands.extend(sorted(s_dir.glob("*.json")))
    meta_file = next((p for p in cands if p.is_file()), None)
    items: list[tuple[str, Path, int | None]] = []
    if meta_file is not None:
        for row in _load_meta_rows(meta_file):
            rs = row.get("split") or row.get("task")
            if rs is not None and str(rs).strip().lower() != split.lower():
                continue
            rel = next((str(row[k]) for k in ("video_path", "video", "file_name", "filename", "path") if row.get(k)), None)  # noqa: E501
            rid = str(row.get("row_id") or row.get("id") or row.get("name") or (Path(rel).stem if rel else "")).strip()  # noqa: E501
            vpath = _resolve_video(data_dir, split, rid, rel) if rid else None
            if vpath is not None:
                lbl = next((_parse_label(row.get(k)) for k in ("is_possible", "label", "possible", "type") if k in row), None)  # noqa: E501
                items.append((rid or vpath.stem, vpath, lbl))
    if items:
        return items
    for base in (s_dir, s_dir / "Videos", s_dir / "videos", data_dir / "Videos", data_dir / "videos"):  # noqa: E501
        if base.is_dir() and (vids := sorted(base.glob("*.mp4"))):
            return [(v.stem, v, None) for v in vids]
    raise FileNotFoundError(f"No IntPhys 2 videos found for split='{split}' under {data_dir}")


def evaluate_intphys2_split(
    data_dir: str | Path, split: str, output_path: str | Path,
    summary_json: str | Path | None = None, backbone: str = "visual_conv",
    offline: bool = True, device: str = "cpu", max_frames: int = 32,
    sev_threshold: float = 0.25, limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate an IntPhys 2 split, write leaderboard JSONL, and report optional accuracy."""
    if split not in SPLITS:
        raise ValueError(f"INVALID_ARG:split:{split}")
    t0, items = time.perf_counter(), _scan_intphys2_items(Path(data_dir), split)
    items = items[: max(0, int(limit))] if limit is not None else items
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tot = cor = p_tot = p_cor = i_tot = i_cor = 0
    with out_p.open("w", encoding="utf-8") as wf:
        for row_id, vpath, gt in items:
            ans = int(predict_intphys2_video(str(vpath), backbone, offline, device, max_frames, sev_threshold)["model_answer"])  # noqa: E501
            wf.write(json.dumps({"data_name": "intphys2", "task": split, "row_id": row_id, "model_answer": ans}) + "\n")  # noqa: E501
            if gt is not None:
                tot, cor = tot + 1, cor + int(ans == gt)
                p_tot, p_cor = (p_tot + 1, p_cor + int(ans == 1)) if gt == 1 else (p_tot, p_cor)
                i_tot, i_cor = (i_tot + 1, i_cor + int(ans == 0)) if gt == 0 else (i_tot, i_cor)
    summary: dict[str, Any] = {
        "data_name": "intphys2", "task": split, "total": len(items), "labeled": tot,
        "accuracy": (cor / tot) if tot else None, "possible_accuracy": (p_cor / p_tot) if p_tot else None,  # noqa: E501
        "impossible_accuracy": (i_cor / i_tot) if i_tot else None,
        "elapsed_sec": round(time.perf_counter() - t0, 3), "output": str(out_p),
    }
    if summary_json is not None:
        sp = Path(summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m recipes.intphys2_eval")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", choices=SPLITS, default="HeldOut")
    p.add_argument("--output", required=True)
    p.add_argument("--summary-json", default=None)
    p.add_argument("--backbone", choices=("visual_conv", "auto", "dinov2"), default="visual_conv")
    p.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-frames", type=int, default=32)
    p.add_argument("--sev-threshold", type=float, default=0.25)
    p.add_argument("--limit", type=int, default=None)
    ns = p.parse_args(argv)
    print(json.dumps(evaluate_intphys2_split(ns.data_dir, ns.split, ns.output, ns.summary_json, ns.backbone, ns.offline, ns.device, ns.max_frames, ns.sev_threshold, ns.limit), indent=2))  # noqa: E501

if __name__ == "__main__":
    main()
