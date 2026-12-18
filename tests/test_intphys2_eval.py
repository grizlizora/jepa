"""Deterministic air-gapped tests for the IntPhys 2 benchmark adapter (zero mocks)."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from recipes.intphys2_eval import evaluate_intphys2_split, main, predict_intphys2_video


def _write_synthetic_mp4(path: Path, abrupt_jump: bool, num_frames: int = 8) -> None:
    ff = shutil.which("ffmpeg")
    assert ff is not None, "ffmpeg is required to encode synthetic .mp4 test fixtures"
    h, w = 64, 64
    raw = bytearray()
    for t in range(num_frames):
        frame = torch.full((h, w, 3), 24, dtype=torch.uint8)
        cx = 12 + t * 4
        cy = 32
        if abrupt_jump and t == 5:
            frame[:, :, 0] = 235
            frame[:, :, 1] = 20
            cx, cy = 50, 12
        frame[max(0, cy - 5) : min(h, cy + 5), max(0, cx - 5) : min(w, cx + 5), 1] = 220
        raw.extend(bytes(frame.contiguous().numpy().tobytes()))
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", "8", "-i", "-",
        "-c:v", "mpeg4", "-q:v", "2", str(path),
    ]
    subprocess.run(cmd, input=bytes(raw), check=True)


def test_intphys2_debug_metadata_jsonl_and_accuracy(tmp_path: Path) -> None:
    """Labeled Debug split writes exact leaderboard JSONL, computes accuracy & summary JSON."""
    data_dir = tmp_path / "intphys2"
    v_pos = data_dir / "Debug" / "clip_pos.mp4"
    v_imp = data_dir / "Debug" / "clip_imp.mp4"
    _write_synthetic_mp4(v_pos, abrupt_jump=False)
    _write_synthetic_mp4(v_imp, abrupt_jump=True)

    meta_csv = data_dir / "Debug" / "metadata.csv"
    with meta_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "video_path", "is_possible"])
        w.writeheader()
        w.writerow({"row_id": "clip_pos", "video_path": "clip_pos.mp4", "is_possible": 1})
        w.writerow({"row_id": "clip_imp", "video_path": "clip_imp.mp4", "is_possible": 0})

    p_pos = predict_intphys2_video(str(v_pos), backbone="visual_conv", offline=True, max_frames=8)
    assert p_pos["model_answer"] in (0, 1) and isinstance(p_pos["severity"], float)

    out_jsonl = tmp_path / "out" / "debug_sub.jsonl"
    sum_json = tmp_path / "out" / "debug_summary.json"
    summary = evaluate_intphys2_split(
        data_dir=data_dir, split="Debug", output_path=out_jsonl, summary_json=sum_json,
        backbone="visual_conv", offline=True, device="cpu", max_frames=8,
    )
    rows = [json.loads(ln) for ln in out_jsonl.read_text("utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    for row in rows:
        assert set(row.keys()) == {"data_name", "task", "row_id", "model_answer"}
        assert row["data_name"] == "intphys2"
        assert row["task"] == "Debug"
        assert row["model_answer"] in (0, 1)
    assert summary["total"] == 2 and summary["labeled"] == 2
    assert 0.0 <= float(summary["accuracy"]) <= 1.0
    assert 0.0 <= float(summary["possible_accuracy"]) <= 1.0
    assert 0.0 <= float(summary["impossible_accuracy"]) <= 1.0
    assert json.loads(sum_json.read_text("utf-8"))["total"] == 2

    # --limit restricts evaluated rows cleanly
    lim_jsonl = tmp_path / "out" / "debug_lim.jsonl"
    lim_sum = evaluate_intphys2_split(
        data_dir=data_dir, split="Debug", output_path=lim_jsonl,
        backbone="visual_conv", offline=True, max_frames=8, limit=1,
    )
    assert lim_sum["total"] == 1 and len(lim_jsonl.read_text("utf-8").splitlines()) == 1


def test_intphys2_heldout_unlabeled_cli_and_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Unlabeled HeldOut split runs via CLI without GT labels; invalid split fails closed."""
    data_dir = tmp_path / "intphys2"
    _write_synthetic_mp4(data_dir / "HeldOut" / "videos" / "ho_001.mp4", abrupt_jump=False)
    _write_synthetic_mp4(data_dir / "HeldOut" / "videos" / "ho_002.mp4", abrupt_jump=True)

    out_jsonl = tmp_path / "heldout_submission.jsonl"
    main([
        "--data-dir", str(data_dir), "--split", "HeldOut",
        "--output", str(out_jsonl), "--backbone", "visual_conv",
        "--offline", "--max-frames", "8",
    ])
    printed = json.loads(capsys.readouterr().out)
    assert printed["task"] == "HeldOut" and printed["total"] == 2 and printed["labeled"] == 0
    assert printed["accuracy"] is None
    rows = [json.loads(ln) for ln in out_jsonl.read_text("utf-8").splitlines() if ln.strip()]
    assert [r["row_id"] for r in rows] == ["ho_001", "ho_002"]
    assert all(r["data_name"] == "intphys2" and r["task"] == "HeldOut" and r["model_answer"] in (0, 1) for r in rows)  # noqa: E501

    with pytest.raises(ValueError, match="INVALID_ARG:split"):
        evaluate_intphys2_split(data_dir, "BadSplit", out_jsonl)


def test_intphys2_hf_official_metadata_schema_and_videos_dir(tmp_path: Path) -> None:
    """Official HF IntPhys2 metadata.csv (name, file_name=Videos/..., type=1_Possible/2_Impossible)."""  # noqa: E501
    data_dir = tmp_path / "hf_intphys2"
    v_pos = data_dir / "Main" / "Videos" / "083861b1.mp4"
    v_imp = data_dir / "Main" / "Videos" / "56c044c7.mp4"
    _write_synthetic_mp4(v_pos, abrupt_jump=False)
    _write_synthetic_mp4(v_imp, abrupt_jump=True)

    cols = [
        "SceneIndex", "name", "file_name", "game_name", "condition",
        "env", "type", "occluder", "Difficulty", "Camera",
    ]
    with (data_dir / "Main" / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({
            "SceneIndex": 0, "name": "083861b1", "file_name": "Videos/083861b1.mp4",
            "game_name": "FixedJumpSolidity", "condition": "solidity", "env": "BasicLevel_0",
            "type": "1_Possible", "occluder": "None", "Difficulty": "Easy", "Camera": "Fixed",
        })
        w.writerow({
            "SceneIndex": 0, "name": "56c044c7", "file_name": "Videos/56c044c7.mp4",
            "game_name": "FixedJumpSolidity", "condition": "solidity", "env": "BasicLevel_0",
            "type": "2_Impossible", "occluder": "None", "Difficulty": "Easy", "Camera": "Fixed",
        })

    out_jsonl = tmp_path / "main_sub.jsonl"
    summary = evaluate_intphys2_split(
        data_dir=data_dir, split="Main", output_path=out_jsonl,
        backbone="visual_conv", offline=True, device="cpu", max_frames=8,
    )
    assert summary["total"] == 2 and summary["labeled"] == 2
    assert summary["accuracy"] is not None
    assert summary["possible_accuracy"] is not None
    assert summary["impossible_accuracy"] is not None
    rows = [json.loads(ln) for ln in out_jsonl.read_text("utf-8").splitlines() if ln.strip()]
    assert [r["row_id"] for r in rows] == ["083861b1", "56c044c7"]
    assert all(r["task"] == "Main" and r["model_answer"] in (0, 1) for r in rows)
