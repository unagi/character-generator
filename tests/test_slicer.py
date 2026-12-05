"""Tests for slicer.py (connected-component sheet slicing, drop filtering, contact sheet)."""

from __future__ import annotations

from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from charframe.slicer import slice_sheet_to_dataset


def test_slice_sheet_handles_overhanging_weapon_and_drop(tmp_path: Path) -> None:
    """Connected-component slicing keeps overhanging parts attached and drops specified cells."""
    # Create synthetic 2x2 white-background sheet (200x200)
    sheet = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    # Cell 1 (top-left): box centered at (50, 50)
    draw.rectangle([25, 25, 75, 75], fill=(100, 160, 100), outline=(30, 20, 15), width=3)
    # Cell 2 (top-right): box centered at (150, 50) with a blade overhanging slightly past x=100 into cell 1
    draw.rectangle([125, 25, 175, 75], fill=(160, 80, 80), outline=(30, 20, 15), width=3)
    draw.rectangle([92, 46, 126, 54], fill=(190, 190, 200), outline=(30, 20, 15), width=2)
    # Cell 3 (bottom-left): box centered at (50, 150)
    draw.rectangle([25, 125, 75, 175], fill=(80, 100, 160), outline=(30, 20, 15), width=3)
    # Cell 4 (bottom-right): box centered at (150, 150) -> will be dropped
    draw.rectangle([125, 125, 175, 175], fill=(160, 160, 80), outline=(30, 20, 15), width=3)

    sheet_path = tmp_path / "sheet.png"
    sheet.save(sheet_path)

    char_cfg = {
        "character_id": "test_char",
        "trigger_word": "test_char",
        "base_description": "2D chibi sprite, white background",
        "train_resolution": 128,
        "sheets": {
            "demo": {
                "rows": 2,
                "cols": 2,
                "cells": [
                    {"name": "cell_01", "caption": "front"},
                    {"name": "cell_02", "caption": "slash"},
                    {"name": "cell_03", "caption": "back"},
                    {"name": "cell_04", "caption": "bad_cell"},
                ],
            }
        },
    }
    cfg_path = tmp_path / "char.yaml"
    cfg_path.write_text(yaml.safe_dump(char_cfg), encoding="utf-8")

    out_dir = tmp_path / "dataset"
    saved = slice_sheet_to_dataset(
        sheet_path=sheet_path,
        char_config_path=cfg_path,
        sheet_key="demo",
        output_dir=out_dir,
        drop_indices={4},
    )

    assert len(saved) == 3
    assert (out_dir / "cell_01.png").exists()
    assert (out_dir / "cell_02.png").exists()
    assert (out_dir / "cell_03.png").exists()
    assert not (out_dir / "cell_04.png").exists()
    assert (out_dir / "_contact_demo.png").exists()

    # Verify caption content
    cap = (out_dir / "cell_02.txt").read_text(encoding="utf-8")
    assert "test_char" in cap
    assert "slash" in cap

    # Verify output resolution matches train_resolution
    with Image.open(out_dir / "cell_02.png") as im:
        assert im.size == (128, 128)
