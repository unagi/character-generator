"""packer.py の単体テスト（スプライトシート結合・JSON・HTML プレビュー出力）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from charframe.packer import pack_spritesheet


def test_pack_spritesheet_outputs_png_json_html(tmp_path: Path) -> None:
    """アニメーションごとのフレーム群から PNG・JSON・HTML プレビューが正しく生成されることを検証する。"""
    f1 = tmp_path / "f1.png"
    f2 = tmp_path / "f2.png"
    Image.new("RGBA", (120, 120), (255, 0, 0, 255)).save(f1)
    Image.new("RGBA", (120, 120), (0, 255, 0, 255)).save(f2)

    png, js, html = pack_spritesheet(
        animations={"idle": {"fps": 4, "frames": [f1, f2]}},
        output_dir=tmp_path / "out",
        sheet_name="hero_120px",
        frame_size=120,
    )
    assert png.exists() and js.exists() and html.exists()

    with Image.open(png) as sheet:
        assert sheet.size == (240, 120)

    meta = json.loads(js.read_text(encoding="utf-8"))
    assert meta["frame_size"] == 120
    assert meta["animations"]["idle"]["frame_count"] == 2
    assert meta["pivot"] == {"x": 0.5, "y": 0.95}
    assert "hero_120px.png" in html.read_text(encoding="utf-8")


def test_pack_spritesheet_raises_when_no_frames(tmp_path: Path) -> None:
    """有効なフレームが 1 枚も渡されなかった場合に `ValueError` が送出されることを検証する。"""
    with pytest.raises(ValueError, match="No frames provided"):
        pack_spritesheet(
            animations={"empty": {"fps": 8, "frames": []}},
            output_dir=tmp_path / "out",
        )


def test_pack_spritesheet_resizes_mismatched_frame_size(tmp_path: Path) -> None:
    """`frame_size` と異なるサイズの画像が渡された場合でも自動リサイズして結合されることを検証する。"""
    small_frame = tmp_path / "small.png"
    Image.new("RGBA", (64, 64), (0, 128, 255, 255)).save(small_frame)

    png, js, _ = pack_spritesheet(
        animations={"walk": {"fps": 6, "frames": [small_frame]}},
        output_dir=tmp_path / "out",
        sheet_name="resized",
        frame_size=120,
    )
    with Image.open(png) as sheet:
        assert sheet.size == (120, 120)
    meta = json.loads(js.read_text(encoding="utf-8"))
    assert meta["animations"]["walk"]["frames"][0]["w"] == 120
    assert meta["animations"]["walk"]["frames"][0]["h"] == 120
