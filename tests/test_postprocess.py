"""postprocess.py の単体テスト（背景透過・デフリンジ・正規化・ファイル保存）。"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from charframe.postprocess import (
    normalize_sprite,
    process_frame_file,
    remove_background,
    remove_white_background,
)


def test_remove_white_background_preserves_interior_white() -> None:
    """外周の白背景だけが透過され、暗い輪郭の内側にある白い顔領域は不透明のまま保たれることを検証する。"""
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # 暗いアウトラインで囲まれた白い顔領域を描画
    draw.rectangle([16, 16, 48, 48], fill=(255, 255, 255), outline=(40, 25, 15), width=4)

    rgba = remove_white_background(img)
    arr = np.array(rgba)

    # 四隅（外周背景）は完全に透明になること
    assert arr[0, 0, 3] == 0
    assert arr[63, 63, 3] == 0
    # 輪郭内側の白い顔は不透明のまま残ること
    assert arr[32, 32, 3] == 255
    # 輪郭線も不透明のまま残ること
    assert arr[17, 17, 3] == 255


def test_remove_white_background_defringes_soft_edge() -> None:
    """白背景に隣接する薄グレー（アンチエイリアス境界）の 1px フチが半透明化・デフリンジされることを検証する。"""
    img = Image.new("RGB", (32, 32), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # ソフトバンド（232 - 28 = 204 以上 232 未満）に収まる薄グレーの外枠 + 濃い本体
    draw.rectangle([8, 8, 23, 23], fill=(218, 218, 218))
    draw.rectangle([10, 10, 21, 21], fill=(40, 25, 15))

    rgba = remove_white_background(img, white_threshold=232, chroma_threshold=26, soft_band=28)
    arr = np.array(rgba)

    # 白背景は透過済み
    assert arr[0, 0, 3] == 0
    # 隣接する薄グレー境界（8, 15）はソフトフェードされて中間アルファになること
    assert 0 < arr[8, 15, 3] < 255
    # 内側の濃い本体は完全不透明であること
    assert arr[15, 15, 3] == 255


def test_remove_background_with_rembg_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """`method="rembg"` 指定時に `rembg.remove()` へ委譲されて結果が返ることを検証する。"""
    called: list[str] = []

    def _fake_remove(image: Image.Image) -> Image.Image:
        called.append(image.mode)
        return Image.new("RGBA", image.size, (10, 20, 30, 128))

    fake_module = types.ModuleType("rembg")
    fake_module.remove = _fake_remove  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rembg", fake_module)

    out = remove_background(Image.new("RGB", (16, 16), (255, 255, 255)), method="rembg")
    assert called == ["RGBA"]
    assert out.getpixel((0, 0)) == (10, 20, 30, 128)


def test_remove_background_with_rembg_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """`rembg` 未導入環境で `method="rembg"` を指定したときに案内付き `RuntimeError` となることを検証する。"""
    monkeypatch.setitem(sys.modules, "rembg", None)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="rembg is not installed"):
        remove_background(Image.new("RGB", (16, 16), (255, 255, 255)), method="rembg")


def test_normalize_sprite_outputs_square_with_footline_alignment() -> None:
    """前景を切り出して指定正方形キャンバスの中央・足元ライン付近へ揃えて配置することを検証する。"""
    rgba = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    # 左上に偏ったキャラクターを配置
    draw.rectangle([10, 10, 70, 110], fill=(80, 140, 80, 255), outline=(30, 20, 15, 255), width=3)

    out = normalize_sprite(rgba, target_size=120, fill_ratio=0.84, foot_margin_ratio=0.05)
    assert out.size == (120, 120)

    alpha = np.array(out.getchannel("A"))
    ys, xs = np.where(alpha > 16)
    assert len(ys) > 0
    # 足元ラインは 120 - 6 = 114 付近に揃うこと
    assert 110 <= int(ys.max()) <= 116
    # 水平方向は x = 60 付近の中央に揃うこと
    center_x = (int(xs.min()) + int(xs.max())) / 2.0
    assert 56.0 <= center_x <= 64.0


def test_normalize_sprite_empty_transparent_returns_blank_canvas() -> None:
    """完全透明な画像を入力した場合、エラーにならず空の正方形キャンバスが返ることを検証する。"""
    empty = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    out = normalize_sprite(empty, target_size=96, background=(0, 0, 0, 0))
    assert out.size == (96, 96)
    assert np.array(out.getchannel("A")).max() == 0


def test_normalize_sprite_downscales_with_sharpen_and_white_bg() -> None:
    """大きい画像を 120px へ縮小する際にシャープ化と白背景アルファ合成が正常に動作することを検証する。"""
    rgba = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    # 300x300 の前景を配置（scale ≈ 101/300 < 0.7 で UnsharpMask 経路を通る）
    draw.rectangle([50, 50, 350, 350], fill=(120, 80, 60, 255), outline=(20, 15, 10, 255), width=6)

    out = normalize_sprite(
        rgba,
        target_size=120,
        background=(255, 255, 255, 255),
        sharpen=True,
    )
    assert out.size == (120, 120)
    # 背景四隅が白で塗りつぶされていること
    assert out.getpixel((0, 0)) == (255, 255, 255, 255)


def test_process_frame_file_transparent_and_white_bg(tmp_path: Path) -> None:
    """`process_frame_file` が透過 PNG（RGBA）と白背景 PNG（RGB）の両方を正しく保存できることを検証する。"""
    src = tmp_path / "raw.png"
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 160, 160], fill=(100, 140, 180), outline=(30, 20, 15), width=4)
    img.save(src)

    out_rgba = tmp_path / "nested" / "sprite_rgba.png"
    res_rgba = process_frame_file(src, out_rgba, target_size=120, white_bg=False)
    assert res_rgba == out_rgba
    with Image.open(out_rgba) as saved_rgba:
        assert saved_rgba.mode == "RGBA"
        assert saved_rgba.size == (120, 120)
        assert saved_rgba.getpixel((0, 0)) == (0, 0, 0, 0)

    out_rgb = tmp_path / "nested" / "sprite_rgb.png"
    res_rgb = process_frame_file(src, out_rgb, target_size=120, white_bg=True)
    assert res_rgb == out_rgb
    with Image.open(out_rgb) as saved_rgb:
        assert saved_rgb.mode == "RGB"
        assert saved_rgb.size == (120, 120)
        assert saved_rgb.getpixel((0, 0)) == (255, 255, 255)
