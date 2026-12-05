"""Tests for postprocess.py (flood-fill background removal and <=120px sprite normalization)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from charframe.postprocess import normalize_sprite, remove_white_background


def test_remove_white_background_preserves_interior_white() -> None:
    """Exterior white is removed while white pixels enclosed inside a dark outline stay opaque."""
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Dark outline ring enclosing a white face interior
    draw.rectangle([16, 16, 48, 48], fill=(255, 255, 255), outline=(40, 25, 15), width=4)

    rgba = remove_white_background(img)
    arr = np.array(rgba)

    # Corners (exterior background) must be transparent
    assert arr[0, 0, 3] == 0
    assert arr[63, 63, 3] == 0
    # Interior white face center must remain fully opaque
    assert arr[32, 32, 3] == 255
    # Dark outline must remain opaque
    assert arr[17, 17, 3] == 255


def test_normalize_sprite_outputs_square_with_footline_alignment() -> None:
    """normalize_sprite outputs exact square target size with sprite aligned near the footline."""
    rgba = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    # Place character off-center near top-left
    draw.rectangle([10, 10, 70, 110], fill=(80, 140, 80, 255), outline=(30, 20, 15, 255), width=3)

    out = normalize_sprite(rgba, target_size=120, fill_ratio=0.84, foot_margin_ratio=0.05)
    assert out.size == (120, 120)

    alpha = np.array(out.getchannel("A"))
    ys, xs = np.where(alpha > 16)
    assert len(ys) > 0
    # Footline should land close to 120 - 6 = 114
    assert 110 <= int(ys.max()) <= 116
    # Horizontally centered around x = 60
    center_x = (int(xs.min()) + int(xs.max())) / 2.0
    assert 56.0 <= center_x <= 64.0
