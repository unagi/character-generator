"""slicer.py の単体テスト（連結成分抽出・距離計算・シート分割・フォールバック）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from charframe.slicer import (
    _bbox_distance,
    _extract_connected_components,
    _segment_sheet_cells,
    slice_sheet_to_dataset,
)


def test_bbox_distance_overlap_and_separated() -> None:
    """2 つの矩形の重なり・水平・垂直・斜め距離が正しく計算されることを検証する。"""
    # 重なっている場合は 0.0
    assert _bbox_distance((0, 0, 10, 10), (5, 5, 15, 15)) == 0.0
    # 水平方向に 5px 離れている場合
    assert _bbox_distance((0, 0, 10, 10), (15, 0, 25, 10)) == 5.0
    # 斜めに dx=3, dy=4 離れている場合は 5.0
    assert _bbox_distance((0, 0, 10, 10), (13, 14, 20, 20)) == pytest.approx(5.0)


def test_extract_connected_components_handles_u_shape() -> None:
    """U 字型のように探索中に上方向へ伸びる形状でも単一の連結成分として正しく境界が求まることを検証する。"""
    mask = np.zeros((10, 10), dtype=bool)
    # 右側の縦線が上まで伸びた U 字（最初に左辺 y=3 から探索開始し、右辺で y=1 まで遡る）
    mask[3:8, 2] = True
    mask[7, 2:7] = True
    mask[1:8, 6] = True

    labels, comps = _extract_connected_components(mask)
    assert len(comps) == 1
    assert comps[0]["bbox"] == (2, 1, 7, 8)
    assert int(labels.max()) == 1


def test_segment_sheet_cells_attaches_nearby_effect_and_ignores_noise() -> None:
    """近傍の小エフェクトは最寄り本体へ統合され、遠すぎる小パーツや極小・巨大な成分は除外されることを検証する。"""
    rgba = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)

    # セル 0（左上）のキャラクター本体（面積 ≈ 2500）
    draw.rectangle([25, 25, 75, 75], fill=(100, 160, 100, 255))
    # セル 0 のすぐ右に離れた斬撃エフェクト（距離 5px <= 30px、面積 = 25 >= 8 → セル 0 へ統合される）
    draw.rectangle([80, 45, 84, 49], fill=(200, 200, 255, 255))
    # 右下の遠い小パーツ（距離 > 30px → どの本体にも統合されない）
    draw.rectangle([170, 170, 175, 175], fill=(255, 100, 100, 255))
    # 極小ノイズ（面積 4 < 8 → 無視される）
    draw.rectangle([10, 10, 11, 11], fill=(50, 50, 50, 255))

    extracted = _segment_sheet_cells(rgba, rows=2, cols=2)
    assert list(extracted.keys()) == [0]
    # 統合された小エフェクト（x=84）まで含まれるため幅が本体（51px）より広いこと
    assert extracted[0].size[0] >= 60


def test_slice_sheet_handles_overhanging_weapon_and_drop(tmp_path: Path) -> None:
    """セル境界をはみ出す武器が切れずに切り出され、`drop_indices` 指定セルが除外されることを検証する。"""
    # 2x2 の白背景シート（200x200）を作成
    sheet = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    # セル 1（左上）
    draw.rectangle([25, 25, 75, 75], fill=(100, 160, 100), outline=(30, 20, 15), width=3)
    # セル 2（右上）: 刀身が x=100 の境界を越えてセル 1 側へはみ出す
    draw.rectangle([125, 25, 175, 75], fill=(160, 80, 80), outline=(30, 20, 15), width=3)
    draw.rectangle([92, 46, 126, 54], fill=(190, 190, 200), outline=(30, 20, 15), width=2)
    # セル 3（左下）
    draw.rectangle([25, 125, 75, 175], fill=(80, 100, 160), outline=(30, 20, 15), width=3)
    # セル 4（右下）: --drop で除外する対象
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

    # キャプションにトリガーワードとセル固有説明が含まれること
    cap = (out_dir / "cell_02.txt").read_text(encoding="utf-8")
    assert "test_char" in cap
    assert "slash" in cap

    # 出力解像度が train_resolution と一致すること
    with Image.open(out_dir / "cell_02.png") as im:
        assert im.size == (128, 128)


def test_slice_sheet_falls_back_to_grid_crop_for_empty_cell(tmp_path: Path) -> None:
    """連結成分が見つからない空白セルがある場合、グリッドクロップへフォールバックして処理完了することを検証する。"""
    sheet = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    # セル 1（左上）のみ描画し、残り 3 セルは空白のままにする
    draw.rectangle([25, 25, 75, 75], fill=(100, 160, 100), outline=(30, 20, 15), width=3)

    sheet_path = tmp_path / "sparse_sheet.png"
    sheet.save(sheet_path)

    char_cfg = {
        "character_id": "sparse_char",
        "trigger_word": "sparse_char",
        "base_description": "2D chibi sprite",
        "train_resolution": 64,
        "sheets": {
            "sparse": {
                "rows": 2,
                "cols": 2,
                "cells": [
                    {"name": "only_one", "caption": "front"},
                ],
            }
        },
    }
    cfg_path = tmp_path / "char.yaml"
    cfg_path.write_text(yaml.safe_dump(char_cfg), encoding="utf-8")

    out_dir = tmp_path / "out"
    saved = slice_sheet_to_dataset(
        sheet_path=sheet_path,
        char_config_path=cfg_path,
        sheet_key="sparse",
        output_dir=out_dir,
    )

    # 空白セルも既定名（sparse_02〜04）でフォールバック保存されること
    assert len(saved) == 4
    assert (out_dir / "only_one.png").exists()
    assert (out_dir / "sparse_02.png").exists()
