"""マルチカット・キャラクターシート自動分割モジュール（連結成分ベース）。

処理概要:
  1. シート全体の白背景を `postprocess.remove_background()` で透明化する。
  2. 不透明ピクセルの8近傍連結成分を抽出 (`_extract_connected_components`) し、面積と重心を算出する。
  3. 一定面積以上の塊を各セルの「キャラクター本体」として割り当て、斬撃エフェクト等の離れた小パーツは
     バウンディングボックス間距離が最も近い本体へ自動統合する (`_segment_sheet_cells`)。
     ※単純な等分クロップと異なり、はみ出た武器の先が切れず、隣のコマのゴミも混入しない。
  4. 各コマを 512x512 純白背景へ正規化して PNG + `.txt` キャプションを出力し、
     目視検品（`--drop` 対象確認）用のコンタクトシート `_contact_<key>.png` も同時生成する。
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image, ImageDraw

from charframe.postprocess import normalize_sprite, remove_background


def _extract_connected_components(mask: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """2 値前景マスクから 8 近傍の連結成分を抽出し、ラベル配列と各成分の統計情報を返す。

    外部ライブラリ（SciPy / OpenCV 等）に依存せず、標準 deque による BFS でラベリングする。

    Args:
        mask: 前景ピクセルが True となる 2 次元 bool 配列（shape: `(H, W)`）。

    Returns:
        `(labels, comps)` のタプル。
        `labels` は各ピクセルの成分 ID（背景は 0）を格納する int32 配列、
        `comps` は各成分の `label`, `area`, 重心 `(cx, cy)`, `bbox` を持つ辞書のリスト。
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    comps: list[dict[str, Any]] = []
    current_label = 0

    ys_all, xs_all = np.where(mask)
    for start_y, start_x in zip(ys_all.tolist(), xs_all.tolist(), strict=True):
        if labels[start_y, start_x] != 0:
            continue
        current_label += 1
        q: deque[tuple[int, int]] = deque([(start_y, start_x)])
        labels[start_y, start_x] = current_label

        area = 0
        sum_x = 0.0
        sum_y = 0.0
        min_x = max_x = start_x
        # np.where は行優先（y 昇順）で走査するため、start_y が常にこの成分の最小 y になる
        min_y = max_y = start_y

        while q:
            cy, cx = q.popleft()
            area += 1
            sum_x += cx
            sum_y += cy
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy > max_y:
                max_y = cy

            y_lo = max(0, cy - 1)
            y_hi = min(h - 1, cy + 1)
            x_lo = max(0, cx - 1)
            x_hi = min(w - 1, cx + 1)
            for ny in range(y_lo, y_hi + 1):
                for nx in range(x_lo, x_hi + 1):
                    if mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = current_label
                        q.append((ny, nx))

        comps.append(
            {
                "label": current_label,
                "area": area,
                "cx": sum_x / area,
                "cy": sum_y / area,
                "bbox": (min_x, min_y, max_x + 1, max_y + 1),
            }
        )

    return labels, comps


def _bbox_distance(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> float:
    """2 つのバウンディングボックス間の最短ユークリッド距離を返す（重なっている場合は 0.0）。

    Args:
        b1: 1 つ目の矩形 `(x0, y0, x1, y1)`。
        b2: 2 つ目の矩形 `(x0, y0, x1, y1)`。

    Returns:
        2 つの矩形間の最短距離（ピクセル単位）。
    """
    dx = max(0, b1[0] - b2[2], b2[0] - b1[2])
    dy = max(0, b1[1] - b2[3], b2[1] - b1[3])
    return float((dx * dx + dy * dy) ** 0.5)


def _segment_sheet_cells(
    rgba: Image.Image,
    rows: int,
    cols: int,
    alpha_threshold: int = 20,
) -> dict[int, Image.Image]:
    """グリッド状の透過シートを連結成分ベースで各セルのキャラクター画像へ分離する。

    各セル内で最大の有効連結成分を「本体」とみなし、離れた斬撃エフェクト等の小パーツは
    バウンディングボックス間距離が最も近い本体へ統合する。これにより、セル境界をまたぐ武器が
    途切れず、隣のコマの映り込みも防げる。

    Args:
        rgba: 背景透過済みのシート全体 RGBA 画像。
        rows: グリッドの行数。
        cols: グリッドの列数。
        alpha_threshold: 前景とみなす最小アルファ値（既定 20）。

    Returns:
        0 始まりのセル番号をキー、切り出した RGBA 画像を値とする辞書。
    """
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape
    fg_mask = arr[:, :, 3] >= alpha_threshold
    labels, comps = _extract_connected_components(fg_mask)

    cell_w = w / cols
    cell_h = h / rows
    min_main_area = int(w * h * 0.004)
    max_main_area = int(w * h * 0.22)

    # Identify main body components (largest valid component per grid cell)
    cell_owners: dict[int, dict[str, Any]] = {}
    for comp in sorted(comps, key=lambda c: c["area"], reverse=True):
        if comp["area"] < min_main_area or comp["area"] > max_main_area:
            continue
        col = min(cols - 1, max(0, int(comp["cx"] // cell_w)))
        row = min(rows - 1, max(0, int(comp["cy"] // cell_h)))
        cell_idx = row * cols + col
        if cell_idx not in cell_owners:
            cell_owners[cell_idx] = comp

    # Assign detached small components (e.g. slash arcs) to their nearest owner
    cell_label_sets: dict[int, set[int]] = {idx: {owner["label"]} for idx, owner in cell_owners.items()}
    owner_labels = {owner["label"] for owner in cell_owners.values()}
    max_attach_dist = min(cell_w, cell_h) * 0.30

    for comp in comps:
        if comp["label"] in owner_labels or comp["area"] < 8 or comp["area"] > max_main_area:
            continue
        best_cell: int | None = None
        best_dist = float("inf")
        for cell_idx, owner in cell_owners.items():
            dist = _bbox_distance(comp["bbox"], owner["bbox"])
            if dist < best_dist:
                best_dist = dist
                best_cell = cell_idx
        if best_cell is not None and best_dist <= max_attach_dist:
            cell_label_sets[best_cell].add(comp["label"])

    # Extract each cell cleanly using only its assigned labels
    extracted: dict[int, Image.Image] = {}
    for cell_idx, label_set in cell_label_sets.items():
        cell_mask = np.isin(labels, list(label_set))
        ys, xs = np.where(cell_mask)
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        sub = arr[y0:y1, x0:x1].copy()
        sub_mask = cell_mask[y0:y1, x0:x1]
        sub[~sub_mask, 3] = 0
        extracted[cell_idx] = Image.fromarray(sub, mode="RGBA")

    return extracted


def slice_sheet_to_dataset(
    sheet_path: Path,
    char_config_path: Path,
    sheet_key: str,
    output_dir: Path,
    resolution: int | None = None,
    bg_method: Literal["floodfill", "rembg"] = "floodfill",
    drop_indices: set[int] | None = None,
    cell_inset_ratio: float = 0.02,
) -> list[Path]:
    """マルチカットシートを個別 PNG と `.txt` キャプションへ分割し、検品用コンタクトシートも出力する。

    連結成分で検出できなかったセルは、グリッド座標から `cell_inset_ratio` だけ内側に寄せた
    フォールバッククロップで切り出す。

    Args:
        sheet_path: 分割対象となるマルチカットシート画像のパス。
        char_config_path: キャラクター定義 YAML ファイルのパス。
        sheet_key: YAML 内の `sheets` セクションのキー名（例: `"angles"`）。
        output_dir: 分割後の PNG・`.txt`・`_contact_<sheet_key>.png` を保存するディレクトリ。
        resolution: 出力正方形サイズの上書き値（未指定時は YAML の `train_resolution`、既定 512）。
        bg_method: 背景透過アルゴリズム（`"floodfill"` または `"rembg"`）。
        drop_indices: 保存対象から除外する 1 始まりのセル番号集合（コンタクトシートには `[DROPPED]` 表示）。
        cell_inset_ratio: フォールバッククロップ時にセル各辺から内側へ寄せる比率（既定 0.02）。

    Returns:
        実際に保存された個別 PNG 画像パスのリスト（除外セルとコンタクトシートは含まない）。
    """
    cfg: dict[str, Any] = yaml.safe_load(char_config_path.read_text(encoding="utf-8"))
    trigger = cfg["trigger_word"]
    base_desc = cfg["base_description"].strip()
    train_res = resolution or int(cfg.get("train_resolution", 512))

    sheet_cfg = cfg["sheets"][sheet_key]
    rows = int(sheet_cfg["rows"])
    cols = int(sheet_cfg["cols"])
    cells: list[dict[str, str]] = sheet_cfg["cells"]

    img = Image.open(sheet_path).convert("RGBA")
    sheet_rgba = remove_background(img, method=bg_method)
    segmented = _segment_sheet_cells(sheet_rgba, rows=rows, cols=cols)

    w, h = img.size
    cell_w = w / cols
    cell_h = h / rows

    output_dir.mkdir(parents=True, exist_ok=True)
    drop_set = drop_indices or set()
    saved_paths: list[Path] = []
    preview_tiles: list[tuple[int, str, Image.Image, bool]] = []

    for idx in range(rows * cols):
        cell_num = idx + 1
        if idx in segmented:
            rgba = segmented[idx]
        else:
            r = idx // cols
            c = idx % cols
            x0 = round((c + cell_inset_ratio) * cell_w)
            y0 = round((r + cell_inset_ratio) * cell_h)
            x1 = round((c + 1 - cell_inset_ratio) * cell_w)
            y1 = round((r + 1 - cell_inset_ratio) * cell_h)
            rgba = sheet_rgba.crop((x0, y0, x1, y1))

        norm = normalize_sprite(
            rgba,
            target_size=train_res,
            fill_ratio=0.84,
            foot_margin_ratio=0.06,
            background=(255, 255, 255, 255),
            sharpen=False,
        ).convert("RGB")

        cell_meta = cells[idx] if idx < len(cells) else {"name": f"{sheet_key}_{cell_num:02d}", "caption": ""}
        name = cell_meta["name"]
        dropped = cell_num in drop_set
        preview_tiles.append((cell_num, name, norm, dropped))

        if dropped:
            continue

        out_img = output_dir / f"{name}.png"
        out_txt = output_dir / f"{name}.txt"
        norm.save(out_img, format="PNG")

        caption_parts = [trigger]
        if cell_meta.get("caption"):
            caption_parts.append(cell_meta["caption"].strip())
        caption_parts.append(base_desc)
        out_txt.write_text(", ".join(caption_parts) + "\n", encoding="utf-8")
        saved_paths.append(out_img)

    # Save a visual inspection contact sheet so user can spot any mirrored/bad cell
    _save_contact_sheet(preview_tiles, rows, cols, output_dir / f"_contact_{sheet_key}.png")
    return saved_paths


def _save_contact_sheet(
    tiles: list[tuple[int, str, Image.Image, bool]],
    rows: int,
    cols: int,
    out_path: Path,
    tile_size: int = 256,
) -> None:
    """目視検品（破綻・鏡像コマ確認）用の番号付きコンタクトシート画像を保存する。

    Args:
        tiles: `(セル番号, 名前, サムネイル元画像, 除外フラグ)` のリスト。
        rows: グリッドの行数。
        cols: グリッドの列数。
        out_path: コンタクトシート PNG の保存先パス。
        tile_size: 1 タイルあたりの表示サイズ（ピクセル、既定 256）。
    """
    pad = 8
    header = 24
    sheet_w = cols * (tile_size + pad) + pad
    sheet_h = rows * (tile_size + header + pad) + pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (240, 240, 244))
    draw = ImageDraw.Draw(canvas)

    for idx, (cell_num, name, img, dropped) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_size + pad)
        y = pad + r * (tile_size + header + pad)
        thumb = img.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x, y + header))
        label = f"#{cell_num} {name}" + (" [DROPPED]" if dropped else "")
        color = (180, 40, 40) if dropped else (30, 30, 40)
        draw.text((x + 4, y + 4), label, fill=color)
        draw.rectangle(
            [x, y + header, x + tile_size - 1, y + header + tile_size - 1],
            outline=(200, 60, 60) if dropped else (190, 190, 200),
            width=2 if dropped else 1,
        )

    canvas.save(out_path, format="PNG")
