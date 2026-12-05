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
    """Label 8-connected components in a boolean foreground mask without extra dependencies."""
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
            if cy < min_y:
                min_y = cy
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
    dx = max(0, b1[0] - b2[2], b2[0] - b1[2])
    dy = max(0, b1[1] - b2[3], b2[1] - b1[3])
    return float((dx * dx + dy * dy) ** 0.5)


def _segment_sheet_cells(
    rgba: Image.Image,
    rows: int,
    cols: int,
    alpha_threshold: int = 20,
) -> dict[int, Image.Image]:
    """Segment sprites on a grid sheet using connected components so overhanging blades/effects
    stay attached to their owner and never bleed into neighboring cells."""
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
        if len(xs) == 0 or len(ys) == 0:
            continue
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
    """Slice a grid character sheet into normalized square images + .txt captions.

    Uses whole-sheet connected-component segmentation so weapons or slash arcs that
    slightly cross grid lines stay intact and do not bleed into adjacent frames.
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
            x0 = int(round((c + cell_inset_ratio) * cell_w))
            y0 = int(round((r + cell_inset_ratio) * cell_h))
            x1 = int(round((c + 1 - cell_inset_ratio) * cell_w))
            y1 = int(round((r + 1 - cell_inset_ratio) * cell_h))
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
