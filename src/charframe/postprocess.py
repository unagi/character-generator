"""2Dゲーム用スプライト後処理モジュール（背景透過・デフリンジ・足元揃え・<=120px縮小）。

処理概要:
  1. 背景透過 (`remove_white_background`):
     - 外周4辺から連結する「高輝度かつ低彩度」のピクセルのみを幅優先探索(BFS)で透明化する。
     - キャラクター内部の白い顔・足などはアウトラインで囲まれているため保護される。
  2. デフリンジ（白フチ除去）:
     - 透明領域に隣接する1px外周について、白背景の混入成分をアルファ減衰＋RGB補正で除去する。
  3. 足元基準正規化 & 縮小 (`normalize_sprite`):
     - 不透明領域を切り出し、正方形キャンバスの84%に収まるよう Lanczos 縮小＋軽い輪郭強調(RGBのみ)を行う。
     - 全フレームで X=中央、Y=下端から5%上の接地ライン(Pivot)を揃えて配置する。
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Literal, cast

import numpy as np
from PIL import Image, ImageFilter


def remove_white_background(
    image: Image.Image,
    white_threshold: int = 232,
    chroma_threshold: int = 26,
    soft_band: int = 28,
) -> Image.Image:
    """外周 4 辺からの幅優先探索（BFS）で白背景を透過し、輪郭の白フチを除去する。

    外周に接続している「高輝度かつ低彩度」のピクセルだけを透明化するため、
    アウトラインに囲まれたキャラクター内部の白い顔や毛並みは消えずに保護される。

    Args:
        image: 透過対象の PIL 画像。
        white_threshold: 背景候補とみなす最小輝度（0〜255、既定 232）。
        chroma_threshold: 背景候補とみなす最大彩度差 `max(RGB) - min(RGB)`（既定 26）。
        soft_band: 輪郭外周 1px の白フチ（ハロ）を段階的に減衰させる輝度幅（既定 28）。

    Returns:
        白背景が透過・デフリンジ処理された RGBA 形式の PIL 画像。
    """
    rgba = image.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w, _ = arr.shape

    rgb = arr[:, :, :3].astype(np.int32)
    max_c = rgb.max(axis=2)
    min_c = rgb.min(axis=2)
    chroma = max_c - min_c
    luma = (rgb[:, :, 0] * 299 + rgb[:, :, 1] * 587 + rgb[:, :, 2] * 114) // 1000

    # Candidate background pixels: bright and low-saturation
    is_bg_candidate = (luma >= white_threshold) & (chroma <= chroma_threshold)

    # Flood-fill from all 4 borders
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            if is_bg_candidate[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg_candidate[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        if cy > 0 and not visited[cy - 1, cx] and is_bg_candidate[cy - 1, cx]:
            visited[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and not visited[cy + 1, cx] and is_bg_candidate[cy + 1, cx]:
            visited[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and not visited[cy, cx - 1] and is_bg_candidate[cy, cx - 1]:
            visited[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and not visited[cy, cx + 1] and is_bg_candidate[cy, cx + 1]:
            visited[cy, cx + 1] = True
            q.append((cy, cx + 1))

    out = arr.copy()
    out[visited, 3] = 0

    # Soft edge defringing: 1-pixel ring adjacent to transparent background
    bg_dilated = visited.copy()
    bg_dilated[1:, :] |= visited[:-1, :]
    bg_dilated[:-1, :] |= visited[1:, :]
    bg_dilated[:, 1:] |= visited[:, :-1]
    bg_dilated[:, :-1] |= visited[:, 1:]
    edge_ring = bg_dilated & (~visited)

    # Softly fade whitish fringe pixels on the outer edge of the outline
    soft_thresh = max(0, white_threshold - soft_band)
    edge_luma = luma[edge_ring]
    edge_chroma = chroma[edge_ring]
    fringe_mask = (edge_luma >= soft_thresh) & (edge_chroma <= chroma_threshold + 16)
    if np.any(fringe_mask):
        ey, ex = np.where(edge_ring)
        fy = ey[fringe_mask]
        fx = ex[fringe_mask]
        # Linear alpha falloff across the soft band
        alpha_f = np.clip((white_threshold - luma[fy, fx]) / float(max(1, soft_band)), 0.0, 1.0)
        out[fy, fx, 3] = (alpha_f * 255).astype(np.uint8)
        # De-contaminate white halo from RGB
        safe_a = np.maximum(alpha_f, 0.15)[:, None]
        fg_rgb = (arr[fy, fx, :3].astype(np.float32) - (1.0 - safe_a) * 255.0) / safe_a
        out[fy, fx, :3] = np.clip(fg_rgb, 0, 255).astype(np.uint8)

    return Image.fromarray(out, mode="RGBA")


def remove_background(
    image: Image.Image,
    method: Literal["floodfill", "rembg"] = "floodfill",
) -> Image.Image:
    """指定された方式（外周フラッドフィルまたは rembg）で背景を透過する。

    Args:
        image: 背景を除去する PIL 画像。
        method: 背景透過アルゴリズム。`"floodfill"`（既定・高速）または `"rembg"`（ML ベース）。

    Returns:
        背景透過済みの RGBA 画像。

    Raises:
        RuntimeError: `method="rembg"` を指定したが `rembg` が未インストールの場合。
    """
    if method == "rembg":
        try:
            from rembg import remove
        except ImportError as exc:
            raise RuntimeError(
                "rembg is not installed. Install with `uv sync --extra rembg` or use method='floodfill'."
            ) from exc
        return cast(Image.Image, remove(image.convert("RGBA")))
    return remove_white_background(image)


def normalize_sprite(
    rgba: Image.Image,
    target_size: int = 120,
    fill_ratio: float = 0.84,
    foot_margin_ratio: float = 0.05,
    background: tuple[int, int, int, int] = (0, 0, 0, 0),
    sharpen: bool = True,
    alpha_threshold: int = 16,
) -> Image.Image:
    """透過スプライトを切り出し、足元ラインと水平中央を揃えて正方形キャンバスへ配置する。

    不透明ピクセルが存在しない場合は指定 `background` で塗りつぶした空の正方形キャンバスを返す。
    大幅な縮小（`target_size <= 160` かつ `scale < 0.7`）かつ `sharpen=True` の場合は、
    アルファチャンネルを壊さないよう RGB のみに軽い UnsharpMask を掛けて輪郭を鮮明に保つ。

    Args:
        rgba: 背景透過済みの RGBA 画像。
        target_size: 出力正方形の一辺サイズ（ピクセル。ゲーム用は 120、学習用は 512 など）。
        fill_ratio: キャンバスに対するキャラクター長辺の占有率（既定 0.84）。
        foot_margin_ratio: キャンバス下端から接地ライン（足元 Pivot）までの余白比率（既定 0.05）。
        background: キャンバス背景色 RGBA（透過は `(0, 0, 0, 0)`、白背景は `(255, 255, 255, 255)`）。
        sharpen: 縮小後の輪郭強調を有効にするかどうか。
        alpha_threshold: 前景とみなす最小アルファ値（既定 16）。

    Returns:
        `target_size × target_size` に正規化された RGBA 画像。
    """
    rgba = rgba.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"))
    ys, xs = np.where(alpha >= alpha_threshold)

    canvas = Image.new("RGBA", (target_size, target_size), background)
    if len(xs) == 0 or len(ys) == 0:
        return canvas

    x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
    y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
    cropped = rgba.crop((x0, y0, x1, y1))

    cw, ch = cropped.size
    max_dim = max(1, round(target_size * fill_ratio))
    scale = min(max_dim / cw, max_dim / ch)
    new_w = max(1, round(cw * scale))
    new_h = max(1, round(ch * scale))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    if sharpen and target_size <= 160 and scale < 0.7:
        # Sharpen RGB only while preserving smooth alpha
        r, g, b, a = resized.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.8, percent=90, threshold=3))
        r2, g2, b2 = rgb.split()
        resized = Image.merge("RGBA", (r2, g2, b2, a))

    # Align X to center, Y to consistent footline
    paste_x = (target_size - new_w) // 2
    foot_y = target_size - round(target_size * foot_margin_ratio)
    paste_y = max(0, min(target_size - new_h, foot_y - new_h))

    if background[3] == 255:
        canvas.alpha_composite(resized, dest=(paste_x, paste_y))
    else:
        canvas.paste(resized, (paste_x, paste_y), resized)
    return canvas


def process_frame_file(
    input_path: Path,
    output_path: Path,
    target_size: int = 120,
    bg_method: Literal["floodfill", "rembg"] = "floodfill",
    white_bg: bool = False,
    sharpen: bool = True,
) -> Path:
    """単一の画像ファイルを読み込み、背景透過・正規化を行って PNG として保存する。

    Args:
        input_path: 処理対象となる入力画像のパス。
        output_path: 正規化後 PNG の保存先パス（親ディレクトリが無ければ自動作成）。
        target_size: 出力正方形の一辺サイズ（ピクセル）。
        bg_method: 背景透過アルゴリズム（`"floodfill"` または `"rembg"`）。
        white_bg: True の場合は白背景 RGB PNG、False の場合は透過 RGBA PNG として保存する。
        sharpen: 縮小後の輪郭強調を有効にするかどうか。

    Returns:
        保存先ファイルのパス（`output_path`）。
    """
    img = Image.open(input_path)
    rgba = remove_background(img, method=bg_method)
    bg_color = (255, 255, 255, 255) if white_bg else (0, 0, 0, 0)
    out = normalize_sprite(
        rgba,
        target_size=target_size,
        background=bg_color,
        sharpen=sharpen,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if white_bg:
        out.convert("RGB").save(output_path, format="PNG")
    else:
        out.save(output_path, format="PNG")
    return output_path
