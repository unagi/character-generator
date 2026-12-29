"""スプライトシート・JSONメタデータ・確認用HTMLプレビュー生成モジュール。

処理概要:
  1. アニメーション数=行数、最大フレーム数=列数の透過キャンバスに各 <=120x120px フレームを配置する。
  2. 各フレームの座標 (x, y, w, h)・fps・足元基準 Pivot (0.5, 0.95) を記録した JSON を出力する。
  3. 動画ファイルを作らずブラウザで即座に 1x/2x/3x 拡大再生・FPS調整・アニメーション切替ができる
     スタンドアロン HTML プレビューア (`*_preview.html`) を同時出力する。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image


def pack_spritesheet(
    animations: dict[str, dict[str, Any]],
    output_dir: Path,
    sheet_name: str = "spritesheet",
    frame_size: int = 120,
) -> tuple[Path, Path, Path]:
    """アニメーション別のフレーム画像群を 1 枚のスプライトシートへ結合し、JSON・HTML も出力する。

    1 行に 1 アニメーションを横並びで配置し、フレームサイズが `frame_size` と異なる画像は
    Lanczos 補間で自動リサイズする。

    Args:
        animations: アニメーション名をキーに `{"fps": int, "frames": list[Path]}` を持つ辞書。
        output_dir: PNG・JSON・HTML プレビューを保存する出力先ディレクトリ。
        sheet_name: 拡張子を除いた出力ファイル名のベース（例: `"neko_samurai_120px"`）。
        frame_size: 1 フレームあたりの正方形サイズ（ピクセル）。

    Returns:
        `(png_path, json_path, html_path)` の 3 要素タプル。

    Raises:
        ValueError: 有効なフレームが 1 枚も含まれていない場合。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    anim_names = [k for k, v in animations.items() if v.get("frames")]
    if not anim_names:
        raise ValueError("No frames provided to pack_spritesheet.")

    max_cols = max(len(animations[k]["frames"]) for k in anim_names)
    num_rows = len(anim_names)

    sheet = Image.new("RGBA", (max_cols * frame_size, num_rows * frame_size), (0, 0, 0, 0))
    meta: dict[str, Any] = {
        "image": f"{sheet_name}.png",
        "frame_size": frame_size,
        "columns": max_cols,
        "rows": num_rows,
        "pivot": {"x": 0.5, "y": 0.95},
        "animations": {},
    }

    for row_idx, anim_name in enumerate(anim_names):
        anim = animations[anim_name]
        fps = int(anim.get("fps", 8))
        frame_paths: list[Path] = anim["frames"]
        frame_entries: list[dict[str, Any]] = []

        for col_idx, fpath in enumerate(frame_paths):
            img = Image.open(fpath).convert("RGBA")
            if img.size != (frame_size, frame_size):
                img = img.resize((frame_size, frame_size), Image.Resampling.LANCZOS)
            x = col_idx * frame_size
            y = row_idx * frame_size
            sheet.paste(img, (x, y))
            frame_entries.append(
                {
                    "name": fpath.stem,
                    "x": x,
                    "y": y,
                    "w": frame_size,
                    "h": frame_size,
                }
            )

        meta["animations"][anim_name] = {
            "row": row_idx,
            "fps": fps,
            "frame_count": len(frame_entries),
            "frames": frame_entries,
        }

    png_path = output_dir / f"{sheet_name}.png"
    json_path = output_dir / f"{sheet_name}.json"
    html_path = output_dir / f"{sheet_name}_preview.html"

    sheet.save(png_path, format="PNG")
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path.write_text(_build_preview_html(meta, png_path.name), encoding="utf-8")
    return png_path, json_path, html_path


def _build_preview_html(meta: dict[str, Any], image_filename: str) -> str:
    """スプライトシートをブラウザで再生確認するための単一 HTML 文字列を組み立てる。

    Args:
        meta: 各アニメーションの座標・FPS・Pivot を含むメタデータ辞書。
        image_filename: HTML から相対参照するスプライトシート PNG のファイル名。

    Returns:
        1x/2x/3x 拡大・FPS 調整・アニメーション切替機能を備えたスタンドアロン HTML 文字列。
    """
    meta_json = json.dumps(meta, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8" />
<title>Sprite Preview - {image_filename}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #181a20; color: #e8ecf2; margin: 24px; }}
  .layout {{ display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }}
  .panel {{ background: #22252e; border-radius: 12px; padding: 16px; box-shadow: 0 4px 16px rgba(0,0,0,0.3); }}
  canvas {{ image-rendering: auto; background: repeating-conic-gradient(#2c303a 0% 25%, #23262f 0% 50%) 50% / 16px 16px; border-radius: 8px; border: 1px solid #393e4c; }}
  .controls {{ display: flex; flex-direction: column; gap: 10px; min-width: 240px; }}
  button {{ background: #343a49; color: #fff; border: 1px solid #4a5165; padding: 8px 12px; border-radius: 6px; cursor: pointer; text-align: left; }}
  button.active {{ background: #3b82f6; border-color: #60a5fa; }}
  .row {{ display: flex; gap: 8px; align-items: center; }}
  .sheet-img {{ max-width: 100%; background: repeating-conic-gradient(#2c303a 0% 25%, #23262f 0% 50%) 50% / 16px 16px; border-radius: 8px; }}
</style>
</head>
<body>
  <h2>2D Sprite Preview ({meta["frame_size"]}×{meta["frame_size"]}px)</h2>
  <div class="layout">
    <div class="panel">
      <canvas id="stage" width="240" height="240"></canvas>
      <div class="row" style="margin-top:12px;">
        <label>Zoom:</label>
        <button onclick="setZoom(1)">1x ({meta["frame_size"]}px)</button>
        <button onclick="setZoom(2)" class="active" id="z2">2x</button>
        <button onclick="setZoom(3)">3x</button>
      </div>
      <div class="row" style="margin-top:8px;">
        <label>FPS: <span id="fpsVal">8</span></label>
        <input type="range" id="fpsSlider" min="1" max="20" value="8" oninput="setFps(this.value)" />
      </div>
      <div id="frameInfo" style="margin-top:8px; font-size:12px; color:#9aa3b2;"></div>
    </div>
    <div class="panel controls" id="animButtons"></div>
  </div>
  <div class="panel" style="margin-top:24px;">
    <h3>Full Spritesheet</h3>
    <img class="sheet-img" src="{image_filename}" alt="spritesheet" />
  </div>
<script>
const META = {meta_json};
const img = new Image();
img.src = "{image_filename}";
const canvas = document.getElementById("stage");
const ctx = canvas.getContext("2d");
const animKeys = Object.keys(META.animations);
let currentAnim = animKeys[0];
let frameIdx = 0;
let zoom = 2;
let fps = META.animations[currentAnim]?.fps || 8;
let lastTime = 0;

function setZoom(z) {{
  zoom = z;
  canvas.width = META.frame_size * zoom;
  canvas.height = META.frame_size * zoom;
}}
function setFps(v) {{
  fps = Number(v);
  document.getElementById("fpsVal").textContent = fps;
}}
function selectAnim(name) {{
  currentAnim = name;
  frameIdx = 0;
  fps = META.animations[name].fps || 8;
  document.getElementById("fpsSlider").value = fps;
  document.getElementById("fpsVal").textContent = fps;
  document.querySelectorAll("#animButtons button").forEach(b => b.classList.toggle("active", b.dataset.anim === name));
}}

const btnContainer = document.getElementById("animButtons");
animKeys.forEach(k => {{
  const b = document.createElement("button");
  b.textContent = `${{k}} (${{META.animations[k].frame_count}}f)`;
  b.dataset.anim = k;
  b.onclick = () => selectAnim(k);
  btnContainer.appendChild(b);
}});
setZoom(2);
selectAnim(currentAnim);

function loop(ts) {{
  if (img.complete && currentAnim) {{
    const anim = META.animations[currentAnim];
    if (ts - lastTime >= 1000 / Math.max(1, fps)) {{
      lastTime = ts;
      frameIdx = (frameIdx + 1) % anim.frames.length;
    }}
    const f = anim.frames[frameIdx];
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, f.x, f.y, f.w, f.h, 0, 0, canvas.width, canvas.height);
    document.getElementById("frameInfo").textContent = `${{currentAnim}} | frame ${{frameIdx + 1}}/${{anim.frames.length}} (${{f.name}})`;
  }}
  requestAnimationFrame(loop);
}}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
