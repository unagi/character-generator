"""Mac 16GB (Apple Silicon MLX) 向け画像生成ランナーモジュール。

処理概要:
  1. 入力検証: 生成解像度が 16 の倍数かつ 128 以上であること、参照画像が最大 10 枚以内であることを確認。
  2. コマンド構築:
     - 主軸バックエンド (flux3): `flux3-mlx`（FLUX 3 Image Klein / 6-bit 量子化・マルチリファレンス最大10枚）
     - 任意バックエンド (zimage): `mflux`（Z-Image-Turbo / 8-bit + `--low-ram` 逐次オフロード + LoRA）
  3. 推論実行 & 後処理連携:
     - `--dry-run` 時は実行せずコマンド文字列のみ返却。
     - バッチ生成 (`generate_batch_from_yaml`) では全カット共通の `structure_guard`（鏡像防止ルール）を結合し、
       1 枚生成ごとに `postprocess.process_frame_file()` で <=120px 透過 PNG 化、最後に `packer.pack_spritesheet()` でシート化する。
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

import yaml

from charframe.packer import pack_spritesheet
from charframe.postprocess import process_frame_file

MAX_FLUX3_REFERENCES = 10


def validate_gen_size(size: int) -> int:
    """推論時の生成解像度が制約（128 以上かつ 16 の倍数）を満たすか検証する。

    VAE の 8 倍ダウンサンプリング × パッチサイズ 2 の都合上、16 の倍数である必要がある。

    Args:
        size: 検証する画像の一辺のピクセル数（推奨値: 256 / 384 / 512）。

    Returns:
        検証済みの解像度（入力値そのまま）。

    Raises:
        ValueError: `size` が 128 未満、または 16 の倍数でない場合。
    """
    if size < 128 or size % 16 != 0:
        raise ValueError(
            f"gen_size must be a multiple of 16 and >= 128 (got {size}). "
            "Recommended values for <=120px target sprites: 256, 384, or 512."
        )
    return size


def resolve_reference_images(refs: list[Path]) -> list[Path]:
    """参照画像のファイル・ディレクトリ指定を展開し、ソート済みの画像パス一覧を返す。

    ディレクトリ指定時は `_` 始まりのファイル（コンタクトシート等）を自動除外し、
    PNG / JPG / JPEG / WEBP のみを収集する。

    Args:
        refs: 参照画像ファイルまたはディレクトリのパス一覧。

    Returns:
        展開済みの参照画像パス一覧（最大 `MAX_FLUX3_REFERENCES` 枚）。

    Raises:
        FileNotFoundError: 存在しないパスが指定された場合。
        ValueError: 展開後の参照画像が `MAX_FLUX3_REFERENCES`（10 枚）を超えた場合。
    """
    resolved: list[Path] = []
    for ref in refs:
        if ref.is_dir():
            for p in sorted(ref.iterdir()):
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and not p.name.startswith("_"):
                    resolved.append(p)
        elif ref.exists():
            resolved.append(ref)
        else:
            raise FileNotFoundError(f"Reference image not found: {ref}")
    if len(resolved) > MAX_FLUX3_REFERENCES:
        raise ValueError(
            f"FLUX 3 Image Klein supports at most {MAX_FLUX3_REFERENCES} reference images "
            f"(got {len(resolved)}). Please select up to {MAX_FLUX3_REFERENCES} key references."
        )
    return resolved


def build_flux3_command(
    prompt: str,
    output_path: Path,
    reference_images: list[Path],
    model_tier: str = "6bit",
    width: int = 384,
    height: int = 384,
    seed: int = 42,
    upsample: bool = False,
    binary: str = "flux3-mlx",
) -> list[str]:
    """FLUX 3 Image Klein (`flux3-mlx`) を呼び出すコマンド引数リストを組み立てる。

    Args:
        prompt: 生成内容を指定するプロンプト文字列。
        output_path: 生成画像の保存先パス。
        reference_images: マルチリファレンス用の画像ファイルまたはディレクトリ一覧。
        model_tier: 量子化ティア（16GB Mac 推奨は `"6bit"`）。
        width: 生成幅（16 の倍数かつ 128 以上）。
        height: 生成高さ（16 の倍数かつ 128 以上）。
        seed: 乱数シード値。
        upsample: True の場合、`--upsample` フラグを付与する。
        binary: 実行バイナリ名またはフルパス。

    Returns:
        `subprocess.run()` へそのまま渡せるコマンド引数リスト。
    """
    validate_gen_size(width)
    validate_gen_size(height)
    refs = resolve_reference_images(reference_images)

    cmd = [binary]
    for ref in refs:
        cmd.extend(["--image", str(ref)])
    cmd.extend(
        [
            prompt,
            "--model",
            model_tier,
            "--width",
            str(width),
            "--height",
            str(height),
            "--seed",
            str(seed),
            "--out",
            str(output_path),
        ]
    )
    if upsample:
        cmd.append("--upsample")
    return cmd


def generate_single_image_flux3(
    prompt: str,
    output_path: Path,
    reference_images: list[Path],
    model_tier: str = "6bit",
    width: int = 384,
    height: int = 384,
    seed: int = 42,
    upsample: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """`flux3-mlx` を使って Mac 16GB 上で画像を 1 枚生成する。

    Args:
        prompt: 生成内容を指定するプロンプト文字列。
        output_path: 生成画像の保存先パス。
        reference_images: マルチリファレンス用の画像ファイルまたはディレクトリ一覧。
        model_tier: 量子化ティア（16GB Mac 推奨は `"6bit"`）。
        width: 生成幅（16 の倍数かつ 128 以上）。
        height: 生成高さ（16 の倍数かつ 128 以上）。
        seed: 乱数シード値。
        upsample: True の場合、プロンプト自動拡張を有効にする。
        dry_run: True の場合、実コマンドを実行せずコマンドリストのみを返す。

    Returns:
        実行した（またはドライランで組み立てた）コマンド引数リスト。

    Raises:
        RuntimeError: `dry_run=False` かつ `flux3-mlx` コマンドが PATH 上に見つからない場合。
    """
    binary = "flux3-mlx" if dry_run else shutil.which("flux3-mlx")
    if not binary:
        raise RuntimeError(
            "`flux3-mlx` CLI not found. On Apple Silicon Mac, install with:\n"
            "  uv sync --extra mac\n"
            '  # or: pip install "flux3-mlx[pup] @ git+https://github.com/felix-ab/flux3-mlx"'
        )

    cmd = build_flux3_command(
        prompt=prompt,
        output_path=output_path,
        reference_images=reference_images,
        model_tier=model_tier,
        width=width,
        height=height,
        seed=seed,
        upsample=upsample,
        binary=binary,
    )
    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)
    return cmd


def build_zimage_command(
    prompt: str,
    output_path: Path,
    lora_path: Path | None = None,
    lora_scale: float = 0.85,
    width: int = 384,
    height: int = 384,
    steps: int = 8,
    seed: int = 42,
    quantize: int = 8,
    low_ram: bool = True,
    binary: str = "mflux-generate-z-image-turbo",
) -> list[str]:
    """任意バックエンド `mflux`（Z-Image-Turbo + LoRA）用のコマンド引数リストを組み立てる。

    Args:
        prompt: 生成内容を指定するプロンプト文字列。
        output_path: 生成画像の保存先パス。
        lora_path: 適用する LoRA（`.safetensors`）のパス。不要時は `None`。
        lora_scale: LoRA の適用強度（既定 `0.85`）。
        width: 生成幅（16 の倍数かつ 128 以上）。
        height: 生成高さ（16 の倍数かつ 128 以上）。
        steps: 推論ステップ数（Z-Image-Turbo 推奨は 8）。
        seed: 乱数シード値。
        quantize: 量子化ビット数（既定 8）。
        low_ram: True の場合、省メモリ逐次オフロード（`--low-ram`）を有効にする。
        binary: 実行バイナリ名またはフルパス。`mflux-generate` の場合は `--model z-image-turbo` を自動補完する。

    Returns:
        `subprocess.run()` へそのまま渡せるコマンド引数リスト。
    """
    validate_gen_size(width)
    validate_gen_size(height)
    cmd = [
        binary,
        "--prompt",
        prompt,
        "--steps",
        str(steps),
        "--width",
        str(width),
        "--height",
        str(height),
        "--seed",
        str(seed),
        "--quantize",
        str(quantize),
        "--output",
        str(output_path),
    ]
    if binary.endswith("mflux-generate"):
        cmd.extend(["--model", "z-image-turbo"])
    if low_ram:
        cmd.append("--low-ram")
    if lora_path is not None:
        cmd.extend(["--lora-paths", str(lora_path), "--lora-scales", str(lora_scale)])
    return cmd


def generate_single_image_zimage(
    prompt: str,
    output_path: Path,
    lora_path: Path | None = None,
    lora_scale: float = 0.85,
    width: int = 384,
    height: int = 384,
    steps: int = 8,
    seed: int = 42,
    quantize: int = 8,
    low_ram: bool = True,
    dry_run: bool = False,
) -> list[str]:
    """任意バックエンド `mflux`（Z-Image-Turbo）を使って画像を 1 枚生成する。

    Args:
        prompt: 生成内容を指定するプロンプト文字列。
        output_path: 生成画像の保存先パス。
        lora_path: 適用する LoRA（`.safetensors`）のパス。不要時は `None`。
        lora_scale: LoRA の適用強度。
        width: 生成幅（16 の倍数かつ 128 以上）。
        height: 生成高さ（16 の倍数かつ 128 以上）。
        steps: 推論ステップ数。
        seed: 乱数シード値。
        quantize: 量子化ビット数。
        low_ram: True の場合、省メモリ逐次オフロードを有効にする。
        dry_run: True の場合、実コマンドを実行せずコマンドリストのみを返す。

    Returns:
        実行した（またはドライランで組み立てた）コマンド引数リスト。

    Raises:
        RuntimeError: `dry_run=False` かつ `mflux` 系バイナリが PATH 上に見つからない場合。
    """
    binary: str | None
    if dry_run:
        binary = "mflux-generate-z-image-turbo"
    else:
        binary = shutil.which("mflux-generate-z-image-turbo") or shutil.which("mflux-generate")
        if not binary:
            raise RuntimeError("`mflux` CLI not found. Install optional zimage extra on Mac:\n  uv sync --extra zimage")

    cmd = build_zimage_command(
        prompt=prompt,
        output_path=output_path,
        lora_path=lora_path,
        lora_scale=lora_scale,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        quantize=quantize,
        low_ram=low_ram,
        binary=binary,
    )
    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)
    return cmd


def format_cmd(cmd: list[str]) -> str:
    """コマンド引数リストをシェルへそのまま貼り付けられる表示用文字列へ整形する。

    Args:
        cmd: 実行コマンドの引数リスト。

    Returns:
        適切にクォートされた単一のコマンド文字列。
    """
    return shlex.join(cmd)


def generate_batch_from_yaml(
    prompts_yaml: Path,
    output_dir: Path,
    lora_path: Path | None = None,
    backend_override: Literal["flux3", "zimage"] | None = None,
    model_tier_override: str | None = None,
    bg_method: Literal["floodfill", "rembg"] = "floodfill",
    only_animations: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """プロンプト定義 YAML の全カットを一括生成し、後処理・スプライトシート化まで実行する。

    各フレームのプロンプト末尾へ YAML の `structure_guard`（鏡像防止ルール）を結合して生成し、
    `dry_run=False` 時は 1 枚ずつ `process_frame_file()` で透過正規化したうえで
    `pack_spritesheet()` により PNG・JSON・HTML プレビューを出力する。

    Args:
        prompts_yaml: バッチ生成用のプロンプト定義 YAML パス。
        output_dir: 生画像（`raw/`）・フレーム（`frames/`）・スプライトシート一式の出力先。
        lora_path: `zimage` バックエンド使用時に適用する LoRA（`.safetensors`）パス。
        backend_override: YAML の `backend` を上書きする指定（未指定時は YAML の値）。
        model_tier_override: YAML の `model_tier` を上書きする指定（未指定時は YAML の値）。
        bg_method: 背景透過アルゴリズム（`"floodfill"` または `"rembg"`）。
        only_animations: 生成対象を絞り込むアニメーション名の集合（未指定時は全件）。
        dry_run: True の場合、推論・画像処理・パッキングをスキップし検証結果とコマンド一覧のみ返す。

    Returns:
        `backend`, `frame_count`, `commands`（さらに `dry_run=False` 時は `png`, `json`, `html`）を含む結果辞書。

    Raises:
        ValueError: `backend="flux3"` なのに参照画像が 1 枚も指定されていない場合。
    """
    spec: dict[str, Any] = yaml.safe_load(prompts_yaml.read_text(encoding="utf-8"))
    char_cfg_path = Path(spec["character_config"])
    char_cfg: dict[str, Any] = yaml.safe_load(char_cfg_path.read_text(encoding="utf-8"))

    backend: str = backend_override or spec.get("backend", "flux3")
    model_tier: str = model_tier_override or spec.get("model_tier", "6bit")
    upsample: bool = bool(spec.get("upsample", False))
    output_size = int(spec.get("output_size", 120))
    gen_size = validate_gen_size(int(spec.get("gen_size", 384)))
    base_seed = int(spec.get("base_seed", 42))
    structure_guard = spec.get("structure_guard", "").strip()
    trigger = char_cfg.get("trigger_word", "")

    ref_paths = resolve_reference_images([Path(p) for p in spec.get("reference_images", [])])
    if backend == "flux3" and not ref_paths:
        raise ValueError("`reference_images` must contain at least 1 image for backend='flux3'.")

    raw_dir = output_dir / "raw"
    frames_dir = output_dir / "frames"
    if not dry_run:
        raw_dir.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)

    commands: list[list[str]] = []
    packed_anims: dict[str, dict[str, Any]] = {}

    for anim_name, anim_def in spec["animations"].items():
        if only_animations and anim_name not in only_animations:
            continue

        fps = int(anim_def.get("fps", 8))
        frame_paths: list[Path] = []

        for frame_def in anim_def["frames"]:
            fname = frame_def["name"]
            frame_prompt = frame_def["prompt"].strip()
            seed = base_seed + int(frame_def.get("seed_offset", 0))
            raw_out = raw_dir / f"{fname}.png"
            sprite_out = frames_dir / f"{fname}.png"

            if backend == "flux3":
                full_prompt = f"{frame_prompt} {structure_guard}".strip()
                cmd = generate_single_image_flux3(
                    prompt=full_prompt,
                    output_path=raw_out,
                    reference_images=ref_paths,
                    model_tier=model_tier,
                    width=gen_size,
                    height=gen_size,
                    seed=seed,
                    upsample=upsample,
                    dry_run=dry_run,
                )
            else:
                full_prompt = f"{trigger}, {frame_prompt}, {structure_guard}".strip(", ")
                cmd = generate_single_image_zimage(
                    prompt=full_prompt,
                    output_path=raw_out,
                    lora_path=lora_path,
                    lora_scale=float(spec.get("lora_scale", 0.85)),
                    width=gen_size,
                    height=gen_size,
                    steps=int(spec.get("steps", 8)),
                    seed=seed,
                    quantize=int(spec.get("quantize", 8)),
                    low_ram=True,
                    dry_run=dry_run,
                )

            commands.append(cmd)
            if not dry_run:
                process_frame_file(
                    input_path=raw_out,
                    output_path=sprite_out,
                    target_size=output_size,
                    bg_method=bg_method,
                    white_bg=False,
                    sharpen=True,
                )
            frame_paths.append(sprite_out)

        packed_anims[anim_name] = {"fps": fps, "frames": frame_paths}

    result: dict[str, Any] = {
        "backend": backend,
        "frame_count": len(commands),
        "commands": commands,
    }
    if not dry_run:
        png, js, html = pack_spritesheet(
            animations=packed_anims,
            output_dir=output_dir,
            sheet_name=f"{char_cfg['character_id']}_{output_size}px",
            frame_size=output_size,
        )
        result.update({"png": png, "json": js, "html": html})
    return result
