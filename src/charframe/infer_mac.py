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
    """Validate that generation size is a positive multiple of 16 (VAE 8x * patch 2x)."""
    if size < 128 or size % 16 != 0:
        raise ValueError(
            f"gen_size must be a multiple of 16 and >= 128 (got {size}). "
            "Recommended values for <=120px target sprites: 256, 384, or 512."
        )
    return size


def resolve_reference_images(refs: list[Path]) -> list[Path]:
    """Expand directories or file paths into a sorted list of reference PNG/JPG paths."""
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
    """Construct the `flux3-mlx` CLI command for FLUX 3 Image Klein."""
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
    """Run FLUX 3 Image Klein inference on Mac 16GB via `flux3-mlx`.

    Returns the exact command list executed (or printed in dry-run mode).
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
    """Construct the optional `mflux` CLI command for Z-Image-Turbo + LoRA."""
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
    """Optional secondary runner: Z-Image-Turbo via `mflux` (8-bit + low-ram offload)."""
    if dry_run:
        binary = "mflux-generate-z-image-turbo"
    else:
        binary = shutil.which("mflux-generate-z-image-turbo") or shutil.which("mflux-generate")
        if not binary:
            raise RuntimeError(
                "`mflux` CLI not found. Install optional zimage extra on Mac:\n"
                "  uv sync --extra zimage"
            )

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
    """Format a subprocess command list for readable logging / dry-run display."""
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
    """Generate all cuts defined in a prompts YAML, post-process to <=120px, and pack spritesheet."""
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
