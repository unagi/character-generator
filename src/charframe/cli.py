"""character-frame-generator 統合 CLI（コマンドライン受付モジュール）。

処理概要:
  - ユーザーからのサブコマンド・オプションを受け取り、各処理モジュールへ委譲する薄い入口。
  - 画像処理・推論・パッキングの実ロジックは各専用モジュール側に分離している。

提供コマンド:
  - slice         : 3x3 等のマルチカットシートを個別リファレンスへ自動分割
  - try-prompt    : Mac 16GB (MLX) でプロンプトを 1 件試行し、生画像 + <=120px 透過PNGを出力
  - generate      : プロンプト定義 YAML から全カットを一括生成し、スプライトシート＆HTMLを出力
  - pack          : 既存 PNG フォルダを <=120px 透過正規化してスプライトシート化
  - prepare-colab : [任意] Colab L4+ で Z-Image-Turbo LoRA を学習するための ZIP バンドル生成
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import typer
from rich.console import Console

from charframe.infer_mac import (
    format_cmd,
    generate_batch_from_yaml,
    generate_single_image_flux3,
    generate_single_image_zimage,
)
from charframe.packer import pack_spritesheet
from charframe.postprocess import process_frame_file
from charframe.slicer import slice_sheet_to_dataset
from charframe.train_config import prepare_colab_bundle

app = typer.Typer(
    name="charframe",
    help="2D game character sprite generator for Mac 16GB (FLUX 3 Image Klein MLX multi-reference -> <=120px spritesheet)",
    no_args_is_help=True,
)
console = Console()


@app.command("slice")
def cmd_slice(
    sheet: Path = typer.Option(..., "--sheet", "-s", help="Path to multi-cut reference sheet (e.g. 3x3 PNG/JPG)"),
    char_config: Path = typer.Option(..., "--char", "-c", help="Path to character YAML config"),
    sheet_key: str = typer.Option(..., "--key", "-k", help="Sheet key in YAML (e.g. 'angles' or 'actions')"),
    out_dir: Path = typer.Option(
        Path("datasets/neko_samurai"), "--out", "-o", help="Output directory for sliced images"
    ),
    drop: str | None = typer.Option(None, "--drop", help="Comma-separated 1-based cell numbers to skip (e.g. '2,4')"),
    resolution: int | None = typer.Option(None, "--res", help="Override square size (default 512)"),
    bg_method: Literal["floodfill", "rembg"] = typer.Option("floodfill", "--bg", help="Background removal method"),
) -> None:
    """マルチカットシートを個別のリファレンス画像とキャプションへ自動分割する。

    連結成分ベースで各コマを切り出し、指定された不要コマ（`--drop`）を除外して
    PNG・`.txt` キャプション・目視検品用コンタクトシートを出力する。

    Args:
        sheet: 分割対象となるマルチカットシート画像（例: 3x3 PNG/JPG）のパス。
        char_config: キャラクター定義 YAML ファイルのパス。
        sheet_key: YAML 内の `sheets` セクションのキー名（例: `angles`, `actions`）。
        out_dir: 分割後の画像とキャプションを保存する出力先ディレクトリ。
        drop: 出力から除外する 1 始まりのセル番号（カンマ区切り、例: `"2,4"`）。
        resolution: 出力正方形サイズの上書き値（未指定時は YAML の `train_resolution`）。
        bg_method: 背景透過アルゴリズム（`"floodfill"` または `"rembg"`）。
    """
    drop_set = {int(x.strip()) for x in drop.split(",") if x.strip()} if drop else None
    saved = slice_sheet_to_dataset(
        sheet_path=sheet,
        char_config_path=char_config,
        sheet_key=sheet_key,
        output_dir=out_dir,
        resolution=resolution,
        bg_method=bg_method,
        drop_indices=drop_set,
    )
    console.print(f"[green]Sliced {len(saved)} reference images into[/green] {out_dir}")
    console.print(f"Inspect contact sheet: {out_dir / f'_contact_{sheet_key}.png'}")


@app.command("try-prompt")
def cmd_try_prompt(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Text prompt describing the desired pose/angle/action"),
    refs: list[Path] = typer.Option(
        [Path("assets/reference/neko_samurai_refs")],
        "--refs",
        "-r",
        help="Reference image file(s) or directory (up to 10 images for FLUX 3)",
    ),
    out: Path = typer.Option(Path("output/try/test_cut.png"), "--out", "-o", help="Output <=120px sprite path"),
    backend: Literal["flux3", "zimage"] = typer.Option(
        "flux3", "--backend", help="Inference backend ('flux3' or 'zimage')"
    ),
    model_tier: str = typer.Option(
        "6bit", "--model", help="FLUX 3 MLX quantization tier ('6bit' recommended for 16GB Mac, or '8bit')"
    ),
    lora: Path | None = typer.Option(
        None, "--lora", "-l", help="Optional LoRA (.safetensors) when using --backend zimage"
    ),
    size: int = typer.Option(120, "--size", help="Final square sprite size (<=120px)"),
    gen_size: int = typer.Option(384, "--gen-size", help="Inference size (multiple of 16; 256/384/512 recommended)"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    upsample: bool = typer.Option(False, "--upsample", help="Enable FLUX 3 prompt upsampler"),
    bg_method: Literal["floodfill", "rembg"] = typer.Option("floodfill", "--bg", help="Background removal method"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Validate inputs and print the command without running inference"
    ),
) -> None:
    """単発プロンプトで 1 枚生成し、生画像と <=120px 透過スプライトを出力する。

    `--dry-run` 指定時は推論や画像処理を実行せず、入力検証とコマンド表示のみを行う。

    Args:
        prompt: 生成したいポーズ・向き・アクションを表すプロンプト文字列。
        refs: 参照画像ファイルまたはディレクトリのパス一覧（FLUX 3 は最大 10 枚）。
        out: 最終的な透過スプライト PNG の出力先パス（生画像は末尾に `_raw` を付与）。
        backend: 推論バックエンド（`"flux3"` または `"zimage"`）。
        model_tier: FLUX 3 MLX の量子化ティア（16GB Mac 推奨は `"6bit"`）。
        lora: `zimage` バックエンド使用時に適用する LoRA（`.safetensors`）のパス。
        size: 最終スプライトの正方形サイズ（ピクセル）。
        gen_size: 推論時の生成解像度（16 の倍数かつ 128 以上）。
        seed: 乱数シード値。
        upsample: FLUX 3 のプロンプト自動拡張を有効にするかどうか。
        bg_method: 背景透過アルゴリズム（`"floodfill"` または `"rembg"`）。
        dry_run: True の場合、推論を実行せず組み立てたコマンドのみを表示する。
    """
    raw_path = out.with_name(f"{out.stem}_raw{out.suffix}")

    if backend == "flux3":
        cmd = generate_single_image_flux3(
            prompt=prompt,
            output_path=raw_path,
            reference_images=refs,
            model_tier=model_tier,
            width=gen_size,
            height=gen_size,
            seed=seed,
            upsample=upsample,
            dry_run=dry_run,
        )
    else:
        cmd = generate_single_image_zimage(
            prompt=prompt,
            output_path=raw_path,
            lora_path=lora,
            width=gen_size,
            height=gen_size,
            seed=seed,
            quantize=8,
            low_ram=True,
            dry_run=dry_run,
        )

    if dry_run:
        console.print("[yellow][DRY-RUN][/yellow] Command that would run on Mac:")
        console.print(format_cmd(cmd))
        return

    process_frame_file(
        input_path=raw_path,
        output_path=out,
        target_size=size,
        bg_method=bg_method,
        white_bg=False,
        sharpen=True,
    )
    console.print(f"[green]Done![/green]\n  Raw ({gen_size}px): {raw_path}\n  Sprite ({size}px): {out}")


@app.command("generate")
def cmd_generate(
    prompts_yaml: Path = typer.Option(
        Path("configs/prompts/rpg_4dir_combat.yaml"),
        "--prompts",
        "-p",
        help="Batch prompts YAML",
    ),
    out_dir: Path = typer.Option(Path("output/neko_samurai"), "--out", "-o", help="Output directory"),
    backend: Literal["flux3", "zimage"] | None = typer.Option(None, "--backend", help="Override backend from YAML"),
    model_tier: str | None = typer.Option(None, "--model", help="Override FLUX 3 model tier (e.g. '6bit', '8bit')"),
    lora: Path | None = typer.Option(None, "--lora", "-l", help="Optional LoRA (.safetensors) for zimage backend"),
    only: str | None = typer.Option(
        None, "--only", help="Comma-separated animation names to run (e.g. 'idle_down,attack_left')"
    ),
    bg_method: Literal["floodfill", "rembg"] = typer.Option("floodfill", "--bg", help="Background removal method"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Validate YAML & references and print commands without running inference"
    ),
) -> None:
    """プロンプト定義 YAML から全カットを一括生成し、スプライトシート一式を出力する。

    `--only` で一部アニメーションのみに絞り込んで試行でき、`--dry-run` で実行前に
    YAML 設定・参照画像・先頭コマンドを検証できる。

    Args:
        prompts_yaml: アニメーションと各フレームのプロンプトを定義した YAML のパス。
        out_dir: 生画像・フレーム画像・スプライトシート一式を出力するディレクトリ。
        backend: YAML の `backend` 設定を上書きする値（`"flux3"` または `"zimage"`）。
        model_tier: YAML の `model_tier` 設定を上書きする値（例: `"6bit"`, `"8bit"`）。
        lora: `zimage` バックエンド使用時に適用する LoRA（`.safetensors`）のパス。
        only: 実行対象を絞り込むアニメーション名（カンマ区切り、例: `"idle_down,attack_left"`）。
        bg_method: 背景透過アルゴリズム（`"floodfill"` または `"rembg"`）。
        dry_run: True の場合、推論を実行せず検証と先頭コマンド表示のみを行う。
    """
    only_set = {x.strip() for x in only.split(",") if x.strip()} if only else None
    res = generate_batch_from_yaml(
        prompts_yaml=prompts_yaml,
        output_dir=out_dir,
        lora_path=lora,
        backend_override=backend,
        model_tier_override=model_tier,
        bg_method=bg_method,
        only_animations=only_set,
        dry_run=dry_run,
    )
    if dry_run:
        console.print(f"[yellow][DRY-RUN][/yellow] Backend={res['backend']}, Frames={res['frame_count']}")
        console.print("First command:")
        console.print(format_cmd(res["commands"][0]))
        return

    console.print(
        f"[green]Spritesheet generated ({res['frame_count']} frames):[/green]\n"
        f"  PNG: {res['png']}\n"
        f"  JSON: {res['json']}\n"
        f"  Preview: {res['html']}"
    )


@app.command("pack")
def cmd_pack(
    input_dir: Path = typer.Option(..., "--input", "-i", help="Directory containing raw or transparent PNG frames"),
    out_dir: Path = typer.Option(Path("output/packed"), "--out", "-o", help="Output directory"),
    size: int = typer.Option(120, "--size", help="Final square frame size (<=120px)"),
    fps: int = typer.Option(8, "--fps", help="Default preview FPS"),
    name: str = typer.Option("spritesheet", "--name", help="Output spritesheet base name"),
    bg_method: Literal["floodfill", "rembg"] = typer.Option("floodfill", "--bg", help="Background removal method"),
) -> None:
    """既存 PNG フォルダを透過正規化し、スプライトシート・JSON・HTML プレビューを生成する。

    コンタクトシート（`_contact_*.png`）は自動除外し、ファイル名の先頭 2 要素
    （`_` 区切り、例: `idle_down_01.png` → `idle_down`）でアニメーション単位にグルーピングする。

    Args:
        input_dir: 入力 PNG ファイル群が格納されたディレクトリ。
        out_dir: 正規化フレームおよびスプライトシート一式の出力先ディレクトリ。
        size: 各フレームの正方形サイズ（ピクセル）。
        fps: HTML プレビューおよび JSON に記録する既定 FPS。
        name: 出力ファイル（PNG / JSON / HTML）のベース名。
        bg_method: 背景透過アルゴリズム（`"floodfill"` または `"rembg"`）。

    Raises:
        typer.BadParameter: `input_dir` に対象の PNG ファイルが 1 件も存在しない場合。
    """
    raw_files = sorted(p for p in input_dir.glob("*.png") if not p.name.startswith("_contact_"))
    if not raw_files:
        raise typer.BadParameter(f"No PNG files found in {input_dir}")

    norm_dir = out_dir / "frames"
    grouped: dict[str, dict[str, Any]] = {}

    for p in raw_files:
        out_frame = norm_dir / p.name
        process_frame_file(p, out_frame, target_size=size, bg_method=bg_method, white_bg=False)
        parts = p.stem.split("_")
        group_key = "_".join(parts[:2]) if len(parts) >= 2 else "all"
        grouped.setdefault(group_key, {"fps": fps, "frames": []})
        grouped[group_key]["frames"].append(out_frame)

    png, js, html = pack_spritesheet(grouped, output_dir=out_dir, sheet_name=name, frame_size=size)
    console.print(
        f"[green]Packed {len(raw_files)} frames ({size}x{size}px):[/green]\n"
        f"  PNG: {png}\n"
        f"  JSON: {js}\n"
        f"  Preview: {html}"
    )


@app.command("prepare-colab")
def cmd_prepare_colab(
    char_config: Path = typer.Option(..., "--char", "-c", help="Path to character YAML config"),
    dataset_dir: Path = typer.Option(..., "--dataset", "-d", help="Directory containing sliced PNG+TXT dataset"),
    out_dir: Path = typer.Option(
        Path("output/colab_bundle"), "--out", "-o", help="Output directory for Colab ZIP + YAML"
    ),
    steps: int = typer.Option(1200, "--steps", help="Training steps"),
    lr: float = typer.Option(1e-4, "--lr", help="Learning rate"),
    rank: int = typer.Option(16, "--rank", help="LoRA rank"),
) -> None:
    """[任意] Google Colab (L4+) で Z-Image-Turbo LoRA を学習するための ZIP バンドルを作成する。

    Args:
        char_config: キャラクター定義 YAML ファイルのパス。
        dataset_dir: `slice` で作成した学習用データセット（PNG + TXT）のディレクトリ。
        out_dir: 学習設定 YAML と Colab 用 ZIP の出力先ディレクトリ。
        steps: LoRA 学習ステップ数。
        lr: 学習率（Learning Rate）。
        rank: LoRA のランク値。
    """
    yaml_path, zip_path = prepare_colab_bundle(
        char_config_path=char_config,
        dataset_dir=dataset_dir,
        bundle_output_dir=out_dir,
        steps=steps,
        lr=lr,
        lora_rank=rank,
    )
    console.print(f"[green]Colab bundle ready:[/green] {zip_path}")
    console.print(f"Config YAML: {yaml_path}")


if __name__ == "__main__":
    app()
