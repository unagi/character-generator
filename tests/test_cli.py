"""cli.py の単体・結合テスト（全サブコマンドの正常系・ドライラン・エラー系）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from charframe.cli import app

runner = CliRunner()


def _save_dummy_sprite(path: Path) -> None:
    """白背景に矩形を描いたテスト用 PNG 画像を保存するヘルパー。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 48, 48], fill=(90, 130, 170), outline=(30, 20, 15), width=2)
    img.save(path)


def test_cli_try_prompt_dry_run_flux3_and_zimage() -> None:
    """`try-prompt --dry-run` が `flux3` / `zimage` 両バックエンドのコマンドを表示することを検証する。"""
    res_flux3 = runner.invoke(app, ["try-prompt", "--prompt", "front idle", "--dry-run"])
    assert res_flux3.exit_code == 0, res_flux3.output
    assert "flux3-mlx" in res_flux3.output

    res_zimage = runner.invoke(app, ["try-prompt", "--prompt", "front idle", "--backend", "zimage", "--dry-run"])
    assert res_zimage.exit_code == 0, res_zimage.output
    assert "mflux-generate-z-image-turbo" in res_zimage.output


def test_cli_try_prompt_executes_postprocess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`try-prompt` の本実行時に推論結果へ後処理が適用され、最終スプライト PNG が出力されることを検証する。"""

    def _fake_flux3(**kwargs: Any) -> list[str]:
        _save_dummy_sprite(kwargs["output_path"])
        return ["flux3-mlx"]

    monkeypatch.setattr("charframe.cli.generate_single_image_flux3", _fake_flux3)

    out_png = tmp_path / "try" / "hero.png"
    res = runner.invoke(app, ["try-prompt", "--prompt", "front idle", "--out", str(out_png), "--size", "64"])
    assert res.exit_code == 0, res.output
    assert out_png.exists()
    assert "Done!" in res.output


def test_cli_generate_dry_run_and_non_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`generate` コマンドのドライラン（リポジトリ設定）と本実行結果表示（モック）を検証する。"""
    res_dry = runner.invoke(
        app,
        ["generate", "--prompts", "configs/prompts/rpg_4dir_combat.yaml", "--only", "idle_down", "--dry-run"],
    )
    assert res_dry.exit_code == 0, res_dry.output
    assert "Backend=flux3" in res_dry.output

    def _fake_batch(**kwargs: Any) -> dict[str, Any]:
        return {
            "backend": "flux3",
            "frame_count": 2,
            "commands": [["flux3-mlx"]],
            "png": tmp_path / "sheet.png",
            "json": tmp_path / "sheet.json",
            "html": tmp_path / "sheet_preview.html",
        }

    monkeypatch.setattr("charframe.cli.generate_batch_from_yaml", _fake_batch)
    res_exec = runner.invoke(app, ["generate", "--prompts", "configs/prompts/rpg_4dir_combat.yaml"])
    assert res_exec.exit_code == 0, res_exec.output
    assert "Spritesheet generated (2 frames)" in res_exec.output


def test_cli_slice_command(tmp_path: Path) -> None:
    """`slice` コマンドがシート分割と `--drop` 除外を行い、結果メッセージを表示することを検証する。"""
    sheet = Image.new("RGB", (200, 200), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([25, 25, 75, 75], fill=(100, 160, 100), outline=(30, 20, 15), width=3)
    draw.rectangle([125, 25, 175, 75], fill=(160, 80, 80), outline=(30, 20, 15), width=3)
    sheet_path = tmp_path / "sheet.png"
    sheet.save(sheet_path)

    char_cfg = {
        "character_id": "cli_char",
        "trigger_word": "cli_char",
        "base_description": "2D sprite",
        "train_resolution": 64,
        "sheets": {
            "demo": {
                "rows": 1,
                "cols": 2,
                "cells": [
                    {"name": "c1", "caption": "front"},
                    {"name": "c2", "caption": "back"},
                ],
            }
        },
    }
    cfg_path = tmp_path / "char.yaml"
    cfg_path.write_text(yaml.safe_dump(char_cfg), encoding="utf-8")

    out_dir = tmp_path / "sliced"
    res = runner.invoke(
        app,
        [
            "slice",
            "--sheet",
            str(sheet_path),
            "--char",
            str(cfg_path),
            "--key",
            "demo",
            "--out",
            str(out_dir),
            "--drop",
            "2",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Sliced 1 reference images" in res.output
    assert (out_dir / "c1.png").exists()
    assert not (out_dir / "c2.png").exists()


def test_cli_pack_command_and_empty_dir_error(tmp_path: Path) -> None:
    """`pack` コマンドが PNG 群をグルーピングしてシート化し、空フォルダ時はエラー終了することを検証する。"""
    in_dir = tmp_path / "raw_frames"
    _save_dummy_sprite(in_dir / "idle_down_01.png")
    _save_dummy_sprite(in_dir / "single.png")
    _save_dummy_sprite(in_dir / "_contact_ignore.png")

    out_dir = tmp_path / "packed"
    res = runner.invoke(app, ["pack", "--input", str(in_dir), "--out", str(out_dir), "--size", "64", "--name", "hero"])
    assert res.exit_code == 0, res.output
    assert "Packed 2 frames" in res.output
    assert (out_dir / "hero.png").exists()
    assert (out_dir / "hero.json").exists()
    assert (out_dir / "hero_preview.html").exists()

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    res_err = runner.invoke(app, ["pack", "--input", str(empty_dir), "--out", str(tmp_path / "out_err")])
    assert res_err.exit_code != 0


def test_cli_prepare_colab_command(tmp_path: Path) -> None:
    """`prepare-colab` コマンドが YAML と Colab 用 ZIP を生成し、出力パスを表示することを検証する。"""
    cfg_path = tmp_path / "char.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"character_id": "neko", "trigger_word": "neko", "train_resolution": 256}),
        encoding="utf-8",
    )
    dataset_dir = tmp_path / "dataset"
    _save_dummy_sprite(dataset_dir / "front.png")
    (dataset_dir / "front.txt").write_text("neko, front\n", encoding="utf-8")

    out_dir = tmp_path / "colab"
    res = runner.invoke(
        app,
        ["prepare-colab", "--char", str(cfg_path), "--dataset", str(dataset_dir), "--out", str(out_dir)],
    )
    assert res.exit_code == 0, res.output
    assert "Colab bundle ready" in res.output
    assert (out_dir / "neko_colab_bundle.zip").exists()
