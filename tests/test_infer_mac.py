"""infer_mac.py の単体テスト（解像度検証・参照展開・コマンド構築・推論ラッパー・バッチ生成）。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image, ImageDraw

from charframe.infer_mac import (
    MAX_FLUX3_REFERENCES,
    build_flux3_command,
    build_zimage_command,
    format_cmd,
    generate_batch_from_yaml,
    generate_single_image_flux3,
    generate_single_image_zimage,
    resolve_reference_images,
    validate_gen_size,
)


def _save_dummy_sprite(path: Path) -> None:
    """白背景に矩形を描いたダミー入力画像を保存するテスト用ヘルパー。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 48, 48], fill=(100, 140, 180), outline=(30, 20, 15), width=2)
    img.save(path)


def test_validate_gen_size() -> None:
    """128 以上かつ 16 の倍数のみ許可され、違反値は `ValueError` となることを検証する。"""
    assert validate_gen_size(256) == 256
    assert validate_gen_size(384) == 384
    assert validate_gen_size(512) == 512

    with pytest.raises(ValueError, match="multiple of 16"):
        validate_gen_size(120)
    with pytest.raises(ValueError, match="multiple of 16"):
        validate_gen_size(64)


def test_resolve_reference_images_enforces_max_limit(tmp_path: Path) -> None:
    """参照画像が上限（10 枚）を超えた場合に `ValueError` となることを検証する。"""
    for i in range(MAX_FLUX3_REFERENCES + 1):
        Image.new("RGB", (16, 16), (255, 255, 255)).save(tmp_path / f"ref_{i:02d}.png")

    with pytest.raises(ValueError, match="at most 10"):
        resolve_reference_images([tmp_path])


def test_resolve_reference_images_missing_path_raises(tmp_path: Path) -> None:
    """存在しない参照画像パスを指定した場合に `FileNotFoundError` となることを検証する。"""
    with pytest.raises(FileNotFoundError, match="Reference image not found"):
        resolve_reference_images([tmp_path / "does_not_exist.png"])


def test_build_flux3_command_with_and_without_upsample(tmp_path: Path) -> None:
    """`build_flux3_command` が参照画像・モデル・サイズ・`--upsample` を正しく組み立てることを検証する。"""
    ref1 = tmp_path / "r1.png"
    ref2 = tmp_path / "r2.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(ref1)
    Image.new("RGB", (16, 16), (255, 255, 255)).save(ref2)

    cmd = build_flux3_command(
        prompt="front view slash",
        output_path=tmp_path / "out.png",
        reference_images=[ref1, ref2],
        model_tier="6bit",
        width=384,
        height=384,
        seed=99,
        upsample=True,
    )
    assert cmd[0] == "flux3-mlx"
    assert cmd.count("--image") == 2
    assert "--model" in cmd and "6bit" in cmd
    assert "--width" in cmd and "384" in cmd
    assert "--upsample" in cmd
    assert "flux3-mlx" in format_cmd(cmd)


def test_generate_single_image_flux3_executes_subprocess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`dry_run=False` 時に `flux3-mlx` バイナリを解決し、`subprocess.run` を呼び出すことを検証する。"""
    ref = tmp_path / "ref.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(ref)
    out = tmp_path / "nested" / "out.png"

    ran: list[list[str]] = []

    def _fake_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[bytes]:
        assert check is True
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("charframe.infer_mac.shutil.which", lambda name: "/usr/local/bin/flux3-mlx")
    monkeypatch.setattr("charframe.infer_mac.subprocess.run", _fake_run)

    cmd = generate_single_image_flux3(
        prompt="front idle",
        output_path=out,
        reference_images=[ref],
        dry_run=False,
    )
    assert out.parent.exists()
    assert ran == [cmd]
    assert cmd[0] == "/usr/local/bin/flux3-mlx"


def test_generate_single_image_flux3_missing_binary_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`flux3-mlx` が PATH 上に見つからない場合に案内付き `RuntimeError` となることを検証する。"""
    monkeypatch.setattr("charframe.infer_mac.shutil.which", lambda name: None)

    with pytest.raises(RuntimeError, match="flux3-mlx"):
        generate_single_image_flux3(
            prompt="front idle",
            output_path=tmp_path / "out.png",
            reference_images=[],
            dry_run=False,
        )


def test_build_zimage_command_options(tmp_path: Path) -> None:
    """`build_zimage_command` が `mflux-generate` 向け `--model`・`--low-ram`・LoRA 引数を正しく組み立てることを検証する。"""
    lora = tmp_path / "neko.safetensors"
    cmd_with_lora = build_zimage_command(
        prompt="neko idle",
        output_path=tmp_path / "out.png",
        lora_path=lora,
        lora_scale=0.8,
        low_ram=True,
        binary="/opt/bin/mflux-generate",
    )
    assert "--model" in cmd_with_lora and "z-image-turbo" in cmd_with_lora
    assert "--low-ram" in cmd_with_lora
    assert "--lora-paths" in cmd_with_lora and str(lora) in cmd_with_lora
    assert "--lora-scales" in cmd_with_lora and "0.8" in cmd_with_lora

    cmd_plain = build_zimage_command(
        prompt="neko idle",
        output_path=tmp_path / "out2.png",
        lora_path=None,
        low_ram=False,
        binary="mflux-generate-z-image-turbo",
    )
    assert "--model" not in cmd_plain
    assert "--low-ram" not in cmd_plain
    assert "--lora-paths" not in cmd_plain


def test_generate_single_image_zimage_dry_run_exec_and_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`generate_single_image_zimage` のドライラン・実実行（モック）・バイナリ未検出エラーを検証する。"""
    dry_cmd = generate_single_image_zimage(
        prompt="neko idle",
        output_path=tmp_path / "dry.png",
        dry_run=True,
    )
    assert dry_cmd[0] == "mflux-generate-z-image-turbo"

    ran: list[list[str]] = []

    def _fake_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[bytes]:
        assert check is True
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(
        "charframe.infer_mac.shutil.which",
        lambda name: "/usr/local/bin/mflux-generate" if name == "mflux-generate" else None,
    )
    monkeypatch.setattr("charframe.infer_mac.subprocess.run", _fake_run)

    out = tmp_path / "sub" / "real.png"
    real_cmd = generate_single_image_zimage(prompt="neko idle", output_path=out, dry_run=False)
    assert out.parent.exists()
    assert ran == [real_cmd]
    assert "--model" in real_cmd

    monkeypatch.setattr("charframe.infer_mac.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="mflux"):
        generate_single_image_zimage(prompt="neko idle", output_path=out, dry_run=False)


def test_generate_batch_from_yaml_flux3_requires_refs(tmp_path: Path) -> None:
    """`backend="flux3"` なのに参照画像が空の YAML を渡した場合に `ValueError` となることを検証する。"""
    char_yaml = tmp_path / "char.yaml"
    char_yaml.write_text(yaml.safe_dump({"character_id": "neko", "trigger_word": "neko"}), encoding="utf-8")
    prompts_yaml = tmp_path / "prompts.yaml"
    prompts_yaml.write_text(
        yaml.safe_dump(
            {
                "character_config": str(char_yaml),
                "backend": "flux3",
                "reference_images": [],
                "animations": {"idle": {"fps": 6, "frames": [{"name": "idle_01", "prompt": "idle"}]}},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="at least 1 image"):
        generate_batch_from_yaml(prompts_yaml=prompts_yaml, output_dir=tmp_path / "out", dry_run=True)


def test_generate_batch_from_yaml_zimage_dry_run(tmp_path: Path) -> None:
    """`backend_override="zimage"` でトリガーワード結合と `only_animations` 絞り込みが機能することを検証する。"""
    char_yaml = tmp_path / "char.yaml"
    char_yaml.write_text(yaml.safe_dump({"character_id": "neko", "trigger_word": "neko_trig"}), encoding="utf-8")
    prompts_yaml = tmp_path / "prompts.yaml"
    prompts_yaml.write_text(
        yaml.safe_dump(
            {
                "character_config": str(char_yaml),
                "structure_guard": "white background",
                "animations": {
                    "idle": {"fps": 6, "frames": [{"name": "idle_01", "prompt": "standing"}]},
                    "attack": {"fps": 8, "frames": [{"name": "atk_01", "prompt": "slashing"}]},
                },
            }
        ),
        encoding="utf-8",
    )

    res = generate_batch_from_yaml(
        prompts_yaml=prompts_yaml,
        output_dir=tmp_path / "out",
        backend_override="zimage",
        only_animations={"attack"},
        dry_run=True,
    )
    assert res["backend"] == "zimage"
    assert res["frame_count"] == 1
    assert "neko_trig, slashing, white background" in res["commands"][0]


def test_generate_batch_from_yaml_executes_full_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`dry_run=False` 時に推論→後処理→スプライトシート生成まで一貫して完了することを検証する。"""
    ref = tmp_path / "ref.png"
    _save_dummy_sprite(ref)

    char_yaml = tmp_path / "char.yaml"
    char_yaml.write_text(yaml.safe_dump({"character_id": "neko", "trigger_word": "neko"}), encoding="utf-8")
    prompts_yaml = tmp_path / "prompts.yaml"
    prompts_yaml.write_text(
        yaml.safe_dump(
            {
                "character_config": str(char_yaml),
                "backend": "flux3",
                "output_size": 64,
                "gen_size": 256,
                "reference_images": [str(ref)],
                "structure_guard": "white background",
                "animations": {
                    "idle": {"fps": 6, "frames": [{"name": "idle_01", "prompt": "front idle"}]},
                },
            }
        ),
        encoding="utf-8",
    )

    def _fake_flux3(**kwargs: Any) -> list[str]:
        _save_dummy_sprite(kwargs["output_path"])
        return ["flux3-mlx", "--out", str(kwargs["output_path"])]

    monkeypatch.setattr("charframe.infer_mac.generate_single_image_flux3", _fake_flux3)

    out_dir = tmp_path / "out"
    res = generate_batch_from_yaml(prompts_yaml=prompts_yaml, output_dir=out_dir, dry_run=False)

    assert res["frame_count"] == 1
    assert res["png"].exists()
    assert res["json"].exists()
    assert res["html"].exists()
