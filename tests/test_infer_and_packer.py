"""Tests for infer_mac.py, packer.py, train_config.py, and CLI dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image
from typer.testing import CliRunner

from charframe.cli import app
from charframe.infer_mac import (
    MAX_FLUX3_REFERENCES,
    build_flux3_command,
    resolve_reference_images,
    validate_gen_size,
)
from charframe.packer import pack_spritesheet
from charframe.train_config import build_aitoolkit_config

runner = CliRunner()


def test_validate_gen_size() -> None:
    assert validate_gen_size(256) == 256
    assert validate_gen_size(384) == 384
    assert validate_gen_size(512) == 512

    with pytest.raises(ValueError, match="multiple of 16"):
        validate_gen_size(120)
    with pytest.raises(ValueError, match="multiple of 16"):
        validate_gen_size(64)


def test_resolve_reference_images_enforces_max_limit(tmp_path: Path) -> None:
    for i in range(MAX_FLUX3_REFERENCES + 1):
        Image.new("RGB", (16, 16), (255, 255, 255)).save(tmp_path / f"ref_{i:02d}.png")

    with pytest.raises(ValueError, match="at most 10"):
        resolve_reference_images([tmp_path])


def test_build_flux3_command(tmp_path: Path) -> None:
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
    )
    assert cmd[0] == "flux3-mlx"
    assert cmd.count("--image") == 2
    assert "--model" in cmd and "6bit" in cmd
    assert "--width" in cmd and "384" in cmd


def test_pack_spritesheet_outputs_png_json_html(tmp_path: Path) -> None:
    f1 = tmp_path / "f1.png"
    f2 = tmp_path / "f2.png"
    Image.new("RGBA", (120, 120), (255, 0, 0, 255)).save(f1)
    Image.new("RGBA", (120, 120), (0, 255, 0, 255)).save(f2)

    png, js, html = pack_spritesheet(
        animations={"idle": {"fps": 4, "frames": [f1, f2]}},
        output_dir=tmp_path / "out",
        sheet_name="hero_120px",
        frame_size=120,
    )
    assert png.exists() and js.exists() and html.exists()

    with Image.open(png) as sheet:
        assert sheet.size == (240, 120)

    meta = json.loads(js.read_text(encoding="utf-8"))
    assert meta["frame_size"] == 120
    assert meta["animations"]["idle"]["frame_count"] == 2
    assert meta["pivot"] == {"x": 0.5, "y": 0.95}


def test_train_config_enforces_no_flip_and_dedistill_adapter(tmp_path: Path) -> None:
    cfg_path = tmp_path / "char.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"character_id": "neko", "trigger_word": "neko", "train_resolution": 512}),
        encoding="utf-8",
    )
    ai_cfg = build_aitoolkit_config(cfg_path)
    proc = ai_cfg["config"]["process"][0]
    assert proc["datasets"][0]["flip_x"] is False
    assert proc["datasets"][0]["flip_y"] is False
    assert proc["model"]["assistant_lora_path"] == "ostris/zimage_turbo_training_adapter"


def test_cli_dry_run_commands() -> None:
    res1 = runner.invoke(app, ["try-prompt", "--prompt", "front idle", "--dry-run"])
    assert res1.exit_code == 0, res1.output
    assert "flux3-mlx" in res1.output

    res2 = runner.invoke(
        app,
        ["generate", "--prompts", "configs/prompts/rpg_4dir_combat.yaml", "--only", "idle_down", "--dry-run"],
    )
    assert res2.exit_code == 0, res2.output
    assert "Backend=flux3" in res2.output
