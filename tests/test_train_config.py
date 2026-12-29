"""train_config.py の単体テスト（ai-toolkit 学習設定生成・Colab ZIP バンドル作成）。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import yaml
from PIL import Image

from charframe.train_config import build_aitoolkit_config, prepare_colab_bundle


def test_train_config_enforces_no_flip_and_dedistill_adapter(tmp_path: Path) -> None:
    """左右反転の禁止（`flip_x/flip_y=False`）と蒸留学習アダプタの自動設定が強制されることを検証する。"""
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


def test_prepare_colab_bundle_creates_yaml_zip_and_copies_notebook(tmp_path: Path) -> None:
    """学習設定 YAML とデータセット PNG/TXT が ZIP に梱包され、コンタクトシートが除外されることを検証する。"""
    cfg_path = tmp_path / "char.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"character_id": "neko", "trigger_word": "neko", "train_resolution": 512}),
        encoding="utf-8",
    )
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    Image.new("RGB", (32, 32), (255, 255, 255)).save(dataset_dir / "front.png")
    (dataset_dir / "front.txt").write_text("neko, front view\n", encoding="utf-8")
    Image.new("RGB", (32, 32), (255, 255, 255)).save(dataset_dir / "back.png")
    # コンタクトシートは学習データから除外されること
    Image.new("RGB", (32, 32), (255, 255, 255)).save(dataset_dir / "_contact_angles.png")

    out_dir = tmp_path / "bundle"
    yaml_path, zip_path = prepare_colab_bundle(
        char_config_path=cfg_path,
        dataset_dir=dataset_dir,
        bundle_output_dir=out_dir,
        steps=600,
        lr=2e-4,
        lora_rank=8,
    )

    assert yaml_path.exists()
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert names == {"config.yaml", "dataset/front.png", "dataset/front.txt", "dataset/back.png"}

    # リポジトリの Colab ノートブックが存在する環境では隣にコピーされること
    if Path("notebooks/train_zimage_lora_colab.ipynb").exists():
        assert (out_dir / "train_zimage_lora_colab.ipynb").exists()


def test_prepare_colab_bundle_raises_when_no_pngs(tmp_path: Path) -> None:
    """学習用 PNG が 1 枚も存在しないディレクトリを指定したときに `FileNotFoundError` となることを検証する。"""
    cfg_path = tmp_path / "char.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"character_id": "neko", "trigger_word": "neko"}),
        encoding="utf-8",
    )
    empty_dataset = tmp_path / "empty_dataset"
    empty_dataset.mkdir()
    Image.new("RGB", (32, 32), (255, 255, 255)).save(empty_dataset / "_contact_only.png")

    with pytest.raises(FileNotFoundError, match="No training PNG files found"):
        prepare_colab_bundle(
            char_config_path=cfg_path,
            dataset_dir=empty_dataset,
            bundle_output_dir=tmp_path / "out",
        )
