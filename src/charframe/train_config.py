"""[任意] Google Colab (L4 24GB 以上) 向け Z-Image-Turbo LoRA 学習設定 & ZIP生成モジュール。

処理概要:
  1. `ostris/ai-toolkit` 用の学習設定 YAML を構築する (`build_aitoolkit_config`)。
     - 8ステップ蒸留モデルの崩壊を防ぐため `ostris/zimage_turbo_training_adapter` を自動指定する。
     - 左右非対称構造（左腰の刀・右前の着物等）を守るため `flip_x: False` / `flip_y: False` を強制する。
  2. 設定 YAML とスライス済みデータセット (PNG + TXT) を 1 つの ZIP (`*_colab_bundle.zip`) に固めて出力する。
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

import yaml


def build_aitoolkit_config(
    char_config_path: Path,
    dataset_dir_in_colab: str = "/content/dataset",
    output_dir_in_colab: str = "/content/output",
    steps: int = 1200,
    lr: float = 1e-4,
    lora_rank: int = 16,
    resolution: int | None = None,
    quantize_for_l4: bool = True,
) -> dict[str, Any]:
    """Google Colab (L4 24GB 以上) 向けの `ostris/ai-toolkit` 学習設定辞書を構築する。

    主な安全ガード:
      - 8 ステップ蒸留モデルの破綻を防ぐため `ostris/zimage_turbo_training_adapter` を自動指定する。
      - 左右非対称デザイン（左腰の刀・右前の着物など）の鏡像反転を防ぐため `flip_x=False` / `flip_y=False` を強制する。

    Args:
        char_config_path: キャラクター定義 YAML ファイルのパス。
        dataset_dir_in_colab: Colab 環境内でデータセットを配置するパス。
        output_dir_in_colab: Colab 環境内で学習成果物を出力するパス。
        steps: 学習ステップ数。
        lr: 学習率（Learning Rate）。
        lora_rank: LoRA のランク（`linear` / `linear_alpha` に同値を設定）。
        resolution: 学習解像度の上書き値（未指定時は YAML の `train_resolution`、既定 512）。
        quantize_for_l4: L4 GPU (24GB) 向けにモデルとテキストエンコーダの量子化を有効にするか。

    Returns:
        `ostris/ai-toolkit` の設定 YAML へそのまま書き出せる辞書オブジェクト。
    """
    cfg: dict[str, Any] = yaml.safe_load(char_config_path.read_text(encoding="utf-8"))
    char_id = cfg["character_id"]
    trigger = cfg["trigger_word"]
    res = resolution or int(cfg.get("train_resolution", 512))

    sample_prompts = [
        f"{trigger}, front view, neutral standing pose, facing viewer, 2D chibi game sprite, white background",
        f"{trigger}, full back view, facing away, fluffy tail visible, red scabbard on left hip, white background",
        f"{trigger}, left side profile view, facing left, red katana scabbard clearly visible on near left hip, white background",
        f"{trigger}, right side profile view, facing right, horizontal sword slash attack with drawn silver katana, white background",
    ]

    return {
        "job": "extension",
        "config": {
            "name": f"{char_id}_zimage_turbo_lora",
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": output_dir_in_colab,
                    "device": "cuda:0",
                    "trigger_word": trigger,
                    "network": {
                        "type": "lora",
                        "linear": lora_rank,
                        "linear_alpha": lora_rank,
                    },
                    "save": {
                        "dtype": "bf16",
                        "save_every": 300,
                        "max_step_saves_to_keep": 3,
                    },
                    "datasets": [
                        {
                            "folder_path": dataset_dir_in_colab,
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "shuffle_tokens": False,
                            "cache_latents_to_disk": True,
                            "resolution": [res],
                            # CRITICAL: No horizontal flipping to preserve asymmetric structure
                            "flip_x": False,
                            "flip_y": False,
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "steps": steps,
                        "gradient_accumulation_steps": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": "adamw8bit",
                        "lr": lr,
                        "ema_config": {
                            "use_ema": False,
                        },
                        "dtype": "bf16",
                    },
                    "model": {
                        "name_or_path": "Tongyi-MAI/Z-Image-Turbo",
                        "arch": "zimage:turbo",
                        "quantize": quantize_for_l4,
                        "quantize_te": quantize_for_l4,
                        "low_vram": False,
                        "assistant_lora_path": "ostris/zimage_turbo_training_adapter",
                    },
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": 300,
                        "width": res,
                        "height": res,
                        "prompts": sample_prompts,
                        "neg": "",
                        "seed": 42,
                        "walk_seed": True,
                        "guidance_scale": 1.0,
                        "sample_steps": 8,
                    },
                }
            ],
        },
        "meta": {
            "name": "[name]",
            "version": "1.0",
        },
    }


def prepare_colab_bundle(
    char_config_path: Path,
    dataset_dir: Path,
    bundle_output_dir: Path,
    steps: int = 1200,
    lr: float = 1e-4,
    lora_rank: int = 16,
) -> tuple[Path, Path]:
    """学習設定 YAML とデータセット（PNG + TXT）を 1 つの Colab 用 ZIP にまとめる。

    コンタクトシート（`_contact_*.png`）は自動的に除外する。リポジトリ内に
    `notebooks/train_zimage_lora_colab.ipynb` が存在する場合は、出力ディレクトリへ並べてコピーする。

    Args:
        char_config_path: キャラクター定義 YAML ファイルのパス。
        dataset_dir: 学習用 PNG（および任意の同名 `.txt` キャプション）が置かれたディレクトリ。
        bundle_output_dir: 生成した YAML と ZIP を保存する出力先ディレクトリ。
        steps: 学習ステップ数。
        lr: 学習率（Learning Rate）。
        lora_rank: LoRA のランク値。

    Returns:
        `(yaml_path, zip_path)` の 2 要素タプル。

    Raises:
        FileNotFoundError: `dataset_dir` に学習対象の PNG ファイルが 1 枚も見つからない場合。
    """
    cfg_data = yaml.safe_load(char_config_path.read_text(encoding="utf-8"))
    char_id = cfg_data["character_id"]

    bundle_output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = bundle_output_dir / f"{char_id}_zimage_turbo.yaml"
    zip_path = bundle_output_dir / f"{char_id}_colab_bundle.zip"

    ai_cfg = build_aitoolkit_config(
        char_config_path=char_config_path,
        steps=steps,
        lr=lr,
        lora_rank=lora_rank,
    )
    yaml_path.write_text(
        yaml.safe_dump(ai_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    image_files = sorted(p for p in dataset_dir.glob("*.png") if not p.name.startswith("_contact_"))
    if not image_files:
        raise FileNotFoundError(f"No training PNG files found in {dataset_dir}")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(yaml_path, arcname="config.yaml")
        for img_path in image_files:
            zf.write(img_path, arcname=f"dataset/{img_path.name}")
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                zf.write(txt_path, arcname=f"dataset/{txt_path.name}")

    # Copy notebook next to bundle if present in repo
    repo_nb = Path("notebooks/train_zimage_lora_colab.ipynb")
    if repo_nb.exists():
        shutil.copy2(repo_nb, bundle_output_dir / repo_nb.name)

    return yaml_path, zip_path
