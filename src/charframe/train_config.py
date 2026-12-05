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
    """Build an ostris/ai-toolkit config targeting Z-Image-Turbo on Colab L4 (24GB) or higher.

    Key safeguards:
    - Uses `ostris/zimage_turbo_training_adapter` so 8-step distillation does not break.
    - Forces `flip_x: false` so asymmetric character structure (left-hip katana, migimae kimono,
      ear patches) is strictly preserved without mirror contamination.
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
    """Write ai-toolkit YAML and package dataset + config into a single Colab-ready ZIP."""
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

    image_files = sorted(
        p for p in dataset_dir.glob("*.png") if not p.name.startswith("_contact_")
    )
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
