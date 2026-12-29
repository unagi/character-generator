# character-frame-generator

[![CI](https://github.com/unagi/character-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/unagi/character-generator/actions/workflows/ci.yml)
[![CodeQL](https://github.com/unagi/character-generator/actions/workflows/codeql.yml/badge.svg)](https://github.com/unagi/character-generator/actions/workflows/codeql.yml)
[![codecov](https://codecov.io/gh/unagi/character-generator/graph/badge.svg)](https://codecov.io/gh/unagi/character-generator)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Apple Silicon **Mac（16GB Unified Memory）** 上で、**FLUX 3 Image Klein（MLX 6-bit / マルチリファレンス）** を使い、2D ゲーム用キャラクターの多方向・アクションフレーム（**≤120×120px スクエア透過 PNG・スプライトシート**）を生成するためのツール一式です。

---

## 特長

- **Mac 16GB ローカル完結**: `flux3-mlx`（6-bit 量子化・ピークメモリ約 8.4〜9.6GB）により、16GB Mac でテキストプロンプトを変えながらカットを試行・量産できます。
- **マルチリファレンスによる構造維持（鏡像禁止）**: 最大 10 枚の多方向・アクション参照画像をそのまま渡すため、**左右非対称構造（左腰の刀・右前の着物・耳の柄など）を鏡像反転に頼らず維持**できます。
- **Retina 倍サイズ生成 → ≤120px スプライト化**: 384×384px（または 256〜512px）で破綻なく生成した直後に、自動背景透過・白フチ除去・足元 Pivot 統一・≤120×120px 縮小・スプライトシート＆HTML プレビュー出力まで一気通貫で行います。
- **動画ファイル不要**: スプライトシート PNG + JSON メタデータ + ブラウザで等倍/2倍/3倍再生できる単一 HTML プレビューアを出力します。

---

## 初回テスト実行ガイド（Mac 16GB）

リポジトリにはサンプルキャラ（ネコ侍）の厳選リファレンス 8 枚（`assets/reference/neko_samurai_refs/`）が同梱されているため、**セットアップ後すぐに Mac 上で初回生成テストができます。**

### 前提条件
- Apple Silicon Mac（M1 / M2 / M3 / M4、Unified Memory 16GB 以上）
- 空きストレージ: 10GB 以上（6-bit モデル本体は約 4.8GB）
- 以下のコマンドライン手順はすべて **macOS のターミナル（zsh / bash）** から完結します

### Step 0: `uv` のインストール（未導入の場合のみ）
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version
```

### Step 1: 環境構築（Python 3.11+ は `uv` が自動取得）
```bash
cd /path/to/character-frame-generator

# 基本ツール + Mac 用 FLUX 3 Image Klein (flux3-mlx) をインストール
uv sync --extra mac

# インストール確認（CLI ヘルプが表示されれば OK）
uv run charframe --help
```
> 他の重たいアプリ（ブラウザの大量タブや IDE 等）は初回テスト前に閉じておくと、16GB 環境でもスワップせず安定します。

### Step 2: ドライランで設定・パス・コマンドを確認
実際にモデルを動かす前に、`--dry-run` で参照画像やコマンドが正しく組み立てられるか確認します。
```bash
uv run charframe try-prompt \
  --prompt "Front view downward sword slash attack, wielding drawn silver katana with right paw, red scabbard on left hip, white background" \
  --dry-run
```

### Step 3: 単発プロンプトで初回生成テスト（推奨）
まずは 1 枚だけ生成して、Mac 16GB での速度・メモリ使用量・120px 縮小後の品質を確認します（初回のみ Hugging Face からモデルが自動ダウンロードされます）。
```bash
uv run charframe try-prompt \
  --refs assets/reference/neko_samurai_refs \
  --prompt "Left side profile view facing left, horizontal sword slash attack swinging drawn silver katana forward, red scabbard on near left hip, thick dark brown hand-drawn outline, pure solid white background, no floor shadow" \
  --model 6bit \
  --gen-size 384 \
  --size 120 \
  --seed 42 \
  --out output/try/first_test.png
```
以下 2 ファイルが出力されます：
- `output/try/first_test_raw.png` — 384×384px の生成直後画像
- `output/try/first_test.png` — 背景透過・足元統一済みの **120×120px** ゲーム用スプライト

### Step 4: プロンプト YAML からミニバッチ生成＆プレビュー確認
いきなり全カットではなく、`--only` で 1〜2 モーションだけ回してスプライトシート＆HTML プレビューを確認するのがおすすめです。
```bash
uv run charframe generate \
  --prompts configs/prompts/rpg_4dir_combat.yaml \
  --only idle_down,attack_down \
  --out output/neko_samurai_test
```
生成後、以下をブラウザで開くと 120px 等倍・2倍・3倍でアニメーション再生を確認できます：
```bash
open output/neko_samurai_test/neko_samurai_120px_preview.html
```

問題なければ `--only` を外して全カット一括生成してください。

---

## CLI コマンド一覧

| コマンド | 用途 |
| :--- | :--- |
| `uv run charframe try-prompt` | テキストプロンプトを 1 件試行し、生画像 + ≤120px 透過スプライトを出力 |
| `uv run charframe generate` | `configs/prompts/*.yaml` の全カットを一括生成し、スプライトシート + JSON + HTML プレビューを出力 |
| `uv run charframe slice` | Nanobanana 等で作った 3×3 マルチカットシートを連結成分ベースで自動分割し、リファレンス画像群を作成 |
| `uv run charframe pack` | 既存の PNG フォルダを ≤120px 透過正規化してスプライトシート + JSON + HTML プレビュー化 |
| `uv run charframe prepare-colab` | `[任意]` 将来 LoRA 学習（Colab L4+）を行う場合の ZIP バンドル生成 |

各コマンドの詳細オプションは `uv run charframe <command> --help` で確認できます。

---

## ディレクトリ構成

```text
character-frame-generator/
├── assets/
│   └── reference/
│       ├── cat_samurai_front.png           # 基準リファレンス（正面）
│       ├── cat_samurai_sheet_angles.jpg    # 多方向 3×3 シート（元素材）
│       ├── cat_samurai_sheet_actions.jpg   # アクション 3×3 シート（元素材）
│       └── neko_samurai_refs/              # FLUX 3 マルチリファレンス用（厳選8枚）
├── configs/
│   ├── characters/neko_samurai.yaml        # キャラ構造定義・シート分割設定
│   └── prompts/rpg_4dir_combat.yaml        # 生成カット一覧（プロンプト編集対象）
├── docs/
│   ├── ARCHITECTURE.md                     # アーキテクチャ・設計判断・コードマップ
│   ├── CHARACTER_ONBOARDING.md             # 新規キャラクター追加手順
│   └── OPERATIONS_AND_TROUBLESHOOTING.md   # Mac 16GB 運用・トラブルシュート・LoRA拡張
├── notebooks/
│   └── train_zimage_lora_colab.ipynb       # [任意] Colab L4+ 用 LoRA 学習ノートブック
├── src/charframe/
│   ├── cli.py                              # CLI エントリポイント
│   ├── infer_mac.py                        # FLUX 3 (flux3-mlx) / Z-Image 推論ラッパー
│   ├── slicer.py                           # マルチカットシート自動分割（連結成分方式）
│   ├── postprocess.py                      # 白背景透過・デフリンジ・足元Pivot統一・縮小
│   ├── packer.py                           # スプライトシート PNG + JSON + HTMLビューア生成
│   └── train_config.py                     # [任意] Colab 用学習設定生成
└── pyproject.toml
```

---

## メンテナンス・詳細ドキュメント

- **[CONTRIBUTING.md](CONTRIBUTING.md)** — **開発者向けガイド**（環境セットアップ、Ruff Autofix、テスト・カバレッジ、日本語 Docstring、PR 起票手順）
- **[docs/MODULES.md](docs/MODULES.md)** — **【教科書版】各 Python モジュールの処理概要・アルゴリズム解説**（入力・内部手順・出力を日本語で網羅）
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — 設計意図（なぜ FLUX 3 6-bit か、なぜ 384px→120px か）とデータフロー・JSON 仕様
- **[docs/CHARACTER_ONBOARDING.md](docs/CHARACTER_ONBOARDING.md)** — 新しいキャラクターを投入してスプライト化するまでの実務手順
- **[docs/OPERATIONS_AND_TROUBLESHOOTING.md](docs/OPERATIONS_AND_TROUBLESHOOTING.md)** — Mac 16GB 運用のコツ、よくある破綻への対処法、オプションの LoRA 拡張ガイド

### 開発・品質チェックコマンド（詳細は [CONTRIBUTING.md](CONTRIBUTING.md) を参照）
```bash
uv sync --frozen --group dev

# Autofix & 自動フォーマット
uv run ruff check --fix src tests
uv run ruff format src tests

# 品質チェック（GitHub Actions CI と同一）
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest -v --cov=charframe --cov-report=term-missing
```

---

## ライセンス

- **コード・ドキュメント**: [MIT License](LICENSE)
- **外部生成モデル**: 本リポジトリにはモデルの重みファイルは含まれていません。推論時に自動ダウンロードされるモデル本体には、各提供元のライセンスが適用されます。
  - **FLUX 3 Image Klein**: FLUX Kommunity License（非商用および年商 $5M 未満の商用利用は無料）
  - **Z-Image-Turbo**（任意バックエンド）: Apache License 2.0
