# モジュール別 処理概要ガイド（教科書版）

本リポジトリを構成する Python モジュール（`src/charframe/` 配下）について、**「何を受け取り、内部でどのような手順で処理し、何を出力するか」** を処理単位ごとに日本語で解説しています。

コード改修・デバッグ・機能追加を行う際の地図として利用してください。

---

## 全体構成マップ

| モジュール | 一言での役割 | 主な入力 | 主な出力 |
| :--- | :--- | :--- | :--- |
| [cli.py](../src/charframe/cli.py) | コマンドライン受付（入口） | CLI 引数・オプション | 各モジュール呼び出し・端末表示 |
| [slicer.py](../src/charframe/slicer.py) | 3×3 等のシート自動分割 | シート画像 + キャラ YAML | 単体リファレンス PNG + `.txt` + 検品シート |
| [infer_mac.py](../src/charframe/infer_mac.py) | Mac 16GB 画像生成ランナー | プロンプト + 参照画像群 | 生成直後の生画像（384×384px 等） |
| [postprocess.py](../src/charframe/postprocess.py) | 透過・足元揃え・≤120px 縮小 | 生画像 PNG | ゲーム用透過スクエア PNG（≤120px） |
| [packer.py](../src/charframe/packer.py) | スプライトシート＆HTML生成 | 正規化済み PNG 群 | `spritesheet.png` + `.json` + `_preview.html` |
| [train_config.py](../src/charframe/train_config.py) | `[任意]` Colab LoRA 学習準備 | データセット + キャラ YAML | `ai-toolkit` YAML + Colab 用 ZIP |

---

## 1. `cli.py` — コマンドライン受付（エントリポイント）

### 役割
ユーザー（または自動化スクリプト）からのコマンドライン入力を受け取り、引数チェックを行ったうえで各処理モジュールへ振り分けます。**画像処理や推論のロジック自体は持たない**薄いラッパー設計です。

### 提供サブコマンドと委譲先
1. `charframe slice` → `slicer.slice_sheet_to_dataset()`
2. `charframe try-prompt` → `infer_mac.generate_single_image_flux3()`（または `zimage`）→ `postprocess.process_frame_file()`
3. `charframe generate` → `infer_mac.generate_batch_from_yaml()`（内部で生成 → 後処理 → パッキングまで連続実行）
4. `charframe pack` → `postprocess.process_frame_file()` → `packer.pack_spritesheet()`
5. `charframe prepare-colab` → `train_config.prepare_colab_bundle()`

---

## 2. `slicer.py` — マルチカットシート自動分割

### 役割
外部ツール（Nanobanana 等）で生成した「3×3 グリッドのキャラクターシート（1枚に9ポーズ並んだ画像）」を、**隣のコマのゴミを混ぜず・武器の切っ先も切らずに** 1 コマずつ切り出します。

### 内部処理アルゴリズム（なぜ単純な等分クロップではないか）
単純に画像を縦横 3 等分で切ると、攻撃モーションで伸びた刀の先端が隣のセルにはみ出て切断されたり、逆に隣のセルにゴミとして混入したりします。これを防ぐため、以下の 4 段階で処理します。

1. **シート全体の背景透過**: `postprocess.remove_background()` でシート全体の白背景を透明化します。
2. **8近傍連結成分の抽出（`_extract_connected_components`）**: 透明でないピクセルの塊（連結成分）を幅優先探索（BFS）でラベル付けし、各塊の面積・重心・バウンディングボックスを計算します。
3. **セルへの帰属判定（`_segment_sheet_cells`）**:
   - 面積が一定範囲（全体の 0.4%〜22%）の大きな塊を「キャラクター本体」とみなし、重心座標から 3×3 グリッドのどのセルに属するか決定します。
   - 本体に繋がっていない小さな塊（斬撃エフェクトの弧など）は、バウンディングボックス間距離が最も近い本体へ自動統合します。
4. **個別正規化 & 検品用コンタクトシート出力**:
   - 各セルに所属するピクセルだけを抜き出し、`postprocess.normalize_sprite()` で `512×512` 純白背景に整えて保存します。
   - 全セルを一覧表示した `_contact_<key>.png` を出力し、`--drop` で除外すべき破綻コマを目視発見できるようにします。

---

## 3. `infer_mac.py` — Mac 16GB (MLX) 推論ランナー

### 役割
Apple Silicon Mac（16GB Unified Memory）上で、**FLUX 3 Image Klein (`flux3-mlx`)** をサブプロセスとして呼び出し、マルチリファレンス＋テキストプロンプトから画像を生成します（任意で `mflux` による Z-Image-Turbo + LoRA 推論も切替可能）。

### 内部処理の流れ
1. **入力バリデーション（`validate_gen_size`, `resolve_reference_images`）**:
   - 生成解像度が **16 の倍数かつ 128 以上** であることを検証します（VAE 8倍 × パッチ 2倍の制約違反を事前防止）。
   - 参照画像パス（フォルダまたは個別ファイル）を展開し、FLUX 3 の上限である **最大 10 枚** を超えていないか検証します。
2. **コマンド構築（`build_flux3_command`）**:
   - `flux3-mlx --image <ref1> --image <ref2> ... "<prompt>" --model 6bit --width 384 --height 384 --seed <seed> --out <raw.png>` の形式で CLI コマンドを組み立てます。
   - `--dry-run` 指定時はサブプロセスを実行せず、組み立てたコマンド文字列をそのまま返却・表示します。
3. **バッチ制御（`generate_batch_from_yaml`）**:
   - `configs/prompts/*.yaml` を読み込み、全カット共通の `structure_guard`（左右非対称の構造維持ルール）を各フレームのプロンプト末尾に結合して順次生成します。
   - 1 枚生成するたびに即座に `postprocess.process_frame_file()` で ≤120px 透過 PNG 化し、全アニメーション完了後に `packer.pack_spritesheet()` でシート化します。

---

## 4. `postprocess.py` — 透過・デフリンジ・足元統一・縮小

### 役割
拡散モデルが生成した白背景画像（384×384px 等）を、ゲームエンジンにそのまま組み込める **「背景透過済み・白フチなし・足元位置統一・≤120×120px スクエア PNG」** に仕上げます。

### 内部処理アルゴリズム
1. **外周フラッドフィルによる白背景透過（`remove_white_background`）**:
   - **重要ポイント**: 単純に「白いピクセルを全部透明にする」と、キャラクターの白い顔や白い足まで消えてしまいます。
   - そのため、画像の **外周 4 辺から連結している「高輝度かつ低彩度」の領域だけ** を BFS（幅優先探索）で塗りつぶして透明化します。太い茶色のアウトラインが壁になり、キャラ内部の白は完全に保護されます。
   - ※輝度計算はオーバーフロー防止のため `int32` で行います。
2. **エッジ 1px のデフリンジ（白フチ除去）**:
   - 透明領域に隣接する 1 ピクセル外周（アンチエイリアス境界）について、白背景の混ざり込みをアルファ減衰＋RGB 色分離で除去し、暗いゲーム背景に置いたときの白い縁取りを防ぎます。
3. **足元基準（Pivot / Footline）アラインメント & リサイズ（`normalize_sprite`）**:
   - 不透明ピクセルのバウンディングボックスを切り出し、ターゲット正方形（例: `120×120`）の **84%（`fill_ratio`）** に収まるようアスペクト比維持で Lanczos 縮小します。
   - 縮小後のボケを防ぐため、RGB チャンネルのみに軽いアンシャープマスクを適用します（アルファチャンネルは滑らかなまま保持）。
   - X 方向は中央、Y 方向は **キャンバス下端から 5% 上（`foot_margin_ratio`）の接地ライン** に全フレームを揃えて配置します。

---

## 5. `packer.py` — スプライトシート & プレビュー HTML 生成

### 役割
正規化済みの単体フレーム群を 1 枚のスプライトシート画像と JSON メタデータにまとめ、動画ファイルを作らずにアニメーション確認できる HTML プレビューアを生成します。

### 内部処理の流れ
1. **グリッド計算**: アニメーション数を行数（`rows`）、最大フレーム数を列数（`columns`）とした透過キャンバス（`columns * frame_size` × `rows * frame_size`）を作成します。
2. **貼り付け & メタデータ構築**: 各アニメーションを 1 行ずつ左上から順番に貼り付け、フレームごとの `(x, y, w, h)`・`fps`・`pivot: {x: 0.5, y: 0.95}` を JSON に記録します。
3. **スタンドアロン HTML 生成（`_build_preview_html`）**: `<canvas>` + JavaScript でスプライトシートを読み込み、1x / 2x / 3x 拡大表示・FPS 変更・アニメーション切替ができる単一 HTML ファイルを出力します。

---

## 6. `train_config.py` — `[任意]` Colab L4+ LoRA 学習バンドル生成

### 役割
将来、マルチリファレンス運用から一歩進めて **Z-Image-Turbo 用のキャラクター専用 LoRA（`.safetensors`）** を Google Colab（L4 24GB 以上）で学習したくなった場合に使用する補助モジュールです。

### 内部処理のポイント
- `ostris/ai-toolkit` 用の学習設定 YAML を自動生成します。
- 以下の 2 つの安全装置をコードレベルで強制しています：
  1. **`assistant_lora_path: "ostris/zimage_turbo_training_adapter"`**: 8 ステップ蒸留モデルの構造崩壊を防ぐ De-distill Adapter を自動適用。
  2. **`flip_x: False`, `flip_y: False`**: 鏡像データ拡張を禁止し、左右非対称構造を学習中に破壊しない。
- 生成した `config.yaml` と `datasets/<char>/` の PNG+TXT を 1 つの ZIP ファイル（`*_colab_bundle.zip`）に固めて出力します。
