# アーキテクチャ & メンテナーズガイド

このドキュメントは、本リポジトリを引き継いで保守・改修する開発者向けに、**設計判断の背景**と**各モジュールの責務**をまとめたものです。

---

## 1. 重要な設計判断（Why）

### ① なぜ FLUX 3 Image Klein (`flux3-mlx`, 6-bit MLX) を主軸にしたか
- **Mac 16GB の制約と精度の両立**:
  - テキスト指示だけで左右非対称の2Dキャラを破綻させずに描くには、テキストエンコーダの空間・構造理解力が生命線になります。
  - 6B〜10B 級モデルを無理に 4-bit 量子化すると指示解釈が劣化しやすく、逆に 4B 以下の軽量モデル（FLUX.2 Klein 4B 等）は動的ポーズで手足がねじれやすい傾向があります。
  - **FLUX 3 Image Klein**（5.6B DiT + Qwen3-VL-4B）は、`flux3-mlx` の **6-bit 量子化（逐次メモリ解放内蔵）** を使うことで **ピーク約 8.4〜9.6GB** に収まりつつ、**最大 10 枚のマルチリファレンス入力**にネイティブ対応します。
- **LoRA 学習なしでの即戦力化**:
  - 多方向・基本アクションの参照画像を最大 10 枚そのまま渡せるため、キャラ追加のたびに GPU で LoRA を焼かなくても、Mac ローカルで即座にプロンプト試行に入れます。

### ② なぜ ≤120×120px がゴールなのに 256〜384px で生成して縮小するか
- FLUX 3 / Z-Image 系の DiT は **VAE（8倍）× パッチ（2倍）＝ 16px 単位**で画像を処理します。
- `120` は 16 の倍数でないため直接指定できず、最小近似の `128×128px` でも全体が `8×8 = 64 トークン`（キャラ本体は `6×6` 程度）しかなく、目・口・着物柄・刀の柄が潰れやすくなります。
- **Retina 倍サイズ相当（`384×384` または `256×256`）で生成してから `120×120` 以下へ Lanczos 縮小＋軽いアンシャープマスク**をかけることで、スーパーサンプリング効果により太いアウトラインと細部がくっきり仕上がります。

### ③ なぜ鏡像（左右反転）を禁止しているか
- サンプルのネコ侍のように「刀は左腰」「着物は右前」「三毛柄が左右非対称」なキャラクターは、左向き画像を左右反転して右向きに流用すると設定破綻が起きます。
- 本パイプラインでは反転流用を一切行わず、参照画像・プロンプトともに左右それぞれの視点（例: 左向きなら左腰の鞘が手前、右向きなら右耳の濃い斑点が手前で鞘は奥）を明示して別生成します。

---

## 2. データフロー

```mermaid
flowchart LR
    Sheet["外部素案<br/>(Nanobanana 3x3シート)"] --> Slicer["slicer.py<br/>連結成分ベース自動分割"]
    Slicer --> Refs["assets/reference/*_refs/<br/>厳選リファレンス (最大10枚)"]
    YAML["configs/prompts/*.yaml<br/>カット・プロンプト定義"] --> Infer
    Refs --> Infer["infer_mac.py<br/>flux3-mlx (6-bit MLX)<br/>384x384px 生成"]
    Infer --> Post["postprocess.py<br/>透過・デフリンジ<br/>足元Pivot統一・≤120px縮小"]
    Post --> Pack["packer.py<br/>SpriteSheet PNG + JSON<br/>+ 確認用HTML"]
```

---

## 3. コードマップ（モジュール責務一覧）

| ファイル | 責務 | 改修時のポイント |
| :--- | :--- | :--- |
| `src/charframe/cli.py` | Typer ベースの統合 CLI。引数パース・バリデーション・進捗表示のみを担当し、ロジックは各モジュールへ委譲。 | 新コマンド追加やデフォルト値変更はここで行う。 |
| `src/charframe/infer_mac.py` | `flux3-mlx`（主軸）および `mflux`（任意）のコマンド組み立て・実行、`--dry-run`、YAML バッチ制御。 | `flux3-mlx` の将来の CLI フラグ変更は `build_flux3_command()` 1箇所を直せば全体に反映される。 |
| `src/charframe/slicer.py` | 3×3 等のマルチカットシートを**連結成分（Connected Components）**で自動分割し、コンタクトシートを出力。 | 武器や斬撃アークがグリッド境界をはみ出しても切れないように `max_attach_dist` で近傍パーツを本体へ自動統合している。 |
| `src/charframe/postprocess.py` | 白背景フラッドフィル透過、1px 外周デフリンジ（白フチ除去）、足元 Pivot 統一、`<=120px` リサイズ＆輪郭強調。 | キャラの白い顔が削れないよう、外周4辺から連結する白領域のみを消す BFS 方式を採用。`int32` 輝度計算を維持すること（`int16` だとオーバーフローする）。 |
| `src/charframe/packer.py` | アニメーションごとの行グリッド配置で `spritesheet.png` / `spritesheet.json` / `*_preview.html` を生成。 | ゲームエンジン（Godot / Unity / Phaser 等）固有の JSON 形式に変えたい場合は `meta` 辞書構造のみ調整する。 |
| `src/charframe/train_config.py` | `[任意]` 将来 Z-Image-Turbo LoRA を Colab L4+ で学習する際の `ai-toolkit` YAML + ZIP 生成。 | `flip_x: False` と `ostris/zimage_turbo_training_adapter` を外さないこと。 |

---

## 4. スプライトシート JSON 仕様

`packer.py` が出力する JSON は以下の構造です（Pivot は足元中央基準 `x: 0.5, y: 0.95`）：

```json
{
  "image": "neko_samurai_120px.png",
  "frame_size": 120,
  "columns": 4,
  "rows": 8,
  "pivot": { "x": 0.5, "y": 0.95 },
  "animations": {
    "walk_down": {
      "row": 1,
      "fps": 8,
      "frame_count": 4,
      "frames": [
        { "name": "walk_down_01", "x": 0, "y": 120, "w": 120, "h": 120 }
      ]
    }
  }
}
```
