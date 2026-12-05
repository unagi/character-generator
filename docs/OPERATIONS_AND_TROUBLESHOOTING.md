# Mac 16GB 運用・トラブルシューティングガイド

日々の生成試行やメンテナンスで遭遇しやすい問題と、その対処法をまとめています。

---

## 1. Mac 16GB でのメモリ・パフォーマンス運用

### 推奨設定の目安
| パラメータ | Mac 16GB 推奨値 | 調整の目安 |
| :--- | :--- | :--- |
| `--model` | **`6bit`** | ピーク ~8.4〜9.6GB。16GB Mac の標準。余裕があり指示精度をさらに上げたい場合は `8bit` を試す |
| `--gen-size` | **`384`** | 16 の倍数必須。速度優先なら `256`、細部優先なら `512`（`128` は情報量不足で崩れやすいため非推奨） |
| `--upsample` | `false` | 短いプロンプトを自動拡張したい場合のみ `true`（ただし構造指定が書き換わる場合があるため基本は `false` 推奨） |
| 参照画像枚数 | **6〜8 枚** | 最大 10 枚まで。枚数を増やすほどエンコード時間とメモリが少し増える |

### スワップや OOM が起きた場合
1. ブラウザ（Chrome 等）や他 IDE を閉じて空き Unified Memory を確保する。
2. `--model 6bit` かつ `--gen-size 256` に下げてテストする。
3. 参照画像の枚数を 8 枚 → 4 枚（正面・背面・左・右）に絞って試す。

---

## 2. 生成品質・構造破綻のトラブルシューティング

### 症状 A: 武器や柄が左右逆転（鏡像）してしまう
- **原因**: プロンプトの左右表現が曖昧（「右側」がカメラ基準かキャラ基準か揺れる）、または参照画像に左右逆のコマが紛れている。
- **対処**:
  1. `assets/reference/*_refs/` の全画像を目視チェックし、逆転している参照を除外する。
  2. プロンプトでは必ず **`character's left hip` / `on the near left hip` / `on the far left hip`** のように主体と手前・奥を明記する。
  3. 特定のシードで逆転した場合は `--seed` を変えて 2〜3 パターン試す。

### 症状 B: 透過後にキャラの外周に白いフチ（ハロ）が残る、または背景が抜けない
- **原因**: 生成画像の背景が純白ではなく薄いグレーやグラデーションになっている。
- **対処**:
  1. プロンプト末尾に `pure solid white background (#FFFFFF), no floor shadow, no vignette` を必ず含める。
  2. それでも抜けない場合は、ML ベースの背景除去に切り替える：
     ```bash
     uv sync --extra rembg
     uv run charframe try-prompt ... --bg rembg
     ```
  3. 細かい閾値調整は [postprocess.py](../src/charframe/postprocess.py) の `remove_white_background()` 内にある `white_threshold`（デフォルト `232`）と `chroma_threshold`（デフォルト `26`）を調整する。

### 症状 C: 攻撃モーションでキャラ本体が小さく縮小されてしまう
- **原因**: [postprocess.py](../src/charframe/postprocess.py) の `normalize_sprite()` は全ピクセル（斬撃エフェクト含む）のバウンディングボックスを `fill_ratio=0.84` に収めるため、刀やエフェクトが極端に大きくはみ出すと本体が相対的に小さく見えることがあります。
- **対処**:
  - プロンプトで `compact slash arc close to body` のようにエフェクトをコンパクトに指定する。
  - あるいは全フレームで固定スケールを保ちたい場合、`postprocess.py` の `normalize_sprite()` に `fixed_scale` パラメータを追加して、待機フレームのスケールを攻撃フレームにも適用するよう拡張する。

### 症状 D: `flux3-mlx` が見つからない / CLI 引数が変わった
- `flux3-mlx` は活発に開発されている外部 OSS のため、バージョンアップでオプション名が変わる可能性があります。
- まず Mac 上で `flux3-mlx --help` を実行して現在のオプション仕様を確認してください。
- 変更が必要な場合は、**[infer_mac.py](../src/charframe/infer_mac.py) の `build_flux3_command()` 1 箇所のみ**を修正すれば全コマンド（`try-prompt` / `generate`）に反映されます。

---

## 3. [オプション] 将来 LoRA 学習（Colab L4+）を併用したくなった場合

マルチリファレンス運用で十分な場合は不要ですが、「特定キャラの細かい模様や独自画風をさらに強固に固定し、8 ステップで爆速量産したい」場合は、同梱の Z-Image-Turbo + Colab L4 ルートに切り替えられます。

1. `uv run charframe prepare-colab --char configs/characters/neko_samurai.yaml --dataset datasets/neko_samurai --out output/colab_bundle` で ZIP を生成。
2. [notebooks/train_zimage_lora_colab.ipynb](../notebooks/train_zimage_lora_colab.ipynb) を Google Colab（L4 24GB 以上）で実行し、`.safetensors` を取得。
   - ※設定には蒸留崩壊を防ぐ `ostris/zimage_turbo_training_adapter` と、鏡像を防ぐ `flip_x: false` が自動組み込み済みです。
3. Mac で `uv sync --extra zimage` を入れ、`--backend zimage --lora loras/<name>.safetensors` で推論する（デフォルト 8-bit + `--low-ram` 逐次オフロードで実行されます）。
