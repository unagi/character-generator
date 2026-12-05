# 新規キャラクター追加ガイド（Onboarding）

新しいキャラクターを外部ツール（Nanobanana 等）の素案から投入し、Mac 16GB で全カット生成できる状態にするまでの手順です。

---

## Step 1: 基準リファレンス（正面1枚）を確定させる
1. キャラクターの正面立ち絵を 1:1 スクエア・純白背景 (`#FFFFFF`) で用意し、`assets/reference/<char_id>_front.png` に保存します。
2. **この時点で左右非対称の整合性を必ず確認**してください（例: 武器を持つ手・鞘の位置・着物の合わせ・アシンメトリな髪型や斑点）。
   - もし素案全体が左右逆になっている場合は、先に水平反転して正しい基準画像を作ります。

---

## Step 2: 外部ツール（Nanobanana 等）で 3×3 マルチカットシートを 1〜2 枚作る
FLUX 3 Image Klein に渡すマルチリファレンス（最大 10 枚）を効率よく集めるため、正面リファレンスを参照させて **3×3 グリッドシート** を作成します。

### シート作成時のプロンプトのコツ
- **必須指定**:
  - `3 rows x 3 columns grid`（3×3 配置）
  - `pure solid white background (#FFFFFF), NO grid lines, NO text labels, NO floor shadows`
  - `generous white space separating every sprite so none touch or overlap`
  - 左右非対称パーツの位置を「キャラクターから見た左右（character's LEFT hip / RIGHT ear）」で明記する
- **おすすめの 2 シート構成**:
  1. **Angles シート（多方向）**: 正面、左斜め前、左向き、右斜め前、右向き、背面、左斜め後、右斜め後、正面歩行
  2. **Actions シート（アクション）**: 構え、抜刀/準備、正面攻撃、左向き歩行、左向き攻撃、右向き歩行、右向き攻撃、背面攻撃、ガード/被弾

保存先例:
- `assets/reference/<char_id>_sheet_angles.jpg`
- `assets/reference/<char_id>_sheet_actions.jpg`

---

## Step 3: キャラクター定義 YAML を作成して自動スライスする
1. `configs/characters/neko_samurai.yaml` をコピーして `configs/characters/<char_id>.yaml` を作成し、`character_id`・`base_description`・各セル名を書き換えます。
2. `charframe slice` でシートを自動分割します：
```bash
uv run charframe slice \
  --sheet assets/reference/<char_id>_sheet_angles.jpg \
  --char configs/characters/<char_id>.yaml \
  --key angles \
  --out datasets/<char_id>

uv run charframe slice \
  --sheet assets/reference/<char_id>_sheet_actions.jpg \
  --char configs/characters/<char_id>.yaml \
  --key actions \
  --out datasets/<char_id>
```
3. 出力されたコンタクトシート（`datasets/<char_id>/_contact_angles.png` / `_contact_actions.png`）を目視確認します。
   - **検品チェック項目**:
     - 武器や装備が左右逆転していないか？
     - 目の描き方や頭身が基準から大きく外れていないか？
     - 重複してほぼ同じポーズのコマがないか？
   - 不良コマがあれば `--drop 2,4,9` のように 1 始まりの番号を指定して再実行します。

---

## Step 4: FLUX 3 用リファレンス（最大 10 枚）を選定する
`datasets/<char_id>/` から**構造が完璧な 6〜10 枚**を選び、`assets/reference/<char_id>_refs/` にコピーします。

### 選定のベストプラクティス（推奨 8 枚構成）
1. **先頭（最重要）**: 正面立ち絵（画風・頭身・線の太さの基準になる）
2. 背面立ち絵（後ろ姿・背中や尻尾・背面からの装備位置の基準）
3. 左向き立ち絵
4. 右向き立ち絵
5. アクション代表 4 枚（準備・正面攻撃・左攻撃・右攻撃）

> **注意**: FLUX 3 Image Klein のマルチリファレンス上限は **10 枚**です。枚数が多すぎても情報過多になるため、**品質の高い 6〜8 枚に絞る**のが最も安定します。

---

## Step 5: プロンプト YAML を作成して初回テスト生成する
1. `configs/prompts/rpg_4dir_combat.yaml` をコピーして `configs/prompts/<char_id>_combat.yaml` を作成します。
2. `character_config`・`reference_images`・`structure_guard`・各カットの `prompt` を編集します。
3. まず `--dry-run` でパス誤りがないか確認し、次に `--only idle_down,attack_down` で数カットだけ試作します：
```bash
uv run charframe generate \
  --prompts configs/prompts/<char_id>_combat.yaml \
  --only idle_down,attack_down \
  --dry-run

uv run charframe generate \
  --prompts configs/prompts/<char_id>_combat.yaml \
  --only idle_down,attack_down \
  --out output/<char_id>_test
```
4. 生成された `output/<char_id>_test/<char_id>_120px_preview.html` をブラウザで開き、120px 等倍での視認性・足元の安定性・左右構造をチェックしてから全カット生成へ進みます。
