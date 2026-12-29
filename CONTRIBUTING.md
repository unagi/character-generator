# 開発ガイド（CONTRIBUTING）

`character-frame-generator` へのコントリビューションありがとうございます！
このドキュメントでは、**環境構築・実装・Autofix・テスト・PR 起票までをこのページだけで完結できる**ように手順とルールをまとめています。

> **ポイント**: 通常のコード開発・単体テスト・静的チェックには **Apple Silicon Mac や AI モデルのダウンロード（`--extra mac`）は不要** です。Linux / macOS / Windows いずれの環境でも `uv` だけで開発できます。

---

## 1. 開発環境のセットアップ

### 1-1. `uv` のインストール（未導入の場合のみ）
Python 本体の取得から仮想環境・依存管理まで `uv` に統一しています。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version
```

### 1-2. リポジトリ取得と開発用依存のインストール
```bash
git clone https://github.com/unagi/character-generator.git
cd character-generator

# 開発ツール（ruff / mypy / pytest / pytest-cov）を含めて同期
uv sync --frozen --group dev
```

### 1-3. 動作確認
テストがすべて通ればセットアップ完了です。

```bash
uv run pytest -v
```

---

## 2. 日常の開発フロー

### Step 1: `main` から作業ブランチを作成
`main` ブランチへ直接コミットせず、用途が分かるトピックブランチを切ります。

```bash
git checkout main
git pull origin main
git checkout -b feat/your-feature-name
```

ブランチ名の目安：
- `feat/...`: 機能追加
- `fix/...`: バグ修正
- `docs/...`: ドキュメント改善
- `test/...`: テスト追加・拡充
- `chore/...`: 設定・開発体験の改善

### Step 2: 実装とテストを追加
ソースコードとテストは **1 対 1 で対応** しています。変更したモジュールに対応するテストファイルへテストを追加してください。

| 実装ファイル | 対応するテストファイル | 役割 |
| :--- | :--- | :--- |
| `src/charframe/cli.py` | `tests/test_cli.py` | CLI サブコマンド入口 |
| `src/charframe/infer_mac.py` | `tests/test_infer_mac.py` | MLX 推論コマンド構築・バッチ生成 |
| `src/charframe/postprocess.py` | `tests/test_postprocess.py` | 白背景透過・デフリンジ・正規化 |
| `src/charframe/slicer.py` | `tests/test_slicer.py` | マルチカットシート自動分割 |
| `src/charframe/packer.py` | `tests/test_packer.py` | スプライトシート・JSON・HTML 生成 |
| `src/charframe/train_config.py` | `tests/test_train_config.py` | Colab LoRA 学習設定・ZIP 生成 |

### Step 3: Ruff の Autofix と自動フォーマットを実行
本リポジトリの Ruff 設定（`pyproject.toml`）は **Autofix で機械的に直せるルールを中心** に構成しています。
コードを書いたら、まず以下の 2 コマンドで自動修正・整形してください。

```bash
uv run ruff check --fix src tests
uv run ruff format src tests
```

### Step 4: ローカル品質チェック（GitHub Actions CI と同一）
コミット前に以下がすべてエラーなしで通ることを確認します。

```bash
# 1. Lint チェック
uv run ruff check src tests

# 2. フォーマットチェック
uv run ruff format --check src tests

# 3. 型チェック
uv run mypy src

# 4. 単体テスト＆カバレッジ確認（未カバー行がないか確認）
uv run pytest -v --cov=charframe --cov-report=term-missing

# 5. CLI ドライランのスモークテスト
uv run charframe try-prompt --prompt "Front view neutral idle pose" --dry-run
uv run charframe generate --prompts configs/prompts/rpg_4dir_combat.yaml --dry-run
```

---

## 3. コーディング・ドキュメント・テストの基本ルール

### 3-1. Ruff と Autofix
- `pyproject.toml` の `[tool.ruff.lint]` では、import 整理 (`I`)、モダン記法 (`UP`)、内包表記・条件式の簡潔化 (`C4`, `SIM`, `PIE`, `RET`, `RUF`, `FURB`) などの **Autofix 主力ルール** と、定番バグ防止 (`B`, `F`, `E4/E7/E9`) のみを有効にしています。
- 細かなスタイルは手動で悩まず、`uv run ruff check --fix src tests && uv run ruff format src tests` に任せてください。

### 3-2. 日本語 Docstring の書き方
コード読解に不慣れな開発者でも処理内容を把握できるよう、**実装・テストともに日本語 Docstring** を書きます。

**実装関数の例（Google スタイル）**:
```python
def validate_gen_size(size: int) -> int:
    """推論時の生成解像度が制約（128 以上かつ 16 の倍数）を満たすか検証する。

    Args:
        size: 検証する画像の一辺のピクセル数（推奨値: 256 / 384 / 512）。

    Returns:
        検証済みの解像度（入力値そのまま）。

    Raises:
        ValueError: `size` が 128 未満、または 16 の倍数でない場合。
    """
```

**テスト関数の例**:
```python
def test_validate_gen_size() -> None:
    """128 以上かつ 16 の倍数のみ許可され、違反値は `ValueError` となることを検証する。"""
```

### 3-3. テストとカバレッジ
- 外部コマンド（`flux3-mlx` / `mflux`）や任意依存（`rembg`）を呼ぶ箇所は、`pytest` の `monkeypatch` でモックしてローカル・CI で安定実行できるようにします。
- 変更後は `uv run pytest -v --cov=charframe --cov-report=term-missing` の `Missing` 列を確認し、自分の変更に未カバー行を残さないようにします。

---

## 4. PR の起票〜マージまでの手順

### Step 1: コミット
変更内容が伝わりやすいよう、プレフィックス付きのメッセージ（Conventional Commits 形式）を推奨します。

```bash
git status
git add <変更ファイル>
git commit -m "feat: 新機能の要約"
```

主なプレフィックス：`feat:`（機能追加）、`fix:`（バグ修正）、`test:`（テスト）、`docs:`（ドキュメント）、`chore:`（設定・雑務）

### Step 2: リモートへ push
```bash
git push -u origin <作業ブランチ名>
```

### Step 3: Pull Request を作成
- **GitHub Web 画面**: push 後に表示される「Compare & pull request」ボタンから作成（PR テンプレートが自動入力されます）。
- **GitHub CLI (`gh`) を使う場合**:
  ```bash
  gh pr create --base main --title "feat: 変更タイトル" --body-file -
  ```

### Step 4: CI と自動レビューの確認
PR を作成すると以下が自動実行されます。
1. **GitHub Actions CI**: `ruff check` / `ruff format --check` / `mypy` / `pytest --cov` / CLI dry-run
2. **CodeQL**: セキュリティ静的解析
3. **CodeRabbit**: 日本語での自動コードレビュー

CI が失敗した場合やレビュー指摘があった場合は、同じブランチで修正・コミット・push すると PR が自動更新されます。すべて問題なければマージ完了です。
