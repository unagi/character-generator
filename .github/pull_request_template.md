## 変更の概要
<!-- この PR で何を変更・改善したか簡潔に書いてください -->

## 関連 Issue
<!-- 関連する Issue があれば記載してください（例: Closes #12） -->

## 変更の種類
- [ ] 機能追加 (`feat`)
- [ ] バグ修正 (`fix`)
- [ ] テスト追加・改善 (`test`)
- [ ] ドキュメント更新 (`docs`)
- [ ] 設定・開発環境改善 (`chore`)

## 動作確認チェックリスト
- [ ] `uv run ruff check --fix src tests && uv run ruff format src tests` を実行した
- [ ] `uv run ruff check src tests && uv run ruff format --check src tests` が通った
- [ ] `uv run mypy src` が通った
- [ ] `uv run pytest -v --cov=charframe --cov-report=term-missing` が通り、未カバー行を確認した
- [ ] 新規・変更した関数やテストに日本語 Docstring を記載した
