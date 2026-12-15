# LANE-CHECKPOINT

状態: 完了

## 済
- ブランチ `lane/fukugan-calib-compose-drift`、起点 `main ed0feda`、作業ツリー clean を確認。
- calibration 読込・pipeline 経由 compose・alignment の主要実装箇所を特定。
- 事前実測: `/api/status` は alignment を返さず、UI は既定 0 固定・`parseInt` 使用・範囲属性なし。
- 事前実測: `StereoComposer` は座標 32768 の remap を拒否せず `cv2.remap` まで実行した（compose 境界の迂回経路）。
- ベースライン全走: 326 passed。
- contract probe を先に追加し、修正前に 4 passed / 10 failed（drift を再現）を確認。
- compose 境界で remap 契約（float32・有限・形状一致・寸法 32767 未満・座標 ±32767）を検証するよう是正。
- `/api/status` に alignment を公開し、UI が設定値を初期表示するよう是正。
- UI の整数・範囲契約（step/min/max、`Number.isInteger`、エラー表示）を是正。
- `tests/test_contract_probes.py`（16 tests）を追加。
- 対象テスト: 296 passed。
- 最終全走: 342 passed。
- Web UI script の `node --check`、Python `compileall`、`git diff --check` を確認。
- `FEATURE-MAP.md` のテスト件数と実装記述を同期。
- `REPORT.md` を作成。

## 残
- なし。commit と branch push はこのチェックポイント更新後に実行済みとして記録する。
