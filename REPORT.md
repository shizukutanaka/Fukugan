# fukugan-calib-compose-drift 点検レポート

## 結論

2 つの点検対象とも、一部は既に一貫していたが、drift は存在した。

1. **remap の compose 到達**: `calibration_dir` 経由の通常経路では ed0feda の上限が効いていた。ただし、同じ remap を `StereoComposer(rectify_maps=...)` へ直接渡す経路では compose 境界に検証がなく、座標 32768 px が `cv2.remap` まで到達することを実測した。compose 境界でも同じ表現限界を検証するよう是正した。
2. **AlignmentConfig の面 drift**: 定義・設定往復・実行時更新・HTTP POST の範囲は一致していた。ただし HTTP 読取面と UI 表示/入力面がずれていた。`/api/status` が現在値を返さず、UI は常に 0 表示で、`parseInt` により小数が暗黙に切り捨てられ、範囲属性もなかった。現在値表示と整数/範囲契約を既存契約へ揃えた。

calibration／alignment の意味論（正しい値の計算方法）、版数、製品約束は変更していない。

## 1. remap の実測結果

### 経路一覧

| 経路 | 実測前の状態 | 判定 |
|---|---|---|
| `Config.calibration_dir` → `Pipeline._load_calibration()` → `load_calibration()` → `_validate_rectification_maps()` → `Pipeline._rectify_maps` → `StereoComposer` → `cv2.remap` | 寸法 32767 以上、非 finite、float32 以外、形状不正、座標 ±32767 外を読込時に拒否。拒否時は `_rectify_maps=None` となり、警告つきで非 rectify に落ちる | 既に上限あり |
| 上記のうち有効な calibration | pipeline から composer へ渡り、合成で rectify が適用される | 正常 |
| `rectification_maps()` の結果や手作り配列 → `StereoComposer(rectify_maps=...)` → `cv2.remap` | compose 境界では検証なし。座標 32768 px の float32 map を渡すと constructor が受け入れ、`compose()` が出力形状 `(8, 16, 3)` まで実行した | **上限迂回あり** |
| `calibration_dir` を読む別の製品経路 | `rg` では `fukugan/pipeline.py` 以外に見つからなかった（残りはテスト） | 別 reader なし |

### 是正

`fukugan/compose.py` の `StereoComposer` constructor で、OpenCV に渡す直前の compose 境界として次を検証するようにした。

- 左右 2 眼、各眼 x/y の 2 配列であること
- NumPy array、dtype float32、非空 2D であること
- 左右・x/y の形状が一致すること
- 各寸法が 32767 未満であること
- 全値が finite で、座標が −32767〜32767 px に入ること

根拠: calibration loader は通常入口を閉じているが、consumer である composer を検証しない限り、in-memory handoff では同じ契約が再発生する。今回の drift は意味論の違いではなく、既存契約の適用漏れだったため、計算方法ではなく境界検証だけを追加した。

## 2. AlignmentConfig の実測結果

対象とした 5 面は次の通り。「保存」は独立した config 書き出し API がないため、`to_dict()` → `from_dict()` の永続化表現往復として測った。

| 面 | 実測前の状態 | 判定 |
|---|---|---|
| 1. 定義 (`AlignmentConfig`) | 4 項目とも既定 0 | 一貫 |
| 2. 保存/読込 (`to_dict()` / `from_dict()` / `validate()`) | 境界 ±2147483647 は有効、±2147483648 は拒否。型違いは load error / validation error | 一貫 |
| 3. 実行時 pipeline (`update_alignment()` / `alignment_snapshot()`) | 同じ整数・範囲契約。原子更新 | 一貫 |
| 4. HTTP API | POST は同じ整数・範囲契約だが、GET `/api/status` に alignment がなく現在値を読む面がなかった | **drift** |
| 5. UI 表示/入力 | input は常に `value="0"`。`parseInt` 使用で `1.9` が `1` へ切り捨てられ得る。min/max/step なし。server 拒否時の error 表示なし | **drift** |

### 是正

- `Pipeline.status()` に現在の `alignment` を含め、GET `/api/status` から読めるようにした。
- UI は初回の status 取得時に現在値を input へ表示するようにした。
- UI input に `min="-2147483647"`、`max="2147483647"`、`step="1"` を付けた。
- UI 送信時は `parseInt` ではなく `Number` + `Number.isInteger` + 範囲比較で検査し、不正なら POST せず理由を表示するようにした。
- server が拒否した場合も `alignMsg` に error を表示するようにした。

根拠: UI はユーザーの見える値を保存対象へ写す面なので、設定値を 0 と表示したままでは実際の保存値と表示値がずれる。また小数の暗黙切り捨ては、他の面が拒否する非整数入力を UI だけが別値へ変換していた。

## 追加した contract probe

`tests/test_contract_probes.py` を追加した。内容は:

- alignment の既定値・境界・round-trip・pipeline・HTTP POST の一致
- GET `/api/status` が設定値を返し、POST 後の値に追随すること
- UI が status を読み、整数/範囲属性を持ち、`parseInt` を使わないこと
- 有効な `calibration_dir` の map が pipeline から composer へ届くこと
- 座標 32768 px を含む `calibration_dir` の map が composer へ届かないこと
- compose 境界が座標範囲、dtype、finite、形状一致、寸法上限を守ること

修正前の probe は **4 passed / 10 failed** で、上記 drift を再現した。修正後は **16 passed**。

## テスト結果

実施コマンドはすべて `~/workspace/tmp-work/fukugan-venv/bin/python -m pytest`。

| 対象 | 結果 |
|---|---|
| 変更前 baseline 全走 | **326 passed in 37.26s** |
| 修正前 contract probe | **4 passed / 10 failed**（drift 再現を意図した失敗） |
| 対象テスト: `test_contract_probes.py test_compose.py test_calibrate.py test_config.py test_pipeline.py test_server.py` | **296 passed in 27.47s** |
| 最終全走 | **342 passed in 42.34s** |
| Web UI script 構文 | `node --check` 合格 |
| Python compile | `python3 -m compileall -q fukugan tests` 合格 |

補足: 最終全走の前の一度目の全走では、既存の非同期テスト `test_input_pixel_format_switch_keeps_compose_loop_alive` が 1 回だけ `degraded`/`running` のタイミング差で失敗した（341 passed / 1 failed）。同じテストは単体で 5/5 合格し、再実行した全走では 342 passed だった。今回変更した remap/alignment 経路はこのテストの入力形式切替に介入しない。

`FEATURE-MAP.md` のテスト件数も 342 passed に同期した。

## 未検証事項

- 実ブラウザでの UI 描画・クリック操作は未検証。UI は静的 contract probe、HTTP status の実測、JavaScript 構文チェックまで。
- calibration を載せた実カメラ配信、実 GPU、実ヘッドセットでの確認はしていない。
- OpenCV の内部実装そのものの固定小数点表現を再検証したわけではない。既存契約で決められた ±32767 px / 32767 未満の境界へ consumer を揃えた。
- alignment の反映が次回配信開始時である既存仕様は変えていない。実行中配信への即時反映は未実装。

## ループへの還元

- 新しい設定面・API 面・UI 面を追加するときは、単体境界だけでなく `tests/test_contract_probes.py` に cross-surface probe を足すと drift を早期に検出できる。
- producer 側（ここでは calibration loader）だけでなく consumer 側（composer）にも契約の最終関門を置くと、in-memory handoff や将来の別入口で上限が迂回されにくい。
- UI の数値入力は文字列を整数へ雑に変換せず、サーバー契約と同じ範囲・整数性をクライアント面でも明示する必要がある。

## 選ばなかった案と理由

- **calibration の計算意味論を変える**: 今回の問題は正しい平行化の計算方法ではなく、既に決まった表現限界の適用漏れだったため。レーン範囲外。
- **検証を専用 module へ大きく抽出する**: loader の shape 契約・エラー文・allocation 前検査と compose 側の構造契約が密に絡み、是正よりリファクタが大きくなるため。今回は contract probe で面間一致を固定し、意味論を変えない最小是正を選んだ。
- **alignment を実行中ストリームへ即時反映する**: 現在の明示契約は「次回の配信開始時に反映」であり、本レーンの対象外。
- **browser 自動化依存を追加する**: この repo に既存の browser test 基盤がなく、依存追加は範囲外。HTTP と静的 probe、構文検証に留めた。
- **PR 作成**: レーン指示に従い、実装・検証・commit・branch push で終える。
