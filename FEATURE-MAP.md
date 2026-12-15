# Fukugan 機能地図（FEATURE-MAP）

曖昧な報告（「配信が始まらない」「左右がずれる」等）から該当箇所へ辿り着くための地図。
値は全て現行コード・UI・テストからの実測。実機（実カメラ・実 GPU・実ヘッドセット）でしか
測れない部分は「未検証」と明記する（README「正直な限界」と同じ範囲）。

## 1. 機能一覧

### 1.1 起動（CLI、`fukugan/cli.py`、入口は `python -m fukugan` / `fukugan/__main__.py`）

| 機能 | 入口（引数） | 識別子 | 備考 |
|---|---|---|---|
| アプリ起動 | （サブコマンドなし） | `main()`、`build_config()`、`AppServer` | 設定検証で落ちると理由を stderr に出して終了コード 2 |
| 設定ファイル指定 | `--config <path>` | `Config.from_json_file()` | 無指定時の既定は device カメラ 0/1 の 2 台 |
| 仮想カメラで試す | `--virtual` | `Config.default_virtual()` | 実カメラなしで全経路を試せる（最初の成功の最短路） |
| bind 上書き | `--host` / `--port` | `cfg.server.host` / `cfg.server.port` | 設定ファイルより CLI が優先 |
| 自動開始を止める | `--no-autostart` | `AppServer.serve_forever()` のみ実行 | UI から `/api/start` で開始する |
| ステレオ較正 | `calibrate` サブコマンド | `_run_calibrate()`、`calibrate_pair()`、`save_calibration()` | `--left`/`--right`（必須、複数可）、`--out`（必須）、`--cols` 既定 9、`--rows` 既定 6、`--square-mm` 既定 25.0。失敗時は終了コード 1（計算失敗）/ 2（画像が読めない） |
| 姿勢系列の評価 | `evaluate` サブコマンド | `_run_evaluate()`、`evaluate_sequence()` | `--input`（必須）、`--output`（任意）。出力には足接触・安定性・体形の一貫性の3指標が入り、測れない指標は `unmeasurable` と理由になる。失敗時は終了コード 1 |

### 1.2 内蔵 HTTP（`fukugan/server.py`、ハンドラ `_Handler`）

| 機能 | 入口（パス） | 識別子 | 備考 |
|---|---|---|---|
| 制御 UI 表示 | GET `/` または `/index.html` | `WEBUI_PATH`（`fukugan/webui/index.html`） | ファイルが無いと 500 で理由を返す |
| 状態取得 | GET `/api/status` | `Pipeline.status()` ＋ `AppServer.headset_urls()` | 状態・現在の位置合わせ・理由一覧・エンコーダ・統計・カメラ・ペア・基準・稼働秒数＋ヘッドセット用 URL |
| カメラ一覧 | GET `/api/cameras` | `list_device_cameras()` | 設定済みカメラ＋検出された device 番号（走査は番号 0〜9） |
| プレビュー | GET `/preview.mjpg` | `_preview()`、`Pipeline.preview_jpeg()` | MJPEG（multipart）。送出間隔は 0.1 秒 |
| HLS 配信 | GET `/hls/<name>` | `_serve_hls()` | パス traversal は 403。プレイリストは `application/vnd.apple.mpegurl`、セグメントは `video/mp2t` |
| 配信開始 | POST `/api/start` | `AppServer.start_pipeline()` | 成功 200 / 開始できない場合 409（理由つき） |
| 配信停止 | POST `/api/stop` | `AppServer.stop_pipeline()` | 常に 200 |
| 位置合わせ更新 | POST `/api/alignment` | `Pipeline.update_alignment()` | body は JSON。キー `left_x`/`left_y`/`right_x`/`right_y`（整数のみ、範囲は下記）。反映は次回配信開始時 |
| 要求の防御 | 全リクエスト | `_check_guard()`、`_read_json_body()` | Host/Origin 検査（許可外は 403）。JSON body 上限は下記 |

### 1.3 制御 UI（`fukugan/webui/index.html`、単一ファイル、日英切替）

| 機能 | 到達方法 | 要素 id | 備考 |
|---|---|---|---|
| 言語切替（日/英） | ヘッダー右のボタン | `langBtn` | 選択は localStorage キー `fukugan-lang` に保存。文言表は `I18N` |
| LAN 公開警告 | LAN から開いた時だけ自動表示 | `lanWarn` | localhost では隠れたまま |
| 配信状態の表示 | 画面を開くと自動（1.5 秒ごとに再取得） | `stateText`、`encoderText`、`reasons`、`statsText` | 状態名は `idle`/`starting`/`running`/`degraded`/`error` |
| 配信開始 | 「配信開始」ボタン | `startBtn` | POST `/api/start`。starting/running/degraded の間は無効化 |
| 配信停止 | 「停止」ボタン | `stopBtn` | POST `/api/stop` |
| 合成プレビュー | 自動表示 | `preview`（`<img>`） | 取得元は `/preview.mjpg` |
| HLS アドレス表示 | 「ヘッドセットで見る」カード | `hlsUrl` | loopback bind 時は URL でなく再起動の案内文になる |
| カメラと役割の一覧 | 自動表示 | `camTable`、`detectedText` | 役割は左眼/右眼/中央（同期基準）/予備 |
| 手動位置合わせ | 数値 4 つを入れて「適用」 | `left_x`、`left_y`、`right_x`、`right_y`、`alignBtn`、`alignMsg` | 現在値は `/api/status` から初期表示。POST `/api/alignment`。結果メッセージは `alignMsg` |

### 1.4 内部モジュール（公開 API として読む）

| モジュール | 主な識別子 | 役割 |
|---|---|---|
| `fukugan/config.py` | `Config`、`CameraConfig`、`OutputConfig`、`SyncConfig`、`EncoderConfig`、`StreamConfig`、`ServerConfig`、`AlignmentConfig`、`Config.from_dict()`、`Config.validate()`、`Config.select_pair()`、`Config.reference_index()` | 設定の定義と「理由つきエラー一覧」を返す検証 |
| `fukugan/sources.py` | `DeviceCameraSource`、`VirtualCameraSource`、`make_source()`、`render_test_pattern()`、`draw_frame_counter()`、`read_frame_counter()` | 入力源。契約は `read() -> (timestamp, frame) \| None` と `name` |
| `fukugan/sync.py` | `FrameSynchronizer`、`choose_set()`、`closest_index()`、`SyncResult` | 時刻でフレームを組にする同期（純粋関数寄り） |
| `fukugan/compose.py` | `StereoComposer`、`translate()`、`as_bgr()`、`frame_format_problem()` | side-by-side 合成、平行化マップ検証・適用、オフセット移動 |
| `fukugan/calibrate.py` | `calibrate_pair()`、`save_calibration()`、`load_calibration()`、`rectification_maps()`、`CalibrationResult.quality_ok`、`find_board()` | チェッカーボード較正。保存物は `calibration.json` ＋ `maps.npz` |
| `fukugan/encoder.py` | `probe_nvenc()`、`select_encoder()`、`build_command()`、`encoder_args()`、`EncoderChoice`、`NVENC_PRESET_MAP` | FFmpeg コマンド構築と NVENC 実地プローブ（1 フレーム実符号化） |
| `fukugan/pipeline.py` | `Pipeline`（`start()`/`stop()`/`run_forever()`/`status()`/`update_alignment()`/`preview_jpeg()`）、`HlsOutputMonitor` | 全体統括と状態機械 |
| `fukugan/evaluation.py` | `evaluate_sequence()`、`foot_contact_correctness()`、`stability_margin()`、`body_shape_consistency()`、`load_evaluation_file()` | 姿勢時系列の3観測指標。計算不能を `unmeasurable` で明示し、合否は出さない |
| `fukugan/server.py` | `AppServer`、`lan_address()`、`headset_urls()`、`allowed_hosts()` | 内蔵 HTTP とパイプライン実行スレッドの所有 |

## 2. 核の流れ（最初の成功まで）

「最初の成功」= 仮想カメラで起動し、UI で配信中（running）を確認でき、
ヘッドセットで HLS を開ける状態。操作数はコードと README から数えた**設計上の値**
（実機での実測は未検証。自動テストでの経路実測は下記のとおり済み）。

| # | 操作 | 識別子・表示 |
|---|---|---|
| 1 | `pip install -r requirements.txt` を実行 | — |
| 2 | `python -m fukugan --virtual` を実行（自動で配信開始） | コンソールに `Fukugan UI: http://127.0.0.1:8080/` と `pipeline: ...` |
| 3 | ブラウザで `http://127.0.0.1:8080/` を開く | `#stateText` が `running`、`#preview` に合成映像 |
| 4 | （ヘッドセットで見る場合）`--host 0.0.0.0` で起動し直し、表示された HLS アドレスをヘッドセットで開く | `#hlsUrl`、コンソールの `Open on the headset:` |

- 端末側の操作は手順 1〜3 の 3 つ（ヘッドセット視聴まで含めると 4 つ）が設計上の最短。
- 自動検証の実測: `tests/test_e2e_virtual.py` が仮想カメラで
  キャプチャ→同期→合成→符号化→HLS→HTTP 取得を通し、配信フレームの
  バーコード帯（`read_frame_counter()`）からフレーム番号が前進することを確認している。

## 3. 上限と定数

| 項目 | 値 | 定義場所 | 備考 |
|---|---|---|---|
| フレーム寸法の上限 | 2^31 − 1 | `MAX_FRAME_DIMENSION`（`config.py`） | カメラ幅/高さ、出力幅/高さに適用 |
| 位置合わせオフセットの範囲 | −(2^31 − 1) 〜 2^31 − 1 | `MAX_FRAME_DIMENSION`（`config.py`、`server.py`）、UI 定数（`fukugan/webui/index.html`） | 設定ファイル経由・`/api/alignment`・UI の各入口で同じ範囲 |
| 設定ファイルのサイズ上限 | 1 MiB（1,024 × 1,024 バイト） | `MAX_JSON_FILE_BYTES`（`config.py`） | 超過は読み込みエラーとして理由つきで返る |
| 較正ファイルのサイズ上限 | 1 MiB | `MAX_JSON_FILE_BYTES`（`calibrate.py`） | `calibration.json` 読み込み側 |
| 姿勢評価ファイルのサイズ上限 | 1 MiB | `MAX_EVALUATION_FILE_BYTES`（`evaluation.py`） | `evaluate --input` の読み込み側 |
| HTTP JSON body 上限 | 64 KiB（65,536 バイト） | `MAX_JSON_BODY_BYTES`（`server.py`） | 超過は 400 |
| カメラ台数 | 最低 2 台（上限の定数はなし） | `Config.validate()` | 主ペアは最外の 2 台、中央（`reference_index()` = 台数 // 2）が同期基準 |
| カメラ fps 範囲 | 1〜240 | `Config.validate()` | 出力 fps も同じ範囲 |
| 既定の入出力サイズ | 入力 1280×720 ／ 出力 2560×720 | `CameraConfig` / `OutputConfig` | 出力幅は偶数必須（左右並列のため） |
| 出力ビットレート | 既定 12,000 kbps、下限 100 kbps | `OutputConfig` / `Config.validate()` | |
| 同期の許容ずれ | 既定 50 ms（0 より大） | `SyncConfig.tolerance_ms` | |
| フレーム使い回しの上限 | 既定 5 回（0 以上） | `SyncConfig.max_hold_frames` | 超過した入力は停止扱いで理由を表示 |
| フレーム履歴の保持数 | 8 | `HISTORY_LEN`（`pipeline.py`） | 同期器へ渡す直近フレーム列 |
| 内蔵 HTTP の既定 bind | 127.0.0.1:8080（ポート範囲 1〜65535） | `ServerConfig` | 認証なし。LAN bind は明示指定時のみで警告が出る |
| HLS セグメント | 既定 2 秒（1 以上）、保持 既定 6 個（2 以上） | `StreamConfig.hls_segment_seconds` / `hls_window` | |
| 較正の品質しきい値 | ステレオ再投影誤差 1.0 px | `QUALITY_ERROR_THRESHOLD_PX`（`calibrate.py`） | 超過しても読み込むが「質が低い」警告つき |
| 較正パターンの点数上限 | 1,000,000 点 | `MAX_PATTERN_POINTS`（`calibrate.py`） | |
| 平行化マップの寸法上限 | 32,767 | `OPENCV_REMAP_DIMENSION_LIMIT`（`calibrate.py`） | |
| 平行化マップ座標の範囲 | −32,767 〜 32,767 px | `OPENCV_REMAP_COORDINATE_LIMIT`（`calibrate.py`） | OpenCV の固定小数点座標として表現できない値は読み込み拒否 |
| NVENC プローブの制限時間 | 20.0 秒 | `probe_nvenc()` の `timeout` 既定値（`encoder.py`） | |
| デバイス検出の走査範囲 | 番号 0〜9 | `list_device_cameras(max_index=10)`（`server.py`） | `/api/cameras` の `detected_devices` |
| 仮想カメラのフレーム番号帯 | 24 ビット | `BARCODE_BITS`（`sources.py`） | E2E の前進確認に使う |
| 状態機械の状態 | `idle` / `starting` / `running` / `degraded` / `error` | `Pipeline.state`（`pipeline.py`） | 遷移と失敗は全て理由文字列つき |

## 4. 確かめ方

- テスト全走: `python -m pytest tests/ -q`
  （2026-12-15 実測: 342 passed。内訳は単体＋姿勢評価＋ `test_e2e_virtual.py` の E2E）
- 識別子の実在: この地図の識別子は `grep -rn "<識別子>" fukugan/` で定義行が引ける。
  UI の要素 id は `fukugan/webui/index.html` の `id="..."` と一致する。
- 定数の再測定: 上限表の各行は「定義場所」の定数を grep で引けば現行値を数え直せる。
- 状態と理由の確認: 起動後に GET `/api/status` を見る（UI の状態カードと同じ内容）。
- 実機の未検証範囲: 実カメラ・実 GPU（NVENC）・実ヘッドセットでの通し確認は未検証
  （README「正直な限界」に明記）。この地図の操作数も設計上の値であり、実機実測は未検証。
