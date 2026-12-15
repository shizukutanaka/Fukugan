# 姿勢シーケンス評価の追加指標

`fukugan/evaluation.py` は、姿勢推定の結果として外部から与えられた時系列データを
評価する計測器です。姿勢推定モデルそのものは持たず、推定処理も変更しません。
出力は観測指標だけであり、合否判定や既存の関節位置誤差の意味を再定義しません。

原則: 入力から計算できない指標は `status: "unmeasurable"` と `reason` を返します。
欠損を 0、合格、または測定成功として黙って扱いません。

## 実行方法

```bash
python -m fukugan evaluate --input sequence.json --output metrics.json
```

`--output` を省略すると JSON を標準出力へ出します。入力 JSON の上限は 1 MiB です。
`NaN` / `Infinity` は JSON として不正なので読み込み時に拒否します。

## 入力スキーマ

トップレベル:

| キー | 必須性 | 意味 |
|---|---|---|
| `frames` | 必須 | フレームオブジェクトの配列 |
| `vertical_axis` | 安定性に必須 | 鉛直軸を `"x"`, `"y"`, `"z"` で明示 |
| `feet` | 任意 | 足の名前一覧。省略時は `["left", "right"]` |
| `skeleton` | 体形の一貫性に必須 | 骨の配列。各要素は `[開始関節名, 終了関節名]` |
| `coordinate_unit` | 任意 | 座標単位（例: `"m"`）。安定性の出力単位にだけ使う |

各フレーム:

| キー | 必須性 | 意味 |
|---|---|---|
| `joints` | 安定性・体形に必須 | 関節名から有限な 3 次元座標 `[x, y, z]` への対応 |
| `center_of_mass` | 安定性に必須 | 重心の有限な 3 次元座標 |
| `foot_contacts` | 足接触・安定性に必須 | 足ごとの推定/観測接触ラベル（真偽値） |
| `reference_foot_contacts` | 足接触の正しさに必須 | 足ごとの参照接触ラベル（真偽値） |

安定性の支持点は、接触中の足について次の優先順で `joints` から取ります。

1. `<足名>_toe` と `<足名>_heel` の両方がある: その 2 点を使う
2. `<足名>_foot` がある: その 1 点を使う
3. `<足名>_ankle` がある: その 1 点を使う

つまり、足裏の前後点が入っていれば面積のある支持基底を使えます。
点または線分に退化する支持基底では、ちょうど基底上にある場合だけ余裕 0、
外れていれば負の余裕になります。

## 指標 1: `foot_contact_correctness`（足の接触の正しさ）

定義: 全フレーム・全足について、推定/観測接触ラベル `foot_contacts` が
参照ラベル `reference_foot_contacts` と一致した割合。

```
value = 一致した「フレーム×足」の数 / 全「フレーム×足」の数
```

- 範囲は 0.0〜1.0。大きいほど正しい。
- 必要なラベルが 1 つでも欠ける、または真偽値でない場合は、その系列では
  部分点を付けず `unmeasurable` にする。

## 指標 2: `stability_margin`（安定性）

定義: 重心を水平面へ射影した点と、接触中の足の支持点集合の凸包との符号付き距離。
系列値は最も弱いフレーム（最小値）を採る。

```
frame_margin = 支持基底の内側なら最近傍辺までの距離（正）
               境界上なら 0
               外側なら支持基底までの距離の負値
sequence_value = min(frame_margin)
```

- 正: 重心射影が支持基底の内側。値が大きいほど静的安定性の余裕が大きい。
- 0: 境界上、または退化した点/線分支持基底のちょうど上。
- 負: 重心射影が支持基底の外側。
- `vertical_axis` が明示されていない、重心がない、接触ラベルがない、
  接触中の足の支持点になる関節がない場合は `unmeasurable`。
- 全足が非接触の空中フレームは支持基底が存在しないため計算対象外とし、
  `details.airborne_frames_skipped` に数を明示する。計算可能な接地フレームが
  1 つもなければ `unmeasurable`。

この指標は動的安定性（ZMP、角運動量、歩行中の捕獲点など）ではなく、
入力の重心位置と静的な支持基底の関係だけを見る観測指標です。

## 指標 3: `body_shape_consistency`（体形の一貫性）

定義: `skeleton` で宣言された各骨について、系列中の骨長の変動を正規化し、
最も大きい値を系列の不変性不足（低いほど一貫）として報告する。

```
bone_variation = (最大骨長 - 最小骨長) / 中央値骨長
sequence_value = max(bone_variation)
```

- 0.0 が完全に一貫。値は無次元比で、大きいほど体形が時系列で不安定。
- 少なくとも 2 フレーム必要。
- 各骨は全フレームで両端関節の有限な 3 次元座標が必要。
- 1 本も完全に計算できない場合は `unmeasurable`。一部の骨だけ欠ける場合は、
  計算できた骨で値を返し、欠けた骨名を `details.bones_skipped` に明示する。

## 出力形

```json
{
  "schema_version": 1,
  "metric_names": [
    "foot_contact_correctness",
    "stability_margin",
    "body_shape_consistency"
  ],
  "metrics": {
    "foot_contact_correctness": {
      "status": "measured",
      "value": 0.75,
      "unit": "ratio",
      "definition": "...",
      "details": {"correct": 3, "comparisons": 4}
    }
  }
}
```

`metrics` には必ず 3 指標が入ります。測れない場合もキーは残り、
`status` が `unmeasurable`、`reason` に理由が入ります。
