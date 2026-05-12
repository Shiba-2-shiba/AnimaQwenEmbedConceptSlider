# Token Targeting

最終更新: 2026-05-12

`AnimaQwenTargetedEmbedConceptSlider` は、concept direction を全 token に一律適用する代わりに、指定した token 範囲へ局所的に適用するノードです。

```text
guided_hidden = base_hidden + slider_weight * token_mask * direction
```

既存の `AnimaQwenEmbedConceptSlider` は互換維持用です。従来と同じ全体適用を使う場合は既存ノード、token 範囲を指定したい場合は targeted ノードを使います。

## Target modes

- `all`: 全 token に適用する。既存ノード相当。
- `prefix`: prompt 前半に適用する。
- `suffix`: prompt 後半に適用する。
- `center`: prompt 中央付近に適用する。
- `range`: `target_start_ratio` から `target_end_ratio` の範囲に適用する。
- `soft_prefix_decay`: 先頭 token ほど強く、後ろほど弱く適用する。

## Inputs

- `target_mode`: mask の種類。
- `target_ratio`: `prefix` / `suffix` / `center` / `soft_prefix_decay` の幅や減衰量。
- `target_start_ratio`: `range` の開始位置。
- `target_end_ratio`: `range` の終了位置。
- `mask_floor`: 範囲外にも残す最小適用量。

`mask_floor=0.0` では範囲外に delta は乗りません。`mask_floor=0.05` なら範囲外にも 5% の delta が乗ります。

## 人物関係・構図向けの初期設定

人物関係、距離感、役割、構図は prompt の先頭から中盤に書かれやすいため、まずは `range` を推奨します。

```text
direction_mode: mean_token_delta
normalize_delta: false
clamp_delta_norm: 10-25
target_mode: range
target_start_ratio: 0.05
target_end_ratio: 0.35
mask_floor: 0.05
slider_weight: -2 to 2 sweep
```

品質タグを prompt の先頭に置く場合は、品質タグを避けるために次から試します。

```text
target_mode: range
target_start_ratio: 0.08
target_end_ratio: 0.38
mask_floor: 0.05
```

## Prompt ordering

token targeting は prompt 順序の影響を受けます。人物関係 slider を試す場合は、関係性や構図の block を先頭寄りに置くと確認しやすくなります。

```text
two adult characters with a close familiar relationship,
standing close together, natural interaction,
masterpiece, best quality, anime style, ...
```

または、次のような block 順を使います。

```text
[relationship block],
[subject block],
[composition block],
[style block],
[quality block]
```

品質タグを先頭に固定したい workflow では、品質タグへの直接適用を避けるために `range` の開始位置を少し後ろへずらします。

```text
masterpiece, best quality, anime style,
two adult characters with a close familiar relationship,
standing close together, natural interaction, ...

target_mode: range
target_start_ratio: 0.08
target_end_ratio: 0.38
mask_floor: 0.05
```

同梱 workflow:

- `examples/anima_qwen_target_mask_comparison.json`: `all` / `range` / `soft_prefix_decay` の比較。
- `examples/anima_qwen_relation_slider_targeted.json`: relation preset と `range` targeting の初期確認。

## Debug

`debug_log=True` では、通常の tensor diagnostics に加えて mask summary が出力されます。

- `target_mode`
- `active_token_fraction`
- `mask_mean`
- `mask_min`
- `mask_max`
- `effective_delta_to_base_ratio_after_mask`

`target_mode` を `all` から `range` に変えると active token 数が減るため、同じ `slider_weight` でも視覚効果が弱く見える場合があります。その場合は `mask_floor`、`clamp_delta_norm`、`slider_weight` を sweep してください。

## Deferred

`keyword_anchor` は初期実装には含めていません。このノードは raw prompt text や Qwen tokenizer の token span を安全に受け取っていないため、文字列から hidden state の token 位置を推定する実装は後続設計に分離します。
