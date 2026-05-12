# Preset Evaluation

最終更新: 2026-05-12

この文書は、token targeting 前提の preset を評価するためのメモです。

## 評価原則

- 変えたい軸を 1 つに絞る。
- 人数、年齢、服装、画風、画角を positive / negative でなるべく固定する。
- relation 系 preset は `target_mode=range` または `soft_prefix_decay` で確認する。
- `slider_weight` は seed、model、latent size、sampler、base prompt を固定して sweep する。
- `target_mode=all` の結果も比較し、局所適用が本当に安定化に寄与しているか確認する。

## 推奨 sweep

```text
slider_weight: -2.0, -1.0, 0.0, 1.0, 2.0
direction_mode: mean_token_delta
normalize_delta: false
clamp_delta_norm: 10, 15, 25
target_mode: range
target_start_ratio: 0.05
target_end_ratio: 0.35
mask_floor: 0.05
```

品質タグが先頭にある prompt では、次も比較します。

```text
target_start_ratio: 0.08
target_end_ratio: 0.38
```

## 評価表

| Preset | 変えたい軸 | 固定したい軸 | 推奨 target | 確認項目 |
| --- | --- | --- | --- | --- |
| `relation:relation_closeness` | 距離感、相互作用 | 人数、年齢、服装、画風 | `range` | 近接・離隔が出るか、人数が崩れないか |
| `relation:friendship_intimacy` | 友好的な親密さ | 人数、年齢、服装、画風 | `range` / `soft_prefix_decay` | 表情や視線だけでなく body language が変わるか |
| `relation:protective_relation` | 保護的な立ち位置 | 人数、年齢、服装、画風 | `range` | pose が破綻せず、構図だけが過度に変わらないか |

## 記録する項目

- model / checkpoint
- seed
- base prompt
- positive concept prompt
- negative concept prompt
- `slider_weight`
- `direction_mode`
- `normalize_delta`
- `clamp_delta_norm`
- `target_mode`
- `target_start_ratio`
- `target_end_ratio`
- `mask_floor`
- 視覚変化の有無
- 破綻内容
- 次に試す設定
