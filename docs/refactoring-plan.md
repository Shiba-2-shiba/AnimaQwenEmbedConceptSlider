# AnimaQwenEmbedConceptSlider リファクタリング計画

最終更新: 2026-05-12

## 目的

`方向性.txt` の方針に沿って、既存 workflow 互換を維持したまま token target mask 対応を追加する。

現行の数式は以下です。

```text
guided_hidden = base_hidden + slider_weight * direction
```

リファクタリング後は、slider ごとに効かせる token 範囲を選べるようにします。

```text
guided_hidden = base_hidden + slider_weight * token_mask * direction
```

これにより、画風や色味のような全体概念は `all`、人物関係・役割・構図のような局所概念は `prefix` / `range` / `soft_prefix_decay` で扱えるようにする。

## 非目標

- 既存 node id `AnimaQwenEmbedConceptSlider` を変更しない。
- 既存 workflow JSON / `widgets_values` の互換性を壊さない。
- `requirements.txt` に新しい依存を追加しない。
- 初期実装で `keyword_anchor` を中途半端に実装しない。
- ComfyUI 外の prompt parser や tokenizer 依存をこのノードに直接持ち込まない。

## 設計方針

1. 既存ノードは互換維持ノードとして残す。
2. token mask は `qwen_slider_math.py` の core math に追加する。
3. 既存ノードは内部的に `target_mode="all"` 相当として扱う。
4. UI 付きの新規ノードとして `AnimaQwenTargetedEmbedConceptSlider` を追加する。
5. `mean_token_delta` と `aligned_sequence_delta` の両方で同じ mask を適用できるようにする。
6. debug 出力には mask 適用後の実効強度を追加する。
7. behavior lock を先に用意してから UI / debug / preset を段階的に広げる。

## 追加する target mode

- `all`
- `prefix`
- `suffix`
- `center`
- `range`
- `soft_prefix_decay`

## V2 ノードの追加 input 案

- `target_mode`
- `target_ratio`
- `target_start_ratio`
- `target_end_ratio`
- `mask_floor`
- `mask_softness`
- `mask_rescale`

初期実装では `mask_softness` と `mask_rescale` は後続タスクに回してもよい。まずは hard mask と `soft_prefix_decay`、`mask_floor` を安定させる。

## 段階計画

### Phase 1: Core math と回帰テスト

目的: UI に触らず、数学層だけを安全に拡張する。

- `TOKEN_TARGET_MODES` を追加する。
- `build_token_mask()` を追加する。
- `apply_qwen_slider_to_tensor()` に optional mask / target config を追加する。
- mask 指定なし、または `target_mode="all"` の場合は既存出力と完全一致させる。
- dtype / device / shape を保持する。
- `mean_token_delta` と `aligned_sequence_delta` の両方をテストする。

### Phase 2: Targeted V2 ノード

目的: 既存ノードを壊さず、target mask UI を持つ新規ノードを追加する。

- `AnimaQwenTargetedEmbedConceptSlider` を `nodes.py` に追加する。
- 既存ノード `AnimaQwenEmbedConceptSlider` は input 順と node id を維持する。
- 新規ノードは V3 schema と `/object_info` に出る metadata を確認する。
- category は既存ノードと同じ `advanced/conditioning/anima` を使う。

### Phase 3: Debug 強化

目的: mask 適用時に「効いていない」のか「局所化で実効強度が下がった」のかを判断できるようにする。

- debug log に `target_mode` を出す。
- `active_token_fraction` を出す。
- `mask_mean` / `mask_min` / `mask_max` を出す。
- `effective_delta_to_base_ratio_after_mask` を出す。
- `debug_log=True` によって guided output が変わらないことをテストする。

### Phase 4: Docs / workflow

目的: token target mask を使う実験導線を用意する。

- `docs/token-targeting.md` を追加する。
- relationship slider 向けの推奨設定を書く。
- `all` / `range` / `soft_prefix_decay` の比較 workflow を追加する。
- 品質タグを先頭に置く場合は `range` で先頭を少し避ける運用を説明する。

### Phase 5: Preset 改修

目的: token targeting 前提で concept pair の品質を上げる。

- relation 系 preset を追加する。
- 人数・年齢・服装・画風が混ざりすぎる pair を避ける。
- `preset-evaluation.md` に評価観点をまとめる。
- `target_mode` 推奨値を preset notes に書くか、別 docs に分離するかを判断する。

## 人物関係 slider の初期推奨設定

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

品質タグが prompt 先頭にある場合は、`target_start_ratio: 0.08` / `target_end_ratio: 0.38` から試す。

## 実装時の確認コマンド

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
```

ComfyUI 実機確認では `/object_info` に既存ノードと V2 ノードが両方表示されること、既存 workflow がそのまま読み込めることを確認する。
