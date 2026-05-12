# リファクタリングタスク

最終更新: 2026-05-12

## Phase 1: Core math

- [x] `qwen_slider_math.py` に `TOKEN_TARGET_MODES` を追加する。
- [x] `build_token_mask(base_hidden, target_mode, target_ratio, target_start_ratio, target_end_ratio, mask_floor)` を追加する。
- [x] `target_mode="all"` が all-ones mask を返すことをテストする。
- [x] `prefix` が先頭 token 範囲だけを 1 にすることをテストする。
- [x] `suffix` が末尾 token 範囲だけを 1 にすることをテストする。
- [x] `center` が中央 token 範囲だけを 1 にすることをテストする。
- [x] `range` が start/end ratio の順序入れ替えにも耐えることをテストする。
- [x] `soft_prefix_decay` が token index に対して単調減少することをテストする。
- [x] `mask_floor > 0` のとき範囲外にも floor 分が乗ることをテストする。
- [x] `build_token_mask()` が base hidden の dtype / device を保持することをテストする。
- [x] `apply_qwen_slider_to_tensor()` に optional target config を追加する。
- [x] target config 未指定時に既存出力と完全一致することをテストする。
- [x] `mean_token_delta` で mask が `[B, T, 1] * [B, 1, C]` として broadcast されることをテストする。
- [x] `aligned_sequence_delta` で mask が `[B, T, 1] * [B, T, C]` として適用されることをテストする。

## Phase 2: Targeted V2 node

- [x] `nodes.py` に `AnimaQwenTargetedEmbedConceptSlider` を追加する。
- [x] 既存 `AnimaQwenEmbedConceptSlider` の node id / input 順 / output を変更しない。
- [x] V2 ノードに `target_mode` input を追加する。
- [x] V2 ノードに `target_ratio` input を追加する。
- [x] V2 ノードに `target_start_ratio` / `target_end_ratio` input を追加する。
- [x] V2 ノードに `mask_floor` input を追加する。
- [x] V2 ノードの default を既存ノード相当の `target_mode="all"` にする。
- [x] `AnimaQwenEmbedConceptSliderExtension.get_node_list()` に V2 ノードを追加する。
- [ ] `/object_info` 上で既存ノードと V2 ノードが両方表示されることを確認する。

## Phase 3: Debug

- [x] `conditioning_utils.py` に mask summary helper を追加する。
- [x] debug log に `target_mode` を追加する。
- [x] debug log に `active_token_fraction` を追加する。
- [x] debug log に `mask_mean` / `mask_min` / `mask_max` を追加する。
- [x] debug log に `effective_delta_to_base_ratio_after_mask` を追加する。
- [x] `debug_log=True` でも guided output が変わらないことをテストする。

## Phase 4: Docs / workflows

- [x] `docs/token-targeting.md` を追加する。
- [x] `README.md` に V2 ノードの短い説明を追加する。
- [x] `docs/implementation-notes.md` に token target mask の設計判断を追記する。
- [x] `docs/validation-notes.md` に token targeting の検証項目を追記する。
- [x] `examples/` に target mask 比較 workflow を追加する。
- [x] relationship slider 用 workflow を追加する。
- [x] 品質タグを先頭に置く prompt と `range` mode の運用例を書く。

## Phase 5: Preset / evaluation

- [x] relation 系 preset の候補を設計する。
- [x] `relation_closeness` の positive / negative pair を追加する。
- [x] `friendship_intimacy` の positive / negative pair を追加する。
- [x] `protective_relation` の positive / negative pair を追加する。
- [x] pair ごとに変えたい軸、固定したい軸、推奨 target mode を記録する。
- [x] `docs/preset-evaluation.md` を追加する。
- [ ] relation 系 preset を sweep して破綻しやすい条件を記録する。

## Quality gates

- [x] `python -m unittest discover -s tests`
- [x] `python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py`
- [x] 既存 example workflow の JSON 読み込み確認。
- [ ] 既存 example workflow の ComfyUI 読み込み確認。
- [x] V2 example workflow の JSON 読み込み確認。
- [ ] V2 example workflow の ComfyUI 読み込み確認。
- [ ] ComfyUI `/object_info` 確認。

## Deferred

- [ ] `keyword_anchor`
- [ ] 複数 anchor / phrase span 対応。
- [ ] tokenizer 情報を安全に渡す node contract。
- [ ] attention map 連動。
- [ ] `mask_rescale` の仕様確定。
- [ ] 汎用 `mask_softness` の仕様確定。
