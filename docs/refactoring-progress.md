# リファクタリング進捗

最終更新: 2026-05-12

## 現在の状態

現行実装は MVP として成立している。`AnimaQwenEmbedConceptSlider` は Qwen hidden state に concept delta を加算し、`slider_weight` に応じて実効 delta が線形に変化することが確認済み。

token target mask の core math、V2 ノード、debug summary、relation preset、V2 example workflow の初期追加まで完了。次の主作業は ComfyUI 実機確認と実生成 sweep。

## 完了済み

- `CONDITIONING -> CONDITIONING` 方式の既存ノードを実装済み。
- `mean_token_delta` と `aligned_sequence_delta` を実装済み。
- tensor math / conditioning wrapper / preset loader の unit test が存在する。
- `debug_log` に shape / dtype / device / norm / effective delta ratio を出す仕組みがある。
- preset loader と example workflow が存在する。
- `方向性.txt` で token target mask 方針を整理済み。
- このリファクタリング管理文書を追加済み。
- `qwen_slider_math.py` に `TOKEN_TARGET_MODES` と `build_token_mask()` を追加済み。
- `apply_qwen_slider_to_tensor()` に optional target config を追加済み。
- `conditioning_utils.py` に target config と mask debug summary を追加済み。
- `AnimaQwenTargetedEmbedConceptSlider` を追加済み。
- `docs/token-targeting.md` と `docs/preset-evaluation.md` を追加済み。
- relation 系 preset を追加済み。
- `examples/anima_qwen_target_mask_comparison.json` を追加済み。
- `examples/anima_qwen_relation_slider_targeted.json` を追加済み。

## 未着手

- ComfyUI `/object_info` で既存ノードと V2 ノードが両方表示されることの確認。
- 既存 example workflow の ComfyUI 読み込み確認。
- V2 target mask 比較 workflow の ComfyUI 読み込み確認。
- relationship slider 用 workflow の ComfyUI 読み込み確認。
- relation 系 preset の実生成 sweep。

## 次の実装着手条件

Phase 1 の behavior lock は unit test で追加済み。

- 現行 `apply_qwen_slider_to_tensor()` の `target_mode="all"` 相当が既存出力と一致するテスト。
- `mean_token_delta` の broadcast 既存挙動を壊していないことのテスト。
- `aligned_sequence_delta` の pad / truncate 既存挙動を壊していないことのテスト。

## 直近の判断

- `keyword_anchor` は初期実装に含めない。
- 既存ノードを V2 化して input を増やすのではなく、新規ノードを追加した。
- `mask_floor` は Phase 1 から追加した。
- `mask_softness` と `mask_rescale` は仕様が膨らみやすいため、初期実装では後回し可能。

## 検証履歴

既存 docs に記録されている直近の検証:

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
```

結果: 14 tests OK と記録あり。

この文書作成後の確認:

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
```

結果: 26 tests OK、py_compile OK。

V2 example workflow 追加後の確認:

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
python -m json.tool examples\anima_qwen_target_mask_comparison.json
python -m json.tool examples\anima_qwen_relation_slider_targeted.json
```

結果: 26 tests OK、py_compile OK、追加 workflow JSON OK。全 `examples/*.json` の node/link 参照整合性も OK。

## 既知リスク

- mask 適用により active token 数が減るため、同じ `slider_weight` でも視覚効果が弱く見える可能性がある。
- `aligned_sequence_delta` は base prompt と concept prompt の token 位置対応が意味的に保証されない。
- ComfyUI V3 node schema 上、新規 input 追加は既存ノードではなく V2 ノードに閉じる必要がある。
- relation 系 concept pair は人数・年齢・構図・画風が混ざると slider として不安定になりやすい。
- 追加 workflow は JSON と node/link 整合性のみ確認済みで、ComfyUI UI 上の読み込みは未確認。
