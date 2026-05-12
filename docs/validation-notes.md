# AnimaQwenEmbedConceptSlider Validation Notes

最終更新: 2026-05-12

## 目的

`AnimaQwenEmbedConceptSlider` は、Anima の通常 Qwen text-conditioning hidden state を推論時に直接編集する ComfyUI custom node です。

CLIP pooled adapter 方式の `Anima CLIP Concept Slider` とは別系統です。この実装は `MODEL` を patch せず、`CONDITIONING -> CONDITIONING` として動作します。

```text
guided_hidden = base_hidden + slider_weight * direction
direction = Qwen(positive_concept) - Qwen(negative_concept)
```

## 実装済み

- `Anima Qwen Embed Concept Slider`
  - node id: `AnimaQwenEmbedConceptSlider`
  - 入力: base / positive concept / negative concept の `CONDITIONING`
  - 出力: guided `CONDITIONING`
  - direction mode:
    - `mean_token_delta`
    - `aligned_sequence_delta`
- `debug_log`
  - 有効時に ComfyUI console へ tensor diagnostics を出力します。
  - 出力内容: shape, dtype, device, norm, max_abs, metadata keys, raw_delta, effective_delta, effective_delta_to_base_ratio
- `Anima Qwen Slider Preset Loader`
  - node id: `AnimaQwenSliderPresetLoader`
  - `Anima CLIP Concept Slider` と同じ preset 形式を使用します。
  - original prompt と slider concept prompt を workflow 上で分離するための node です。
- preset files
  - `presets/face_sliders.json`
  - `presets/expression_sliders.json`
  - `presets/effect_sliders.json`
  - `presets/style_sliders.json`
  - `presets/relation_sliders.json`
- example workflows
  - `examples/anima_qwen_embed_concept_slider_default.json`
  - `examples/anima_qwen_embed_concept_slider_debug.json`
  - `examples/anima_qwen_embed_concept_slider_preset.json`
  - `examples/anima_qwen_target_mask_comparison.json`
  - `examples/anima_qwen_relation_slider_targeted.json`
- `Anima Qwen Targeted Embed Concept Slider`
  - node id: `AnimaQwenTargetedEmbedConceptSlider`
  - 既存ノード互換を維持したまま token target mask UI を追加します。
  - target mode:
    - `all`
    - `prefix`
    - `suffix`
    - `center`
    - `range`
    - `soft_prefix_decay`

## 主要ファイル / documents

- `nodes.py`
  - ComfyUI V3 node schema and registration.
  - `AnimaQwenEmbedConceptSlider` and `AnimaQwenSliderPresetLoader` live here.
- `qwen_slider_math.py`
  - Tensor shape validation, token alignment, delta normalization/clamping, and guided tensor math.
  - Token target mask construction and masked guided tensor math.
- `conditioning_utils.py`
  - ComfyUI `CONDITIONING` wrapper handling and debug logging.
- `preset_loader.py`
  - JSON preset loading and validation.
- `tests/`
  - Unit tests for slider math, conditioning wrapper, and preset loader.
- `docs/implementation-notes.md`
  - Earlier implementation notes.

## 現在の推奨 workflow

まずは以下を使ってください。

```text
examples/anima_qwen_embed_concept_slider_preset.json
```

この workflow は次のように分かれています。

- `Original Anima prompt`
  - 通常の positive / negative prompt。
  - 生成主題はここに書きます。
- `Slider concept preset branch`
  - preset loader から positive / negative concept prompt を出します。
  - ここは slider 用 concept のみです。
- `Qwen Concept Slider`
  - original positive conditioning に concept delta を加えます。

重要: preset prompt を original prompt に混ぜないでください。original prompt は `base_conditioning`、preset prompt は `positive_concept_conditioning` / `negative_concept_conditioning` に分けます。

## 実生成ログから分かったこと

ユーザーが `slider_weight = -2, -1, 0, 1, 2` で複数生成したログでは、node は想定どおり実行されています。

確認済みの比率:

```text
-2.0 -> effective_delta_to_base_ratio = 0.44005
-1.0 -> effective_delta_to_base_ratio = 0.220025
 0.0 -> effective_delta_to_base_ratio = 0.0
 1.0 -> effective_delta_to_base_ratio = 0.220025
 2.0 -> effective_delta_to_base_ratio = 0.44005
```

これは `slider_weight` に対して実効 delta が線形に変化していることを示します。

画像も weight ごとに変化したとの報告があります。したがって、現時点での問題は「node が効いていない」ではなく、「preset / prompt pair がどれだけ安定した概念方向として働くか」です。

## 注意点

- `normalize_delta=True` だと direction norm が 1.0 まで縮みます。
  - base norm が数百程度になるため、weight が小さいと視覚変化は弱いです。
- debug workflow は意図的に強めです。
  - `normalize_delta=false`
  - `clamp_delta_norm=25.0`
  - `debug_log=true`
- `effective_delta_to_base_ratio` が `0.03` 未満なら、視覚確認には弱すぎる可能性があります。
- `±2.0` で ratio が約 `0.44` になるケースがあり、これはかなり強い perturbation です。
- `aligned_sequence_delta` は未評価です。
  - concept prompt と base prompt の token index は意味的に対応しないため、まずは `mean_token_delta` を優先してください。

## 検証済みコマンド

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
```

直近では unit test は 14 tests OK です。

2026-05-12 の token target mask 追加後:

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
```

結果: 26 tests OK、py_compile OK。

2026-05-12 の V2 workflow 追加後:

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
python -m json.tool examples\anima_qwen_target_mask_comparison.json
python -m json.tool examples\anima_qwen_relation_slider_targeted.json
```

結果: 26 tests OK、py_compile OK、追加 workflow JSON OK。全 `examples/*.json` の node/link 参照整合性も OK。

## 未検証 / 次にやること

- ComfyUI `/object_info` で以下が表示されるか確認する。
  - `Anima Qwen Embed Concept Slider`
  - `Anima Qwen Slider Preset Loader`
- `examples/anima_qwen_embed_concept_slider_preset.json` を ComfyUI 上で読み込み、preset loader の string output が `CLIPTextEncode` に接続された状態で動くか確認する。
- `face:mature_face` 以外の preset を sweep する。
  - `expression:smile`
  - `effect:smoke_density`
  - `style:line_weight`
- positive / negative concept を入れ替えた時、変化方向が反転するか確認する。
- `clamp_delta_norm` の実用範囲を探る。
  - 候補: `10`, `15`, `25`
- `debug_log` は常用ではなく検証時のみ有効にする。
- `AnimaQwenTargetedEmbedConceptSlider` を `/object_info` で確認する。
- `target_mode=all` と既存ノードの出力が実生成 workflow 上でも一致するか確認する。
- `range` / `soft_prefix_decay` で人物関係 prompt の sweep を行う。
- `examples/anima_qwen_target_mask_comparison.json` を読み込み、同 seed で `all` / `range` / `soft_prefix_decay` の差分を確認する。
- `examples/anima_qwen_relation_slider_targeted.json` を読み込み、`relation:relation_closeness` の正負 sweep を確認する。

## 判断メモ

現状は MVP としては成立しています。node の数値経路は動いており、weight に対する実効 delta も線形です。

ただし、これは CLIP pooled adapter slider と同じ安定性を保証するものではありません。Qwen hidden state に直接 delta を足す方式なので、品質は concept prompt pair と base prompt の相性にかなり依存します。

次の実装者は、まず preset workflow の ComfyUI 実機確認と representative preset の視覚評価表作成に進むのが良いです。
