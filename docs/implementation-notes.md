# Anima Qwen Embed Concept Slider 実装メモ

最終更新: 2026-05-06

## 方針

CLIP pooled adapter 方式ではなく、Anima の通常 prompt conditioning に入る Qwen hidden state を直接編集する。

```text
guided_hidden = base_hidden + slider_weight * direction
direction = Qwen(positive_concept) - Qwen(negative_concept)
```

初期実装は `CONDITIONING -> CONDITIONING` ノードにする。`MODEL` patch は不要。

## 初期 MVP

- node: `AnimaQwenEmbedConceptSlider`
- display: `Anima Qwen Embed Concept Slider`
- default mode: `mean_token_delta`
- aggressive mode: `aligned_sequence_delta`
- debug logging: optional `debug_log` input prints tensor summaries to the ComfyUI console
- preset loader: `AnimaQwenSliderPresetLoader` separates original prompt conditioning from slider concept prompts
- tests: tensor math + conditioning wrapper
- default workflow: `examples/anima_qwen_embed_concept_slider_default.json`

## 未検証

- ComfyUI `/object_info`
- 実際の Anima 生成
- `mean_token_delta` と `aligned_sequence_delta` の視覚比較
