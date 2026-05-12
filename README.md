# Anima Qwen Embed Concept Slider

Anima の Qwen text-conditioning hidden state を、推論時に直接編集するための ComfyUI custom node です。

CLIP pooled guidance slider とは別系統のノードです。このノードは Qwen の `CONDITIONING` tensor を直接変更します。

```text
guided_hidden = base_hidden + slider_weight * direction
direction = Qwen(positive_concept) - Qwen(negative_concept)
```

## ノード

`Anima Qwen Embed Concept Slider`

入力:

- `base_conditioning`
- `positive_concept_conditioning`
- `negative_concept_conditioning`
- `slider_weight`
- `direction_mode`
- `normalize_delta`
- `delta_scale`
- `clamp_delta_norm`
- `debug_log`

出力:

- `guided_conditioning`

### Token-targeted ノード

`Anima Qwen Targeted Embed Concept Slider`

既存ノード互換を保ったまま、concept direction を指定 token 範囲へ局所適用するノードです。

追加入力:

- `target_mode`
- `target_ratio`
- `target_start_ratio`
- `target_end_ratio`
- `mask_floor`

`target_mode: all` は既存ノード相当です。人物関係・役割・構図のような概念は `range` や `soft_prefix_decay`、画風・色味・全体雰囲気は `all` から試してください。

## インストール

ComfyUI の `custom_nodes` ディレクトリに、このリポジトリを clone してください。

```powershell
git clone https://github.com/Shiba-2-shiba/AnimaQwenEmbedConceptSlider.git
```

追加の Python package は不要です。

## プリセットローダー

`Anima Qwen Slider Preset Loader`

このノードは、通常の生成プロンプトと slider 用の concept prompt を分けて扱うために使います。以下のように接続してください。

- `positive_concept_prompt` -> `positive_concept_conditioning` 専用の Qwen `CLIPTextEncode`
- `negative_concept_prompt` -> `negative_concept_conditioning` 専用の Qwen `CLIPTextEncode`

プリセットの prompt を、通常の positive prompt に混ぜないでください。通常の生成プロンプトは別の `CLIPTextEncode` に入れ、その出力を `base_conditioning` へ接続します。

同梱プリセットは CLIP slider の preset 形式に合わせており、`face`、`expression`、`effect`、`style`、`relation` カテゴリを含みます。

## Direction Mode

`mean_token_delta` がデフォルトです。positive / negative concept の hidden state を token 方向に平均し、その差分を base prompt の各 token に broadcast します。concept prompt の長さが違っていても扱いやすいため、最初に試す mode として推奨します。

`aligned_sequence_delta` は、concept hidden state を base token 長に合わせて truncate / zero-pad し、token ごとの差分を適用します。より強めの mode なので、まず `mean_token_delta` で動作確認してから試してください。

## 最初の推奨 sweep

seed、model、latent size、sampler、prompt を固定し、`slider_weight` だけを変えて確認してください。

```text
-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0
```

初期設定:

```text
direction_mode: mean_token_delta
normalize_delta: true
delta_scale: 1.0
clamp_delta_norm: 0.0
debug_log: false
```

workflow の検証時は `debug_log` を有効にすると、tensor shape、dtype/device、norm、metadata key などが ComfyUI console に出力されます。
debug 用 workflow は、conditioning 経路が効いているかを確認しやすくするため、意図的に `normalize_delta: false` と `clamp_delta_norm: 25.0` を使っています。
`effective_delta_to_base_ratio` がだいたい `0.03` 未満の場合、視覚確認には slider の効果が弱すぎる可能性があります。

## サンプル workflow

- `examples/anima_qwen_embed_concept_slider_default.json`
- `examples/anima_qwen_embed_concept_slider_debug.json`
- `examples/anima_qwen_embed_concept_slider_preset.json`
- `examples/anima_qwen_target_mask_comparison.json`
- `examples/anima_qwen_relation_slider_targeted.json`

## 開発メモ

- `docs/implementation-notes.md` - 実装方針と MVP メモ
- `docs/validation-notes.md` - 現在の検証状況、推奨 workflow、残りの確認項目
- `docs/token-targeting.md` - targeted ノードと token mask の使い方
- `docs/preset-evaluation.md` - preset 評価観点
- `docs/refactoring-plan.md` - token target mask リファクタリング計画
- `docs/refactoring-progress.md` - リファクタリング進捗
- `docs/refactoring-tasks.md` - 実装チェックリスト

## テスト

```powershell
python -m unittest discover -s tests
python -m py_compile __init__.py nodes.py conditioning_utils.py qwen_slider_math.py preset_loader.py
```

## ライセンス

MIT. 詳細は `LICENSE` を参照してください。
