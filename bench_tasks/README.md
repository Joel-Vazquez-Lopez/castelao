# Extra lm-eval tasks and prompts

- `galcola_fixed`, `parafrases_gl_fixed`, `xstorycloze_gl_fixed`: lm-eval's galician_bench tasks (v1.0)
  pointed at the files their datasets really have (their READMEs name files that do not exist),
  at pinned revisions. Otherwise unchanged.
- `gl_utils.py`: reuses galician_bench's own document processing.
- `drift_prompts_gl.jsonl`: 200 questions from proxectonos/truthfulqa_gl (Apache-2.0, generation split,
  revision 4e466dc0), shuffled with seed 0. Used by `layermap drift` to see which language the model
  answers Galician questions in. Evaluation only; never training data.
- `steer_sweep_prompts_gl.jsonl`: the next 40 questions of the same shuffle (no overlap with the
  200 above), used only to choose a steering layer and strength.
