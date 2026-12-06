# RULER prompts for TokenPowerBench

Prefill-heavy workload: NVIDIA RULER (arXiv 2404.06654, Apache-2.0) synthetic long-context tasks,
13 standard tasks mixed in equal shares. Each prompt is filled with the model's tokenizer so that
prompt + task answer cap <= target length; answers are short (task caps 30–128 tokens).

Generate once on a server (CPU only, needs internet once), then copy `prompts/` to the other servers:

    bash scripts/ruler/gen_ruler.sh /data/fly-dvfs/TokenPowerBench/Qwen3.5-2B /data/fly-dvfs/TokenPowerBench/ruler

Defaults: 16K (`RULER_LENGTHS=16384`), 100 unique samples per task (1,300), 1,024 prompts in
`prompts/ruler_16384.json`. Check `MANIFEST.txt` (sha256) after copying. The generated data is git-ignored.

Run:

    tokenpowerbench --model … --prompts-file ruler/prompts/ruler_16384.json --num-samples 1024 \
      --batch-sizes 64 --output-tokens 128 --max-model-len 16512 --seed 42 --language-model-only …

`--max-model-len` = length + 128, because one `--output-tokens 128` is used for all tasks and qa/vt prompts
can reach length − 32. `--min-words/--max-words` do not apply to `--prompts-file`.

Files: `gen_ruler.sh` (clone RULER at a pinned commit, fetch sources, generate), `make_ruler_prompts.py`
(RULER jsonl → JSON array + meta with task and gold answers), `ruler_tokens.py` (token stats per task).
