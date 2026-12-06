#!/bin/bash
# Generate RULER prompt files for TokenPowerBench --prompts-file (CPU only; needs internet once).
#
# usage: scripts/ruler/gen_ruler.sh TOKENIZER_DIR OUT_DIR
#   TOKENIZER_DIR  a Qwen3.5 model folder (2B/4B/9B share one tokenizer), e.g. /data/fly-dvfs/TokenPowerBench/Qwen3.5-2B
#   OUT_DIR        e.g. /data/fly-dvfs/TokenPowerBench/ruler  (git-ignored; never commit the generated data)
# env:
#   RULER_LENGTHS   target lengths in tokens (default "16384"; RULER fills prompt + task cap <= length)
#   RULER_NUM       prompts per length file (default 1024; tasks mixed in equal shares, seed 42)
#   RULER_PER_TASK  unique samples generated per task and length (default 100 -> 1300 for 13 tasks)
#   RULER_COMMIT    NVIDIA/RULER commit (default db43f92, checked Dec 2026)
#   RULER_TASKS     task list (default: all 13 standard RULER tasks)
#   PYTHON          interpreter for the private venv (default python3)
# Output: OUT_DIR/prompts/ruler_<L>.json (JSON array of strings), ruler_<L>.meta.jsonl (task + gold answer per prompt),
#         OUT_DIR/ruler_token_stats.json (exact token counts with TOKENIZER_DIR), OUT_DIR/MANIFEST.txt (sources + sha256).
# Generate once, then copy prompts/ to the other servers and compare the sha256 in MANIFEST.txt.
set -euo pipefail
[[ $# -eq 2 ]] || { sed -n 2,18p "$0"; exit 2; }
TOK="$(readlink -f "$1")"; OUT="$2"
LENGTHS="${RULER_LENGTHS:-16384}"; NUM="${RULER_NUM:-1024}"; PER_TASK="${RULER_PER_TASK:-100}"
COMMIT="${RULER_COMMIT:-db43f92}"; PY="${PYTHON:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
[[ -f "$TOK/tokenizer.json" || -f "$TOK/tokenizer_config.json" ]] || { echo "no tokenizer in $TOK"; exit 2; }
mkdir -p "$OUT"; OUT="$(readlink -f "$OUT")"; cd "$OUT"

# private venv: keeps RULER's dependencies out of the TokenPowerBench venv
if [[ ! -x .venv/bin/python ]]; then
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q transformers tokenizers numpy scipy nltk wonderwords pyyaml tenacity html2text beautifulsoup4 tqdm
fi
export PATH="$OUT/.venv/bin:$PATH"   # RULER's prepare.py calls `python`
python -c "from transformers import AutoTokenizer as A; t=A.from_pretrained('$TOK'); print('tokenizer', type(t).__name__, len(t))"

[[ -d RULER/.git ]] || git clone -q https://github.com/NVIDIA/RULER.git
git -C RULER checkout -q "$COMMIT"
J="$OUT/RULER/scripts/data/synthetic/json"

# english_words.json is a git-lfs file in RULER (used by cwe)
if head -c 40 "$J/english_words.json" | grep -q git-lfs; then
  curl -fsSL -o "$J/english_words.json" "https://media.githubusercontent.com/media/NVIDIA/RULER/$COMMIT/scripts/data/synthetic/json/english_words.json"
fi
# QA sources (qa_1 SQuAD v2 dev, qa_2 HotpotQA dev distractor)
[[ -s "$J/squad.json" ]] || curl -fsSL -o "$J/squad.json" https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json \
  || curl -fsSL -o "$J/squad.json" https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json
[[ " ${RULER_TASKS:-qa_2} " != *" qa_2 "* || -s "$J/hotpotqa.json" ]] || curl -fsSL -o "$J/hotpotqa.json" http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json \
  || curl -fsSL -o "$J/hotpotqa.json" https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json
# Paul Graham essays (niah essay haystack, vt): RULER's own downloader; fallback = the 49-essay copy in gkamradt/LLMTest_NeedleInAHaystack
if [[ ! -s "$J/PaulGrahamEssays.json" ]]; then
  ( cd "$J" && python download_paulgraham_essay.py ) > "$OUT/essays_download.log" 2>&1 || true
  echo "RULER downloader (paulgraham.com)" > "$OUT/essays_source.txt"
fi
if [[ ! -s "$J/PaulGrahamEssays.json" ]] || ! python -c "import json,sys; sys.exit(len(json.load(open('$J/PaulGrahamEssays.json'))['text'].split()) < 50000)"; then
  echo "fallback: gkamradt/LLMTest_NeedleInAHaystack PaulGrahamEssays/*.txt" > "$OUT/essays_source.txt"
  [[ -d pg/.git ]] || git clone -q --depth 1 https://github.com/gkamradt/LLMTest_NeedleInAHaystack.git pg
  python - "$OUT/pg/needlehaystack/PaulGrahamEssays" "$J/PaulGrahamEssays.json" <<'PY'
import glob, json, sys
fs = sorted(glob.glob(sys.argv[1] + "/*.txt"))
json.dump({"text": "".join(open(f).read() for f in fs)}, open(sys.argv[2], "w"))
print("essays from", len(fs), "files")
PY
fi
python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

TASKS="${RULER_TASKS:-niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2}"
NSPEC=""
for L in $LENGTHS; do
  echo "generating L=$L ($PER_TASK per task) $(date -Is)"
  for T in $TASKS; do
    ( cd RULER/scripts/data && python prepare.py --save_dir "$OUT/gen/$L" --benchmark synthetic --task "$T" \
        --tokenizer_path "$TOK" --tokenizer_type hf --max_seq_length "$L" --model_template_type base \
        --num_samples "$PER_TASK" --random_seed 42 ) > "$OUT/gen_${L}_${T}.log" 2>&1 &
  done
  wait
  for T in $TASKS; do
    n=$(wc -l < "$OUT/gen/$L/$T/validation.jsonl" 2>/dev/null || echo 0)
    [[ "$n" -eq "$PER_TASK" ]] || { echo "FAILED: $T at $L has $n/$PER_TASK rows, see $OUT/gen_${L}_${T}.log"; exit 1; }
  done
  NSPEC="$NSPEC $L=$NUM"
done
python -I "$HERE/make_ruler_prompts.py" "$OUT/gen" "$OUT/prompts" $NSPEC
python -I "$HERE/ruler_tokens.py" "$TOK" "$OUT/gen" "$OUT/ruler_token_stats.json"
{
  echo "generated $(date -Is) on $(hostname)"
  echo "RULER commit $(git -C RULER rev-parse --short HEAD), tokenizer $TOK, lengths [$LENGTHS], $PER_TASK per task, $NUM per file"
  echo "essays: $(cat essays_source.txt 2>/dev/null || echo unknown)"
  ( cd prompts && sha256sum ./*.json )
} > MANIFEST.txt
cat MANIFEST.txt
