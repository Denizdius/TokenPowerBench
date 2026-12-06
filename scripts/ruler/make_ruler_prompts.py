"""Turn RULER prepare.py output into TokenPowerBench --prompts-file JSON arrays.

Usage: python3 -I make_ruler_prompts.py GEN_ROOT OUT_DIR [N_PER_LENGTH ...]
  GEN_ROOT: <max_seq_length>/<task>/validation.jsonl (RULER layout, base template)
  N_PER_LENGTH: e.g. 4096=1024 16384=256 32768=128 (default: all rows)
Writes OUT_DIR/ruler_<L>.json (JSON array of prompt strings, tasks mixed and shuffled
with seed 42, prompt = input + answer_prefix) and ruler_<L>.meta.jsonl (task, gold answers).
"""
import json, os, sys, glob, random
root, out, *ns = sys.argv[1:]
want = {int(k): int(v) for k, v in (x.split('=') for x in ns)}
os.makedirs(out, exist_ok=True)
for Ldir in sorted(glob.glob(os.path.join(root, '*')), key=lambda p: (len(p), p)):
    if not os.path.basename(Ldir).isdigit():
        continue
    L = int(os.path.basename(Ldir))
    rows = []
    for f in sorted(glob.glob(os.path.join(Ldir, '*', 'validation.jsonl'))):
        task = os.path.basename(os.path.dirname(f))
        rows += [dict(task=task, **json.loads(l)) for l in open(f)]
    rng = random.Random(42)
    rng.shuffle(rows)
    n = want.get(L, len(rows))
    if n > len(rows):
        sys.exit(f"{L}: asked for {n} prompts but only {len(rows)} rows were generated")
    # round-robin over tasks so every task gets an equal share, order stays random
    by = {}
    for r in rows:
        by.setdefault(r['task'], []).append(r)
    pick, i = [], 0
    while len(pick) < n:
        for t in sorted(by):
            if i < len(by[t]) and len(pick) < n:
                pick.append(by[t][i])
        i += 1
    rng.shuffle(pick)
    json.dump([r['input'] + r['answer_prefix'] for r in pick], open(os.path.join(out, f'ruler_{L}.json'), 'w'))
    with open(os.path.join(out, f'ruler_{L}.meta.jsonl'), 'w') as fh:
        for r in pick:
            fh.write(json.dumps(dict(task=r['task'], index=r['index'], outputs=r['outputs'], length=r['length'])) + '\n')
    print(L, len(pick), 'prompts from', len(by), 'tasks')
