"""Token stats for RULER jsonl files (NVIDIA/RULER prepare.py output).

Usage: python3 -I ruler_tokens.py TOKENIZER GEN_ROOT OUT_JSON
TOKENIZER: tokenizers .json file or HF model dir (e.g. the Qwen3.5-2B folder on a server).
GEN_ROOT: folder with <max_seq_length>/<task>/validation.jsonl (RULER layout).
The prompt sent to the model is input + answer_prefix (RULER's own convention).
"""
import json, sys, glob, os, statistics
tok_src, root, out = sys.argv[1:4]
if tok_src.endswith('.json'):
    from tokenizers import Tokenizer
    _t = Tokenizer.from_file(tok_src)
    enc = lambda ss: [len(e.ids) for e in _t.encode_batch(ss, add_special_tokens=False)]
else:
    from transformers import AutoTokenizer
    _t = AutoTokenizer.from_pretrained(tok_src)
    enc = lambda ss: [len(x) for x in _t(ss, add_special_tokens=False)['input_ids']]
GEN = dict(niah=128, vt=30, cwe=120, fwe=50, qa=32)
def gen_of(task):
    return GEN['niah'] if task.startswith('niah') else GEN[task.split('_')[0]]
def pct(xs, q):
    xs = sorted(xs); k = (len(xs)-1)*q; f = int(k); c = min(f+1, len(xs)-1)
    return xs[f] + (xs[c]-xs[f])*(k-f)
res = {}
for f in sorted(glob.glob(os.path.join(root, '*', '*', 'validation.jsonl'))):
    L = int(f.split(os.sep)[-3]); task = f.split(os.sep)[-2]
    rows = [json.loads(l) for l in open(f)]
    p = enc([r['input'] + r['answer_prefix'] for r in rows])
    ans = enc([' ' + ', '.join(r['outputs']) for r in rows])
    words = [len((r['input'] + r['answer_prefix']).split()) for r in rows]
    res.setdefault(str(L), {})[task] = dict(
        n=len(rows), max_new_tokens=gen_of(task),
        prompt_mean=round(statistics.mean(p)), prompt_min=min(p), prompt_p50=round(pct(p, .5)), prompt_max=max(p),
        fill_pct_of_L=round(100*statistics.mean(p)/L, 1), words_mean=round(statistics.mean(words)),
        gold_answer_tokens_mean=round(statistics.mean(ans), 1), gold_answer_tokens_max=max(ans))
json.dump(res, open(out, 'w'), indent=1)
for L in sorted(res, key=int):
    for t, s in res[L].items():
        print(L, f"{t:16s}", s['prompt_min'], s['prompt_p50'], s['prompt_max'], s['fill_pct_of_L'], s['words_mean'], s['max_new_tokens'], s['gold_answer_tokens_mean'], s['gold_answer_tokens_max'])
