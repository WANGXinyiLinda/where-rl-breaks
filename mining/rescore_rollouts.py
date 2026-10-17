#!/usr/bin/env python3
"""Re-score pass@k rollout files (mining/generate_rollouts.py output) with the rule-based grader of
evaluation/simple-evals (normalized match + math_verify). The generator's fuzzy matcher undercounts boxed answers that
carry units or text (Qwen3-4B at RL step 155: 78 -> 91 pass@1 on GSM8K). Adds 'correct_rule' to every rollout and writes
<file>.rescored.jsonl next to the original. GSM8K-style '#### N' answers are accepted as well.
Usage: python mining/rescore_rollouts.py FILE [FILE ...]   (8 worker processes)"""
import json, re, sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for evaluation.simple-evals
from multiprocessing import Pool
sys.argv_backup = sys.argv[:]; sys.argv = ['x']
common = importlib.import_module('evaluation.simple-evals.common'); sys.argv = sys.argv_backup
CHK = None
class InlineChecker(common.RuleEqualityChecker):
    """Same rules, but math_verify runs inline with its own signal-based timeouts (pool workers run in their
    main thread and, being daemonic, may not fork the child process the base class uses)."""
    def _verify_with_timeout(self, gold, pred):
        from math_verify import parse, verify
        def parse_any(x):
            for cand in ('$' + x + '$', x):
                try:
                    out = parse(cand, parsing_timeout=3)
                except Exception:
                    out = None
                if out: return out
            return None
        try:
            G, P = parse_any(gold), parse_any(pred)
            return bool(G and P and verify(G, P, timeout_seconds=3))
        except Exception:
            return False
def init():
    global CHK; CHK = InlineChecker(timeout=3.0)
def answer_of(text):
    m = re.findall(r"#### (\-?[0-9\.\,]+)", text)
    if m: return m[-1].strip().rstrip('.')
    b = CHK.last_boxed(text)
    return None if b == text else b
def score_line(line):
    r = json.loads(line); gt = r['input'].get('ground_truth') or r['input'].get('answer')
    for x in r.get('rollouts') or []:
        a = answer_of(x.get('text', '')); x['correct_rule'] = bool(a is not None and CHK(gt, a))
    return json.dumps(r)
if __name__ == '__main__':
    for f in sys.argv[1:]:
        out = f[:-6] + '.rescored.jsonl'
        if os.path.exists(out): print('exists', out); continue
        with Pool(8, initializer=init) as pool, open(f) as fh, open(out + '.tmp', 'w') as fo:
            n = c = cr = 0
            for s in pool.imap(score_line, fh, chunksize=16):
                r = json.loads(s); fo.write(s + '\n')
                for x in r.get('rollouts') or []: n += 1; c += bool(x.get('correct')); cr += x['correct_rule']
        os.replace(out + '.tmp', out)
        print(f'{f}: {n} rollouts  file-scorer {100*c/max(1,n):.1f}%  rule {100*cr/max(1,n):.1f}%', flush=True)
