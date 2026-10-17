"""Re-grade saved simple-evals outputs from their HTML reports with the rule-based checker.

Every simple-evals run writes <task>_<name>.html with "Correct Answer / Extracted Answer / Score"
per problem, so runs graded by an LLM judge (OpenAI, or the broken "local" self-judge) can be
re-scored without regenerating. Writes <task>_<name>_rule.json next to each html and prints one
row per directory. GPQA (letter match, never LLM-judged) keeps its original score.

Usage: python -m evaluation.simple-evals.regrade_html DIR [DIR ...]
"""
import glob, html, json, os, re, sys
from .common import RuleEqualityChecker

FORCE = os.environ.get("REGRADE_FORCE") == "1"
ONLY = [t for t in os.environ.get("REGRADE_TASKS", "").split(",") if t]  # restrict to these tasks
TASKS = ["gsm8k", "math", "minerva", "olympiad", "amc", "aime24", "aime25", "gpqa"]
PAT = re.compile(r"<p>Correct Answer:\s*(.*?)</p>\s*<p>Extracted Answer:\s*(.*?)</p>\s*<p>Score:\s*([0-9.]+)</p>", re.S)

def regrade_dir(d, checker):
    row = {}
    for task in TASKS:
        if ONLY and task not in ONLY:
            row[task] = None
            continue
        files = [f for f in glob.glob(os.path.join(d, f"{task}_*.html"))]
        if not files:
            row[task] = None
            continue
        f = sorted(files)[0]
        if os.path.exists(f[:-5] + "_rule.json") and not FORCE:  # already re-graded
            row[task] = json.load(open(f[:-5] + "_rule.json"))
            continue
        trip = PAT.findall(open(f).read())
        if not trip:
            row[task] = None
            continue
        old = [float(t[2]) for t in trip]
        if task == "gpqa":
            new = old
        else:
            new = [float(checker(html.unescape(t[0]).strip(), html.unescape(t[1]).strip())) for t in trip]
        out = {"score": sum(new) / len(new), "n": len(new), "judge_score": sum(old) / len(old),
               "n_changed": sum(a != b for a, b in zip(old, new)), "source_html": os.path.basename(f)}
        json.dump(out, open(f[:-5] + "_rule.json", "w"), indent=1)
        row[task] = out
    return row

if __name__ == "__main__":
    checker = RuleEqualityChecker()
    print("%-70s" % "dir" + "".join("%9s" % t for t in TASKS) + "%9s %9s" % ("mean", "judge"))
    for d in sys.argv[1:]:
        row = regrade_dir(d, checker)
        vals = [row[t]["score"] * 100 if row[t] else float("nan") for t in TASKS]
        jud = [row[t]["judge_score"] * 100 if row[t] else float("nan") for t in TASKS]
        ok = [v for v in vals if v == v]; okj = [v for v in jud if v == v]
        print("%-70s" % d[-70:] + "".join("%9.1f" % v for v in vals) + "%9.1f %9.1f" % (sum(ok) / max(len(ok), 1), sum(okj) / max(len(okj), 1)))
