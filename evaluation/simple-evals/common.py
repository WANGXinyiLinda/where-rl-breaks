import re
import os
from collections import defaultdict
from multiprocessing.pool import ThreadPool
from typing import Any

import io
import jinja2
import numpy as np
import requests
from tqdm import tqdm

from .types import EvalResult, Message, SamplerBase, SingleEvalResult

QUERY_TEMPLATE_MULTICHOICE = """
Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()

ANSWER_PATTERN_MULTICHOICE = r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?"
ANSWER_PATTERN = r"(?i)Answer\s*:\s*([^\n]+)"
ANSWER_PATTERN_BOXED = r"(?i)\\boxed\s*{([^\n]+)}"

MULTILINGUAL_ANSWER_PATTERN_TEMPLATE = (
    "(?i){}[ \t]*([A-D]|[أ-د]|[অ]|[ব]|[ড]|[ঢ]|[Ａ]|[Ｂ]|[Ｃ]|[Ｄ])"
)
# All the different ways "Answer" is written in different languages
MULTILINGUAL_ANSWER_REGEXES = [
    "Answer\s*:",
    "Answer\s*:​​​​​​",  # Korean invisible character
    "উত্তর\s*:",
    "उत्तर\s*:",
    "উত্তরঃ",
    "উত্তর\s*:",
    "Antwort\s*:",
    "답변\s*:",
    "정답\s*:",
    "답\s*:",
    "答案\s*：",
    "答案\s*:",
    "答\s*：",
    "答\s*:",
    "答复\s*：",
    "答曰\s*：",
    "الإجابة:",
    "الجواب:",
    "إجابة:",
    "الإجابة النهائية:",
    "الإجابة الصحيحة:",
    "الإجابة الصحيحة هي:",
    "الإجابة هي:",
    "الجواب النهائي:",
    "Respuesta\s*:",
    "Risposta\s*:",
    "答え\s*:",
    "答え\s*：",
    "回答\s*:",
    "回答\s*：",
    "解答\s*:",
    "Jawaban\s*:",
    "Réponse\s*:",
    "Resposta\s*:",
    "Jibu\s*:",
    "Idahun\s*:",
    "Ìdáhùn\s*:",
    "Idáhùn\s*:",
    "Àmọ̀nà\s*:",
    "Àdáhùn\s*:",
    "Ànúgọ\s*:",
    "Àṣàyàn\s*:",
]


EQUALITY_TEMPLATE = r"""
Look at the following two expressions (answers to a math problem) and judge whether they are equivalent. Only perform trivial simplifications

Examples:

    Expression 1: $2x+3$
    Expression 2: $3+2x$

Yes

    Expression 1: 3/2
    Expression 2: 1.5

Yes

    Expression 1: $x^2+2x+1$
    Expression 2: $y^2+2y+1$

No

    Expression 1: $x^2+2x+1$
    Expression 2: $(x+1)^2$

Yes

    Expression 1: 3245/5
    Expression 2: 649

No
(these are actually equal, don't mark them equivalent if you need to do nontrivial simplifications)

    Expression 1: 2/(-3)
    Expression 2: -2/3

Yes
(trivial simplifications are allowed)

    Expression 1: 72 degrees
    Expression 2: 72

Yes
(give benefit of the doubt to units)

    Expression 1: 64
    Expression 2: 64 square feet

Yes
(give benefit of the doubt to units)

---

YOUR TASK


Respond with only "Yes" or "No" (without quotes). Do not include a rationale.

    Expression 1: %(expression1)s
    Expression 2: %(expression2)s
""".strip()


HTML_JINJA = """
<h3>Prompt conversation</h3>
{% for message in prompt_messages %}
{{ message_to_html(message) | safe }}
{% endfor %}
<h3>Sampled message</h3>
{{ message_to_html(next_message) | safe }}
<h3>Results</h3>
<p>Correct Answer: {{ correct_answer }}</p>
<p>Extracted Answer: {{ extracted_answer }}</p>
<p>Score: {{ score }}</p>
"""


def format_multichoice_question(row):
    return QUERY_TEMPLATE_MULTICHOICE.format(**row)


class RuleEqualityChecker:
    """Rule-based answer equivalence: exact match after normalization, else math_verify
    (sympy) equivalence. Used for --checker local/rule. It replaces judging with the evaluated
    model itself, which is unusable: a base model answers "Yes" to almost every pair
    (2026-09-18, Qwen3-4B-Base graded extracted answer None == 260 as correct, 99% GSM8K)."""

    rule_based = True

    def __init__(self, timeout=5.0, max_len=300):
        import math_verify  # noqa: F401  (available in the `eval` conda env; fail early if missing)

        self.timeout, self.max_len = timeout, max_len

    @staticmethod
    def normalize(s):
        s = str(s).strip()
        s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s)
        s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
        s = re.sub(r"\\(left|right|!|,|;|:|quad|qquad)", "", s)
        s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
        s = s.replace("$", "").replace("\\%", "").replace("%", "").replace("^\\circ", "").replace("°", "")
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # thousands separators
        s = re.sub(r"\s+", "", s).rstrip(".")
        return s.lower()

    @staticmethod
    def _verify_worker(conn, gold, pred):
        # runs in a forked child: parse both sides and verify; the parent enforces the timeout
        try:
            from math_verify import parse, verify

            def parse_any(x):
                for cand in ("$" + x + "$", x):
                    try:
                        out = parse(cand, parsing_timeout=None)
                    except Exception:
                        out = None
                    if out:
                        return out
                return None

            G, P = parse_any(gold), parse_any(pred)
            conn.send(bool(G and P and verify(G, P, timeout_seconds=None)))
        except Exception:
            conn.send(False)
        finally:
            conn.close()

    def _verify_with_timeout(self, gold, pred):
        """math_verify equivalence in a forked child with a hard wall-clock limit. sympy can spin
        for hours on pathological answers (observed 2026-09-19), and signal-based timeouts do not
        work from worker threads, so a child process is the only safe option."""
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=self._verify_worker, args=(child, gold, pred), daemon=True)
        proc.start()
        child.close()
        result = False
        if parent.poll(self.timeout):
            try:
                result = bool(parent.recv())
            except EOFError:
                result = False
        proc.join(0.1)
        if proc.is_alive():
            proc.terminate()
            proc.join(1.0)
            if proc.is_alive():
                proc.kill()
        parent.close()
        return result

    @staticmethod
    def last_boxed(s):
        """Content of the last \\boxed{...} in s (brace-balanced), or s itself if there is none.
        Some saved MATH-500 runs store the full reference solution as the "correct answer"."""
        i = s.rfind("\\boxed{")
        if i < 0:
            return s
        j = i + len("\\boxed{"); depth = 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
        return s[i + len("\\boxed{"):j - 1] if depth == 0 else s

    def __call__(self, gold, pred):
        if gold is None or pred is None:
            return False
        gold, pred = self.last_boxed(str(gold).strip()).strip(), self.last_boxed(str(pred).strip()).strip()
        if pred == "" or pred.lower() == "none":
            return False
        g, p = self.normalize(gold), self.normalize(pred)
        if g == p:
            return True
        try:
            fg, fp = float(g), float(p)
            return abs(fg - fp) <= 1e-6 * max(1.0, abs(fg))
        except ValueError:
            pass
        if len(g) > self.max_len or len(p) > self.max_len:
            return False
        return self._verify_with_timeout(gold, pred)


def check_equality(sampler: SamplerBase, expr1: str, expr2: str):
    if getattr(sampler, "rule_based", False):
        return bool(sampler(expr1, expr2))
    prompt = EQUALITY_TEMPLATE % {"expression1": expr1, "expression2": expr2}
    response = sampler([dict(content=prompt, role="user")])
    return response.lower().strip() == "yes"


def _compute_stat(values: list, stat: str):
    if stat == "mean":
        return np.mean(values)
    elif stat == "std":
        return np.std(values)
    elif stat == "min":
        return np.min(values)
    elif stat == "max":
        return np.max(values)
    else:
        raise ValueError(f"Unknown {stat =}")


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def compute_pass_at_k_metrics(
    scores: list[float],
    n_repeats: int,
    pass_ks: tuple[int, ...],
) -> dict[str, float]:
    if len(scores) % n_repeats != 0:
        raise ValueError(
            f"Expected {len(scores)} scores to be divisible by n_repeats={n_repeats}"
        )
    metrics = {}
    for k in pass_ks:
        if k > n_repeats:
            continue
        per_problem = []
        for i in range(0, len(scores), n_repeats):
            group = scores[i : i + n_repeats]
            num_correct = sum(score >= 0.5 for score in group)
            per_problem.append(estimate_pass_at_k(n_repeats, num_correct, k))
        metrics[f"pass@{k}"] = float(np.mean(per_problem))
    return metrics


def aggregate_results(
    single_eval_results: list[SingleEvalResult],
    default_stats: tuple[str] = ("mean", "std"),
    name2stats: dict[str, tuple[str]] | None = None,
    n_repeats: int = 1,
    pass_ks: tuple[int, ...] | None = None,
) -> EvalResult:
    """
    Aggregate results from multiple evaluations into a single EvalResult.
    """
    name2stats = name2stats or {}
    name2values = defaultdict(list)
    htmls = []
    convos = []
    for single_eval_result in single_eval_results:
        for name, value in single_eval_result.metrics.items():
            name2values[name].append(value)
        if single_eval_result.score is not None:
            name2values["score"].append(single_eval_result.score)
        htmls.append(single_eval_result.html)
        convos.append(single_eval_result.convo)
    final_metrics = {}
    for name, values in name2values.items():
        stats = name2stats.get(name, default_stats)
        for stat in stats:
            key = name if stat == "mean" else f"{name}:{stat}"
            final_metrics[key] = _compute_stat(values, stat)

    pass_ks = pass_ks or (1,)
    if n_repeats > 1:
        scores = name2values.get("score", [])
        pass_metrics = compute_pass_at_k_metrics(scores, n_repeats, pass_ks)
        final_metrics.update(pass_metrics)
        primary_k = max(k for k in pass_ks if k <= n_repeats)
        final_metrics["score"] = pass_metrics[f"pass@{primary_k}"]
    elif pass_ks != (1,):
        scores = name2values.get("score", [])
        pass_metrics = compute_pass_at_k_metrics(scores, 1, pass_ks)
        final_metrics.update(pass_metrics)

    score = final_metrics.pop("score", None)
    return EvalResult(score=score, metrics=final_metrics, htmls=htmls, convos=convos)


def map_with_progress(f: callable, xs: list[Any], num_threads: int = 50):
    """
    Apply f to each element of xs, using a ThreadPool, and show progress.
    Set env SIMPLE_EVAL_NUM_THREADS to limit concurrency (e.g. 8) if the job is OOM-killed.
    """
    if os.getenv("SIMPLE_EVAL_NUM_THREADS"):
        num_threads = int(os.getenv("SIMPLE_EVAL_NUM_THREADS"))
    if os.getenv("debug"):
        return list(map(f, tqdm(xs, total=len(xs))))
    else:
        with ThreadPool(min(num_threads, len(xs))) as pool:
            return list(tqdm(pool.imap(f, xs), total=len(xs)))


jinja_env = jinja2.Environment(
    loader=jinja2.BaseLoader(),
    undefined=jinja2.StrictUndefined,
    autoescape=jinja2.select_autoescape(["html", "xml"]),
)
_message_template = """
<div class="message {{ role }}">
    <div class="role">
    {{ role }}
    {% if variant %}<span class="variant">({{ variant }})</span>{% endif %}
    </div>
    <div class="content">
    <pre>{{ content }}</pre>
    </div>
</div>
"""


def message_to_html(message: Message) -> str:
    """
    Generate HTML snippet (inside a <div>) for a message.
    """
    return jinja_env.from_string(_message_template).render(
        role=message["role"], content=message["content"], variant=message.get("variant", None)
    )


jinja_env.globals["message_to_html"] = message_to_html


_report_template = """<!DOCTYPE html>
<html>
    <head>
        <style>
            .message {
                padding: 8px 16px;
                margin-bottom: 8px;
                border-radius: 4px;
            }
            .message.user {
                background-color: #B2DFDB;
                color: #00695C;
            }
            .message.assistant {
                background-color: #B39DDB;
                color: #4527A0;
            }
            .message.system {
                background-color: #EEEEEE;
                color: #212121;
            }
            .role {
                font-weight: bold;
                margin-bottom: 4px;
            }
            .variant {
                color: #795548;
            }
            table, th, td {
                border: 1px solid black;
            }
            pre {
                white-space: pre-wrap;
            }
        </style>
    </head>
    <body>
    {% if metrics %}
    <h1>Metrics</h1>
    <table>
    <tr>
        <th>Metric</th>
        <th>Value</th>
    </tr>
    <tr>
        <td><b>Score</b></td>
        <td>{{ score | float | round(3) }}</td>
    </tr>
    {% for name, value in metrics.items() %}
    <tr>
        <td>{{ name }}</td>
        <td>{{ value }}</td>
    </tr>
    {% endfor %}
    </table>
    {% endif %}
    <h1>Examples</h1>
    {% for html in htmls %}
    {{ html | safe }}
    <hr>
    {% endfor %}
    </body>
</html>
"""


def make_report(eval_result: EvalResult) -> str:
    """
    Create a standalone HTML report from an EvalResult.
    """
    return jinja_env.from_string(_report_template).render(
        score=eval_result.score,
        metrics=eval_result.metrics,
        htmls=eval_result.htmls,
    )


def make_report_from_example_htmls(htmls: list[str]):
    """
    Create a standalone HTML report from a list of example htmls
    """
    return jinja_env.from_string(_report_template).render(score=None, metrics={}, htmls=htmls)

def normalize_response(response: str) -> str:
    """
    Normalize the response by removing markdown and LaTeX formatting that may prevent a match.
    """

    return (
        response.replace("**", "")
        .replace("$\\boxed{", "")
        .replace("}$", "")
        .replace("\\$", "")
        .replace("$\\text{", "")
        .replace("$", "")
        .replace("\\mathrm{", "")
        .replace("\\{", "")
        .replace("\\text", "")
        .replace("\\(", "")
        .replace("\\mathbf{", "")
        .replace("{", "")
        .replace("\\boxed", "")
    )

def normalize_extracted_answer(extracted_answer: str) -> str:
    return (
        # In arabic these are the letters used for A-D in multiple choice questions
        extracted_answer.replace("أ", " A")
        .replace("ب", " B")
        .replace("ج", " C")
        .replace("د", " D")
        # In Bengali these are the letters used for A-D in multiple choice questions
        .replace("অ", " A")
        .replace("ব", " B")
        .replace("ড", " C")
        .replace("ঢ", " D")
        # In Japanese these are the letters sometimes used for A-D in multiple choice questions
        .replace("Ａ", " A")
        .replace("Ｂ", " B")
        .replace("Ｃ", " C")
        .replace("Ｄ", " D")
        .strip()
    )


def url_to_fileobj(url: str, binary=False) -> Any:
    response = requests.get(url)
    response.raise_for_status()
    return io.BytesIO(response.content) if binary else io.StringIO(response.text)