import json
import argparse
import pandas as pd
from . import common
from .gpqa_eval_qwen import GPQAEvalQwen
from .aime24_eval_qwen import AIME24EvalQwen
from .aime25_eval_qwen import AIME25EvalQwen
from .gsm8k_eval_qwen import Gsm8kEvalQwen
from .minerva_eval_qwen import MinervaEvalQwen
from .amc_eval_qwen import AmcEvalQwen
from .math_eval_qwen import MathEvalQwen
from .olympiad_eval_qwen import OlympiadEvalQwen
from .sampler.chat_completion_sampler import (
    OPENAI_SYSTEM_MESSAGE_API,
    OPENAI_SYSTEM_MESSAGE_CHATGPT,
    ChatCompletionSampler,
)
from .sampler.qwen_chat_completion_sampler import QwenChatCompletionSampler


def _model_name_to_file_stem(model_name: str) -> str:
    """Convert model name (possibly a path) to a safe filename stem (no dirs)."""
    if "/" in model_name or "\\" in model_name:
        return model_name.split("/")[-1].replace("\\", "_")
    return model_name


def main():
    parser = argparse.ArgumentParser(
        description="Run sampling and evaluations using different samplers and evaluations."
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List available models"
    )
    parser.add_argument("--model", type=str, help="Select a model by name")
    parser.add_argument("--checker", type=str, default="gpt-5.4-mini", help="Select a checker by name; local/rule = rule-based (math_verify), else an OpenAI model")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode")
    parser.add_argument(
        "--examples", type=int, help="Number of examples to use (overrides default)"
    )
    parser.add_argument("--max_tokens", type=int, default=8192, help="Max tokens to use for the model")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy, use for eval)")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    parser.add_argument("--port", type=int, default=8000, help="Port for local vLLM OpenAI-compatible server")
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=1,
        help="Number of samples per problem for pass@k (requires temperature > 0 when > 1)",
    )
    parser.add_argument(
        "--pass-k",
        type=str,
        default="1",
        help="Comma-separated k values for pass@k metrics (e.g. '1,8,16')",
    )

    args = parser.parse_args()
    pass_ks = tuple(int(k.strip()) for k in args.pass_k.split(",") if k.strip())
    if not pass_ks:
        raise ValueError("--pass-k must contain at least one integer")
    if args.n_repeats < 1:
        raise ValueError("--n-repeats must be >= 1")
    if max(pass_ks) > args.n_repeats:
        raise ValueError(
            f"pass@k requires k <= n_repeats, got pass_k={pass_ks} and n_repeats={args.n_repeats}"
        )
    if args.n_repeats > 1 and args.temperature == 0.0:
        print(
            "Warning: n_repeats > 1 with temperature=0 yields identical samples; "
            "pass@k will match pass@1. Use temperature > 0 for stochastic pass@k."
        )

    def _qwen_sampler(**kwargs):
        return QwenChatCompletionSampler(port=args.port, **kwargs)

    models = {
        "Qwen2.5-7B": _qwen_sampler(
            model="Qwen/Qwen2.5-7B",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "Qwen2.5-14B": _qwen_sampler(
            model="Qwen/Qwen2.5-14B",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "Qwen2.5-7B-Instruct": _qwen_sampler(
            model="Qwen/Qwen2.5-7B-Instruct",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "Qwen2.5-14B-Instruct": _qwen_sampler(
            model="Qwen/Qwen2.5-14B-Instruct",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "Qwen-2.5-7B-SimpleRL-Zoo": _qwen_sampler(
            model="hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "Qwen-2.5-14B-SimpleRL-Zoo": _qwen_sampler(
            model="hkust-nlp/Qwen-2.5-14B-SimpleRL-Zoo",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "General-Reasoner-7B-preview": _qwen_sampler(
            model="TIGER-Lab/General-Reasoner-7B-preview",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "General-Reasoner-7B-preview-step560": _qwen_sampler(
            model="MrLight/scale-reasoning-data-v2-nos-fixmc-fil0-fil8-Qwen2.5-7B",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
        "General-Reasoner-14B-preview": _qwen_sampler(
            model="TIGER-Lab/General-Reasoner-14B-preview",
            system_message=OPENAI_SYSTEM_MESSAGE_API,
            temperature=1,
            max_tokens=8192,
        ),
    }

    if args.list_models:
        print("Available models:")
        for model_name in models.keys():
            print(f" - {model_name}")
        return

    if args.model:
        if args.model in models:
            models = {args.model: models[args.model]}
        else:
            # Treat as local path or served model name (e.g. vLLM serve uses path as model name)
            models = {
                args.model: _qwen_sampler(
                    model=args.model,
                    system_message=OPENAI_SYSTEM_MESSAGE_API,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
            }

    if args.checker in ("local", "rule"):
        # "local" used to mean "the evaluated model judges equality"; a base model says Yes to
        # almost everything (2026-09-18), so both names now select the rule-based checker.
        equality_checker = common.RuleEqualityChecker()
        print("Using rule-based equality checker (normalized match + math_verify)")
    else:
        import os

        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY is unset. sbatch jobs do not inherit login-shell env; "
                "export it in your script or use --checker local."
            )
        equality_checker = ChatCompletionSampler(model=args.checker)
        print(f"Using OpenAI equality checker: {args.checker}")

    def get_evals(eval_name, debug_mode):
        num_examples = (
            args.examples if args.examples is not None else (5 if debug_mode else None)
        )
        # Set num_examples = None to reproduce full evals
        match eval_name:
            case "math":
                return MathEvalQwen(
                    equality_checker=equality_checker,
                    num_examples=num_examples,
                    n_repeats=1 if debug_mode else 1,
                )
            case "aime24":
                return AIME24EvalQwen(
                    equality_checker=equality_checker,
                    n_repeats=1 if debug_mode else 1, num_examples=num_examples
                )
            case "aime25":
                return AIME25EvalQwen(
                    equality_checker=equality_checker,
                    n_repeats=1 if debug_mode else 1, num_examples=num_examples
                )
            case 'olympiad':
                return OlympiadEvalQwen(
                    equality_checker=equality_checker,
                    n_repeats=1 if debug_mode else 1, num_examples=num_examples
                )
            case 'gsm8k':
                return Gsm8kEvalQwen(
                    equality_checker=equality_checker,
                    n_repeats=1 if debug_mode else 1, num_examples=num_examples
                )
            case "minerva":
                return MinervaEvalQwen(
                    equality_checker=equality_checker,
                    n_repeats=1 if debug_mode else 1, num_examples=num_examples
                )
            case "amc":
                return AmcEvalQwen(
                    equality_checker=equality_checker,
                    n_repeats=1 if debug_mode else 1, num_examples=num_examples
                )
            case "gpqa":
                return GPQAEvalQwen(
                    n_repeats=1 if debug_mode else 1, num_examples=num_examples
                )
            case _:
                raise Exception(f"Unrecognized eval type: {eval_name}")

    evals = {
        eval_name: get_evals(eval_name, args.debug)
        for eval_name in ["gsm8k", "math", "aime24", "aime25", 'amc', "minerva", "olympiad", "gpqa"]
    }
    print(evals)
    debug_suffix = "_DEBUG" if args.debug else ""
    print(debug_suffix)
    mergekey2resultpath = {}
    for model_name, sampler in models.items():
        stem = _model_name_to_file_stem(model_name)
        for eval_name, eval_obj in evals.items():
            result = eval_obj(sampler)
            # ^^^ how to use a sampler
            file_stem = f"{eval_name}_{stem}"
            report_filename = f"{args.output_dir}/{file_stem}{debug_suffix}.html"
            print(f"Writing report to {report_filename}")
            with open(report_filename, "w") as fh:
                fh.write(common.make_report(result))
            metrics = result.metrics | {"score": result.score}
            print(metrics)
            result_filename = f"{args.output_dir}/{file_stem}{debug_suffix}.json"
            with open(result_filename, "w") as f:
                f.write(json.dumps(metrics, indent=2))
            print(f"Writing results to {result_filename}")
            mergekey2resultpath[f"{file_stem}"] = result_filename
    merge_metrics = []
    for eval_model_name, result_filename in mergekey2resultpath.items():
        try:
            result = json.load(open(result_filename, "r+"))
        except Exception as e:
            print(e, result_filename)
            continue
        result = result.get("f1_score", result.get("score", None))
        eval_name = eval_model_name[: eval_model_name.find("_")]
        model_name = eval_model_name[eval_model_name.find("_") + 1 :]
        merge_metrics.append(
            {"eval_name": eval_name, "model_name": model_name, "metric": result}
        )
    merge_metrics_df = pd.DataFrame(merge_metrics).pivot(
        index=["model_name"], columns="eval_name"
    )
    print("\nAll results: ")
    print(merge_metrics_df.to_markdown())
    return merge_metrics


if __name__ == "__main__":
    main()
