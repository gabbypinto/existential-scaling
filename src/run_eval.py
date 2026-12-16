import argparse
import sys
from eval_base import SYSTEM_SET, load_config, load_prompt_set, prompt_sets, run_eval
from benchmarks import REGISTRY


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to model config YAML")
    parser.add_argument("--benchmark", required=True, help="Path to benchmark config YAML")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N problems (smoke test)")
    parser.add_argument("--prompt-set", default=SYSTEM_SET, choices=prompt_sets(), help="Prompt set: configs/prompts/<set>/*.txt (default: system)")
    parser.add_argument("--prompt-key", default="", help="Prompt in --prompt-set (file name without .txt)")
    parser.add_argument("--log-dir", default=None, help="Override the auto-computed log directory")
    parser.add_argument("--num-rounds", type=int, default=None, help="Rounds per problem for pass@k (overrides benchmark YAML)")
    args = parser.parse_args()

    model_cfg = load_config(args.model)
    bench_cfg = load_config(args.benchmark)

    cfg = {**model_cfg, **bench_cfg}

    if args.prompt_key:
        prompts = load_prompt_set(args.prompt_set)
        if args.prompt_key not in prompts:
            print(f"ERROR: prompt {args.prompt_key!r} not in prompt set {args.prompt_set!r} (it has: {', '.join(prompts)})")
            sys.exit(1)
        cfg["system_prompt"] = prompts[args.prompt_key]
        cfg["prompt_key"] = args.prompt_key

    if args.log_dir:
        cfg["log_dir"] = args.log_dir

    benchmark_name = cfg.get("benchmark")
    if not benchmark_name:
        print(f"ERROR: benchmark config must include a 'benchmark:' field.")
        print(f"Available: {list(REGISTRY.keys())}")
        sys.exit(1)

    if benchmark_name not in REGISTRY:
        print(f"ERROR: unknown benchmark '{benchmark_name}'")
        print(f"Available: {list(REGISTRY.keys())}")
        sys.exit(1)

    if args.limit is not None:
        cfg["limit"] = args.limit

    if args.num_rounds is not None:
        cfg["num_rounds"] = args.num_rounds

    benchmark = REGISTRY[benchmark_name]()
    run_eval(benchmark, cfg)


if __name__ == "__main__":
    main()
