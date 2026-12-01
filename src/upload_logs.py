"""Upload eval logs (<root>/<benchmark>/<model>/<prompt>/...) to the HF dataset repo in one commit."""
import argparse
import os
import socket

from huggingface_hub import HfApi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="logs", help="local logs folder")
    p.add_argument("--benchmarks", default="", help="comma-separated (default: all)")
    p.add_argument("--model", default="", help="model folder name, e.g. qwen3-8b (default: all)")
    p.add_argument("--repo", default="MLAT/existential-scaling-logs")
    p.add_argument("--path-in-repo", default="")
    p.add_argument("-m", "--message", default="")
    args = p.parse_args()

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    allow = None
    if benches or args.model:
        allow = [f"{b}/{args.model or '*'}/*" for b in benches or ["*"]]
    message = args.message or f"{args.model or 'all models'}: {','.join(benches) or 'all benchmarks'} from {socket.gethostname()}"

    api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None)
    commit = api.upload_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=args.root,
        path_in_repo=args.path_in_repo,
        allow_patterns=allow,
        ignore_patterns=["*.bak", "*.DS_Store", "vllm_sweep/*"],
        commit_message=message,
    )
    print(f"Uploaded {args.root} -> {args.repo}/{args.path_in_repo}: {commit}")


if __name__ == "__main__":
    main()
