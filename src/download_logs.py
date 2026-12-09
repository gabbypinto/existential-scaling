"""Download eval logs (<benchmark>/<model>/<prompt>/...) from the HF dataset repo; the mirror of upload_logs.py."""
import argparse
import os

from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="logs", help="local folder to download into")
    p.add_argument("--benchmarks", required=True, help="comma-separated")
    p.add_argument("--model", default="", help="model folder name, e.g. qwen3-8b-fp8 (default: all)")
    p.add_argument("--repo", default="MLAT/existential-scaling-logs")
    args = p.parse_args()

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    path = snapshot_download(
        repo_id=args.repo,
        repo_type="dataset",
        allow_patterns=[f"{b}/{args.model or '*'}/*" for b in benches],
        local_dir=args.root,
        token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None,
    )
    print(f"Downloaded {args.repo}: {','.join(benches)} -> {path}")


if __name__ == "__main__":
    main()
