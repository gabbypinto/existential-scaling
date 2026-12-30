"""Upload eval logs (<root>/<benchmark>/<model>/<prompt>/...) to the HF dataset repo in one commit.

--files-from uploads exactly the paths listed in a file (relative to --root, one per line), in
commits of at most ~150 MB, e.g. the files scripts/regrade_logs.py rewrote: other files on HF are
left as they are, even if they changed there since the local copy was made."""
import argparse
import os
import socket

from huggingface_hub import HfApi

MAX_COMMIT_BYTES = 150 * 1024 * 1024   # larger commits of many small files time out on HF


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="logs", help="local logs folder")
    p.add_argument("--benchmarks", default="", help="comma-separated (default: all)")
    p.add_argument("--model", default="", help="model folder name, e.g. qwen3-8b (default: all)")
    p.add_argument("--repo", default="MLAT/existential-scaling-logs")
    p.add_argument("--path-in-repo", default="")
    p.add_argument("-m", "--message", default="")
    p.add_argument("--files-from", help="upload only the paths listed in this file (relative to --root)")
    args = p.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None)

    if args.files_from:
        paths = [l.strip() for l in open(args.files_from) if l.strip()]
        if not paths:
            print(f"Nothing to upload: {args.files_from} is empty")
            return
        batches, size = [[]], 0
        for path in paths:
            n = os.path.getsize(os.path.join(args.root, path))
            if batches[-1] and size + n > MAX_COMMIT_BYTES:
                batches.append([])
                size = 0
            batches[-1].append(path)
            size += n
        message = args.message or f"{len(paths)} files from {socket.gethostname()}"
        for i, batch in enumerate(b for b in batches if b):
            part = f" (part {i + 1}/{len(batches)})" if len(batches) > 1 else ""
            commit = api.upload_folder(repo_id=args.repo, repo_type="dataset", folder_path=args.root,
                                       path_in_repo=args.path_in_repo, allow_patterns=batch,
                                       commit_message=message + part)
            print(f"Uploaded {len(batch)} files -> {args.repo}/{args.path_in_repo}: {commit}")
        return

    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    allow = None
    if benches or args.model:
        allow = [f"{b}/{args.model or '*'}/*" for b in benches or ["*"]]
    message = args.message or f"{args.model or 'all models'}: {','.join(benches) or 'all benchmarks'} from {socket.gethostname()}"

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
