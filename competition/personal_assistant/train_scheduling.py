import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

EVIDENCE = Path(__file__).resolve().parents[1] / "tracks/ft-hf/artifacts/selected-qwen.json"
DATA = Path("/tmp/pa-supervised-replay")
MERGED = Path("/tmp/replay-merged")


def training_files(spec):
    repo, revision = spec["dataset"].split("@")
    paths = {}
    for split in ("train", "validation"):
        path = Path(hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision, filename=f"{split}.jsonl"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec[f"{split}_sha256"]:
            raise ValueError(f"Unexpected {split} file")
        paths[split] = str(path)
    return paths


def prepare(spec, output):
    from datasets import load_dataset

    if output.exists():
        raise FileExistsError(output)
    dataset = load_dataset("json", data_files=training_files(spec))
    if {k: len(v) for k, v in dataset.items()} != spec["split_sizes"]:
        raise ValueError("Training split size changed")
    dataset.save_to_disk(str(output))


def commands(spec):
    parents = spec["adapters"][:-1]
    if len(parents) + 1 != spec["stage"] or len(set(spec["adapters"])) != spec["stage"]:
        raise ValueError("Unexpected adapter chain")
    merge = [
        sys.executable, "-m", "competition.personal_assistant.lora_merge", "--base-id", spec["model"],
        "--lora-id", ",".join(parents), "--out-dir", str(MERGED), "--device", "cuda",
    ]
    train = [
        "halo", "launch", "sft", spec["recipe"], "--nproc", "4", "--gradient_accumulation_steps=2",
        "--push_to_hub=false", "--report_to=none", f"--seed={spec['seed']}",
    ]
    return merge, train


def main():
    spec = json.loads(EVIDENCE.read_text())
    if MERGED.exists():
        raise FileExistsError(MERGED)
    merge, train = commands(spec)
    prepare(spec, DATA)
    env = dict(os.environ, HALO_PA_BASE_REVISION=spec["base_revision"])
    subprocess.run(merge, env=env, check=True)
    subprocess.run(train, env=env, check=True)


if __name__ == "__main__":
    main()
