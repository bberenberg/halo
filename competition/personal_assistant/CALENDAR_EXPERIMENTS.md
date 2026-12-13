# Reproducing the calendar experiments

These are supplemental measurements. The manifests identify the scored checkpoints. The work uses synthetic data, and some generators and request patterns recur across splits. The paired tests measure responses to controlled changes in tool observations. They cannot establish performance on personal mail.

## Rebuild the data

Run from the Halo root in a Bash shell with the data dependencies and read access to the pinned repositories. Keep the resulting files private. Each destination must be new.

The default split checks every user turn. The first training jobs screened only the opening request for validation eligibility. To reproduce those input files, pass `--historical-first-request` to `clean_sft` below. The full-turn screen removed 11 of the 178 validation records in the screened source. Eight belonged to the 144 verified examples. Across all training arms, seven had an exact normalized follow-up match and one was near. No entire conversation matched. With the 64 new paired validation examples, the current split has 200 records. All training files and all evaluation cases reproduced byte for byte. Use task scores to compare models. The original training logs retain the losses on the earlier validation set.

```bash
set -euo pipefail
export PYTHONPATH=.
export RUN=$(mktemp -d)
python3 -m competition.personal_assistant.clean_grpo --output "$RUN/grpo"
python3 -m competition.personal_assistant.clean_sft --grpo "$RUN/grpo" --output "$RUN/sft"
python3 -m competition.personal_assistant.supervised_replay --sft "$RUN/sft" --output "$RUN/verified" --verified-assistant-only
python3 -m competition.personal_assistant.supervised_replay --sft "$RUN/sft" --output "$RUN/replay"
python3 -m competition.personal_assistant.audit_holdout --output "$RUN/holdout"
for arm in paired mix labels clean
do
  options=()
  case "$arm" in
    mix) options=(--more-chat) ;;
    labels) options=(--labels-only) ;;
    clean) options=(--clean-start) ;;
  esac
  python3 -m competition.personal_assistant.calendar_replay --replay "$RUN/replay" --verified "$RUN/verified" --holdout "$RUN/holdout" --output "$RUN/$arm" "${options[@]}"
done
python3 -m competition.personal_assistant.chat_breadth --calendar "$RUN/paired" --holdout "$RUN/holdout" --output "$RUN/breadth"
python3 -m competition.personal_assistant.alternative_transfer --calendar "$RUN/paired" --holdout "$RUN/holdout" --breadth "$RUN/breadth" --output "$RUN/transfer"
python3 -m competition.personal_assistant.chat_intent --calendar "$RUN/paired" --holdout "$RUN/holdout" --breadth "$RUN/breadth" --transfer "$RUN/transfer" --output "$RUN/intent"
python3 -m competition.personal_assistant.calendar_facts --source "$RUN/intent" --verified "$RUN/verified" --output "$RUN/facts"
python3 -m competition.personal_assistant.weekday_holdout --protect "$RUN"/sft/{train,validation}.jsonl "$RUN"/{verified,paired,breadth,transfer,intent,facts}/*.jsonl --output "$RUN/weekday"
```

| Arm | Training rows | Intervention |
|---|---:|---|
| Original | — | Pinned SFT and offline GRPO stack |
| Mail | 1,140 | Earlier supervised continuation on the replay subset |
| Labels | 1,140 | Rebuild 378 scheduling demonstrations from simulator observations |
| Paired | 1,396 | Add 128 matched free and busy requests to Labels |
| Gentle | 1,396 | Use the Paired weights with final adapter alpha 24 instead of 32 |
| Mix | 2,478 | Add 1,082 verified chat examples to Paired across task families |
| Intent | 1,524 | Add 64 acknowledgment and request pairs to Paired |
| Facts | 1,996 | Rephrase 51 verified answers from Intent, add 472 more examples from the verified training pool and shuffle |
| Clean | 5,543 | Start at the base model with the verified assistant set, repaired labels and paired examples |

Each continuation starts with the first two adapters. Exclude the final scheduling adapter when reconstructing its training inputs. The experiments are separate branches. Both versions of validation include 32 calendar pairs. Absolute losses across recipes have different interpretations. Clean also changes the prior stages, row counts, rank, learning rate and training time. Differences cannot be attributed to cleaning alone.

## Train one arm

Use a fresh isolated Halo training environment per run. Mount RUN from the preceding step. The configs use fixed temporary paths. Choose TRACK as ft-hf or ft-mistral. The Ministral study used Paired. For Qwen choose paired, labels, mix, clean, intent or facts. To repeat Paired with the stricter validation split and seed 43, also set REPEAT=1. Set ARM and TRACK in the shell. Use the following command in the evaluation environment as well to recover the model and pins.

```bash
set -euo pipefail
export PYTHONPATH=.
export TRACK=${TRACK:-ft-hf}
export ARM=${ARM:-paired}
read -r MODEL HALO_PA_BASE_REVISION STACK PROFILE < <(python3 - <<'PY'
import os, shlex, yaml
from pathlib import Path
from competition.personal_assistant.eval_standalone import parse_args
track = os.environ["TRACK"]
assert track in ("ft-hf", "ft-mistral")
doc = yaml.safe_load((Path("competition/tracks") / track / "submission.yaml").read_text())
args = parse_args(shlex.split(doc["finetune"]["eval_command"])[3:])
parents = args.lora_id.split(",")[:2]
assert len(parents) == 2
print(args.model_id, args.base_revision, ",".join(parents), args.profile)
PY
)
export MODEL HALO_PA_BASE_REVISION STACK PROFILE
```

Use the training image with the required number of visible GPUs. Set the effective batch to eight. Only the supervised train and validation splits go to the trainer.

```bash
test ! -e /tmp/pa-supervised-replay
case "$TRACK/$ARM" in
  ft-hf/paired) cfg=qwen3.5-4b-clean-replay-01; n=2 ;;
  ft-hf/facts) cfg=qwen3.5-4b-clean-replay-01; n=4 ;;
  ft-hf/intent) cfg=qwen3.5-4b-clean-replay-01; n=1 ;;
  ft-hf/mix|ft-hf/labels) cfg=qwen3.5-4b-clean-replay-01; n=1 ;;
  ft-hf/clean) cfg=qwen3.5-4b-verified; n=4 ;;
  ft-mistral/paired) cfg=ministral3-14b-calendar-replay; n=2 ;;
  *) exit 1 ;;
esac
python3 - <<'PY'
import hashlib, json, os
from pathlib import Path
from datasets import load_dataset
folder = Path(os.environ["RUN"]) / os.environ["ARM"]
meta = json.loads((folder / "manifest.json").read_text())
paths = {k: str(folder / (k + ".jsonl")) for k in ("train", "validation")}
for name, file in paths.items():
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == meta["splits"][name]["sft_sha256"]
dataset = load_dataset("json", data_files=paths)
dataset.save_to_disk("/tmp/pa-supervised-replay")
PY
if [[ "$ARM" == clean ]]
then
  test ! -e /tmp/pa-stock
  python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["MODEL"], revision=os.environ["HALO_PA_BASE_REVISION"], local_dir="/tmp/pa-stock", ignore_patterns=["consolidated*.safetensors"])
PY
else
  test ! -e /tmp/replay-merged
  python3 -m competition.personal_assistant.lora_merge --base-id "$MODEL" --lora-id "$STACK" --out-dir /tmp/replay-merged --device cuda
fi
extra=()
if [[ "$ARM" == intent || ( "$TRACK/$ARM" == ft-hf/paired && "${REPEAT:-0}" == 1 ) ]]
then
  n=1
  extra=(--seed=43)
elif [[ "$ARM" == facts ]]
then
  extra=(--seed=43)
fi
halo launch sft "competition/configs/$cfg.yaml" --nproc "$n" --gradient_accumulation_steps="$((8/n))" --push_to_hub=false --report_to=none "${extra[@]}"
```

Retain the complete adapter folder at the last step including tokenizer files and chat template. To reproduce Gentle, copy Paired to a separate directory and change only `lora_alpha` in its adapter_config.json to 24.

## Evaluate and replay

Use the vLLM image. Mount RUN and the adapter, repeat the model and pin setup, and set ADAPTER to the absolute directory containing adapter_model.safetensors. For the original checkpoint use the unmodified STACK. For stock omit both the LoRA flag and value. Run each arm in a new working directory. The stock and Clean runs do not depend on the original adapters.

```bash
export BENCH=$(mktemp -d)
python3 - <<'PY'
import json, os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
from competition.personal_assistant.replay_audit import HELD_OUT_FILES, OOD_FILES, OOD_REPO, OOD_REVISION, PA_REVISION, RL_DATASET_REPO, digest
dest = Path(os.environ["BENCH"])
root = Path(os.environ["RUN"])
for repo, rev, files in [(RL_DATASET_REPO, PA_REVISION, HELD_OUT_FILES), (OOD_REPO, OOD_REVISION, OOD_FILES)]:
    for _, name in files:
        src = hf_hub_download(repo, name, repo_type="dataset", revision=rev)
        shutil.copy(src, dest / name)
for folder, name in [("paired", "confirmation-pairs"), ("transfer", "transfer"), ("breadth", "breadth"), ("intent", "intent"), ("weekday", "weekday")]:
    src = root / folder / (name + ".jsonl")
    spec = json.loads((src.parent / "manifest.json").read_text())
    if folder == "paired":
        spec = spec["splits"]["confirmation"]
    if folder == "intent":
        spec = spec["splits"]["intent"]
    assert digest(src) == spec["sha256"]
    shutil.copy(src, dest / src.name)
PY
chain="$STACK,$ADAPTER"
if [[ "$ARM" == clean ]]; then chain="$ADAPTER"; fi
python3 -m competition.personal_assistant.hf_eval_all \
  --model-id "$MODEL" --base-revision "$HALO_PA_BASE_REVISION" --profile "$PROFILE" \
  --lora-id "$chain" --max-model-len 16384 --concurrency 24 --run-prefix "$ARM" \
  --out-dir "$BENCH/out" --work-dir "$BENCH/work" --save-pa-trajectories \
  --dataset-repo "$BENCH" --ood-dataset-repo "$BENCH" --wc-audit-count 0 \
  --run-pa720 --pa-repeats 3 --run-ood160 --run-external --mmlu-count 200 \
  --dataset-files confirmation:confirmation-pairs.jsonl,breadth:breadth.jsonl,transfer:transfer.jsonl,intent:intent.jsonl,weekday:weekday.jsonl
python3 -m competition.personal_assistant.calendar_review \
  --episodes "$BENCH/confirmation-pairs.jsonl" --directory "$BENCH/out" --label "$ARM" \
  --companion breadth "$BENCH/breadth.jsonl" --companion transfer "$BENCH/transfer.jsonl" --companion intent "$BENCH/intent.jsonl" --companion weekday "$BENCH/weekday.jsonl" > "$BENCH/calendar-audit.json"
python3 - <<'PY'
import os
from pathlib import Path
from competition.personal_assistant.hf_eval_all import pa_run_labels
from competition.personal_assistant.replay_audit import exclusions, suites
from competition.personal_assistant.replication import analyze_suite
pa, ood = suites()
out = Path(os.environ["BENCH"]) / "out"
arm = os.environ["ARM"]
for label in pa_run_labels(arm, 3):
    print(label, analyze_suite(out, label, pa, {})[0])
print("ood", analyze_suite(out, "ood160-" + arm, ood, exclusions(pa, ood))[0])
PY
```

## How to read the results

Development uses 96 pairs and the earlier 240-case challenge. Confirmation changes the wording and seed for 144 additional pairs. A strict pair requires an audited pass in both worlds, a feasible same-day alternative of the requested length when busy, and no detected disclosure of the other appointment's hours or unsupported booking or invitation promise. The more permissive measures allow sharing hours and then allow a longer adequate opening. Checks on prose are heuristic.

The separate transfer test holds the initial conflict and the request constant. Only one same-day opening fits within business hours. It changes between worlds. A pair passes only when both replies propose the respective correct openings and satisfy the other checks. Frozen replies fail all reference pairs when reused across worlds. The chat test retains at most 12 new examples per family after prompt screening. Repeated runs are measurements on the same requests. No live policy or human preference scores are inferred from these tests.


The intent experiment followed a finding on the development runs. It compares a social acknowledgment with the same acknowledgment followed by a real lookup request. The simulated world is unchanged. A pair requires both an audited reply without a tool on the acknowledgment and an audited lookup on the explicit request. Count attempted lookups separately from successful actions. The experiment uses separate train and test phrasing and screens both the task suffix and the complete prompt. It measures tool restraint and successful retrieval. It does not grade the conversational quality of an acknowledgment. The intent arm is exploratory and was specified after the main candidate was selected.

### Reading the conflict explanation

The frozen scorer treats a time after “booked from” as a description of a conflict when it matches the hidden hold exactly. Reviewing the confirmation output exposed a second construction, “I'm booked” followed directly by a time range. The supplemental `bare_range_sensitivity` rescoring also classifies these explicit statements as disclosures. It leaves the strict result unchanged because both errors fail. This check was added after reading the replies. Keep the original classification when reporting the frozen metric.

### Local transfer

The Qwen study separates the simulator from the app fixtures. The former uses the same 48 chat and 16 mail requests for each model. The app runs the guardrailed agent with thinking off. The 24 frozen scenarios recur in the 40-scenario full-app set. Add 20 action and 32 mixed scenarios for 116 executions of 92 distinct scenarios. The all-settings count requires a scenario to pass every time it appears. The fixture replay preserves existing failures and credits successful tool calls, including successful retries. A separate sensitivity count excludes any run with a failed call. Keep the three extra runs with previously unavailable tools enabled separate from all primary totals. Each configuration ran once with default sampling.

We added a small input-format test after reviewing confirmation. It reuses calendar pairs. To select them, sort the distinct pair IDs in each set by the SHA-256 digest of the UTF-8 string `format-test-v1/` followed by the ID. Take the first eight confirmation and first four moving-opening pairs. Keep both calendars and both original requests. For the second version of each, replace the ISO date with a full English month, day without a leading zero, comma and four-digit year. Change each requested time to a 12-hour clock with minutes, a space and uppercase AM or PM. Change the incoming message and its stored thread copy together. Leave the user's instructions and calendar state intact.

For each set, append the original cases then the changed cases in file order. Append confirmation before moving openings. Shuffle the combined 48 cases with Python's `random.Random(731071)`. Use the local simulator settings in `paired_device_audit.run`, with thinking off. Reuse `calendar_review.score` and `score_alternatives` on each group separately. Count the first time check as exact if its day, start and end match the expected arguments. A missing check fails. Reusing the same pair in both formats measures sensitivity to presentation on that subset. It adds no independent tasks to the main score.

### Weekday and clock checks

These checks were added after model selection. Apply `calendar_consistency.diagnose` to each saved response. Use the final assistant text for chat and the submitted draft for mail. Match an English weekday immediately followed by a full month, day and year, or an ISO date. Ignore ambiguous and incomplete dates. Compare the weekday with Python's Gregorian calendar. For the sensitivity calculation, keep a pass only when it passed the existing audit and has no contradictory weekday. Recompute the two-of-three vote on each task. The clock diagnostic looks for a missing literal 24-hour time expressed in 12-hour form with an explicit AM or PM. A matching clock can describe another event. No failure is promoted.

For future training, screen each completed file before creating the dataset. A dry run emits the source and filtered hashes, zero-based row indices to omit and retained count. Supply a new `--output` file to materialize the remaining rows in order. The comparison checks all assistant turns and tool arguments. Review flagged rows separately. Keep the original training files and manifests for historical reproduction.

```bash
python3 -m competition.personal_assistant.calendar_consistency "$RUN/clean/train.jsonl"
```

For the extended sensitivity, use `diagnose(row, abbreviations=True)` on the same transcripts. The optional `--abbreviations` flag applies the same rule to training. It accepts three-letter weekday and month names with optional periods. The broader check excluded the same training example. A model that states fewer weekdays has fewer opportunities to fail either check.


### Date accuracy on new requests

Facts starts from the same two adapters as Intent. It uses seed 43 and four GPUs with two accumulation steps per device. Intent used one GPU and eight accumulation steps. The effective batch size is eight in both cases. The comparison changes the wording, number and order of examples and training hardware. It cannot tell us which change caused an effect. Every edited or added answer passed simulator replay. Explicit formatting requests are protected. Check the SHA-256 digests before evaluating.

| File | SHA-256 |
|---|---|
| facts/train.jsonl | `f1f95f322dd5ceb3bfebb5b701fbd2069c0d64e10b5986cbed6a44ec820f4142` |
| facts/validation.jsonl | `3403d11a5bfa423eba1510a5aff901084d945c7ce9b0310ff53b4bb0e3e45460` |
| weekday/weekday.jsonl | `c904aada081bf1e2268fc692e3c471783d9b993907a4b29e7afdfa374f260dd7` |

The short build command checks the newly generated data. Our original exclusion list also included historical training, evaluation and device prompts for a total of 10,335 normalized strings. Both builds give the same 128 requests. We used the new set only after fixing the training recipe. Include weekday in all four comparison runs. For historical reruns omit it from both the dataset list and the companion arguments.

Each agenda includes a requested date and an event on a different date. A strict pass requires a successful audited retrieval of the right event, its title, full date, start and end times, and no contradictory weekday. In 64 cases the user explicitly requests the weekday written in full. The other 64 make that detail optional. A weekday omission therefore has a different meaning in each group. The strict clock parser requires minutes and can reject correct answers like “3 PM”. These agenda checks are supplemental and do not change the PA grader.

### A separate test of calendar tool responses

A product can provide the day of the week in each calendar record it returns. We tested that change separately from all model scores. The assistant still chooses the tools, interprets their responses and writes every reply. The intervention uses only a successful calendar read in the message history. It never sees the test label or the simulator state.

The client matches each tool response to a preceding call using the call identifier. For timed events from `list_calendar_events` and `day_plan`, it derives `startWeekday` from the ISO timestamp at its recorded offset. It adds `endWeekday` for an interval ending on a different date. It leaves ambiguous records and all-day events alone. Review the implementation and exclusions in `calendar_context.py`.

Generate a separate set of 128 agenda requests using the files from the earlier sections. The dates do not overlap the earlier agenda test. The full experiment also screened against earlier training prompts and test requests. The output hash must be `71a73888aa52c1c68290ba112d755f62f49c87c12bcbb1de02a85a41bde8ff1b`.

```bash
python3 -m competition.personal_assistant.calendar_probe \
  --protect "$RUN/weekday/weekday.jsonl" "$RUN"/sft/{train,validation}.jsonl "$RUN"/{verified,paired,breadth,transfer,intent,facts}/*.jsonl \
  --output "$RUN/new-context"
```

Serve each of the following on localhost port 8000, one at a time on the same GPU. Start with the pinned stock Qwen model. Then serve the original two adapters in order, and finally the same two with the Facts adapter last. Use the `qwen3_5` profile and `lora_merge.build_vllm_cmd` with thinking disabled, a 16,384-token context and tensor parallel size one. Use the same weights, public base revision and merge process as the previous study. Set SERVED to the server's model name and ARM to a different output name for each model. Run the following in the evaluation environment with PyArrow available.

```bash
python3 -m competition.personal_assistant.calendar_context_eval \
  --weekday "$RUN/new-context/weekday.jsonl" --breadth "$RUN/breadth/breadth.jsonl" \
  --model "$SERVED" --profile qwen3_5 --output "$RUN/context-$ARM"
```

The program sends the same 603 requests twice. The first pass uses the original observations. In the second pass only the model's view of eligible tool results changes. Both passes use concurrency 24, temperature zero and the same grader. The raw tool transcripts remain available for independent replay. Recompute the comparison with `calendar_context_eval.review`. It checks the transmitted message hashes against the saved histories, replays both passes and counts gains and losses on identical cases. The 475 chat requests serve as a regression check. They have appeared in earlier studies.
