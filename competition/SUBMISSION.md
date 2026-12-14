# Qwen personal assistant

## Track

- `ft-hf` with `Qwen/Qwen3.5-4B`
- Team lead: `@bberenberg`
- Public submission branch `ft-hf`
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed

As the 16 GB Mac entry tier for Banana, Qwen was trained on five apps with supervised examples and offline GRPO, then given 1,996 extra scheduling and lookup examples. We chose this three-stage checkpoint because it handled calendar conflicts more reliably and stopped making unsupported promises in email drafts.

## Results

Across three passes on one RTX PRO 6000, stock Qwen solved 362, 362 and 365 of 720 tasks (50.42%), while the three-stage model solved 695, 694 and 694 (96.44%). Stricter checks on tool calls and drafts kept 49.91% stock and 96.44% tuned. A fresh repeat job with the same three adapters and image scored 50.74% stock and 96.34% tuned. Stock Qwen hit the turn limit 58 times in the first run and 53 in the second (each counted as a failure), whereas the trained model never hit it.

On paired free-and-busy scheduling requests, extra practice lifted the count with both replies right from 73 to 142 of 144. General instruction following dipped from 118 to 112 of 150, and Qwen missed 51 of 64 explicit weekday prompts on a separate test before adding weekday output to the calendar tool.

## Reproduction

The manifest pins the supervised and offline GRPO adapters followed by `bberenberg/banana-qwen35-4b-scheduling-lora`. The final stage used `bberenberg/banana-scheduling-v1`, seed 43 and four L40S GPUs. Run `PYTHONPATH=. python3 -m competition.personal_assistant.train_scheduling` on a fresh training image. See `extra.parent_training_command` for the earlier stages.

To compare stock Qwen and the three-stage model on the Halo 1.3.0 vLLM image, run the following from the submission root. It took 976 seconds with pinned adapters and test data already staged. Downloading those files adds time.

```bash
PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/ft-hf/submission.yaml --out /tmp/halo-matched-ft-hf --repeats 3 --fresh-run
```

## What it builds on

<https://huggingface.co/Qwen/Qwen3.5-4B> and <https://github.com/whitecircle/halo>

## Limits

The tasks share simulator templates. Blind judging, live policy checks and Mac tests cover the two-stage version only.

[Interactive writeup](https://huggingface.co/spaces/bberenberg/banana-halo-post-training) · [Walkthrough](https://bberenberg-banana-halo-post-training.static.hf.space/demo.mp4)

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
