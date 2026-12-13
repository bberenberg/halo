# Qwen personal assistant

## Track

- `ft-hf` with `Qwen/Qwen3.5-4B`
- Team lead: `@bberenberg`
- Public submission branch `ft-hf`
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed

We trained Qwen to use five apps through supervised examples and offline GRPO. We then gave it 1,996 examples of scheduling and event lookup. We chose this version because it handled conflicts better and made fewer unsupported promises in email.

## Results

On one RTX PRO 6000, stock Qwen passed 362, 362, 365 of 720 simulated assistant tasks (50.42%). With three stages of training it passed 695, 694, 694 (96.44%). Stricter checks on tool calls and drafts gave 49.91% and 96.44%. A second job with the same three adapters and image measured 50.74% stock and 96.34% tuned. Stock Qwen hit the turn limit 58 times in the first run and 53 in the second. Each counted as a failure. The trained model never hit the limit.

We asked the same scheduling question twice, once with an open calendar and once with the hour booked. Extra practice raised the number of requests with both replies correct from 73 to 142 of 144. Instruction following fell from 118 to 112 of 150. On a separate test Qwen missed 51 of 64 explicit weekday requests.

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
