# Demo 4 Qwen 4B: missing confidence values due to 32-token cutoff

The raw confidence outputs are explanatory text that reaches the original `max_new_tokens=32` cap without supplying any confidence number. No CPU parser can infer a score that was not generated.

## Changes

- Replaces only `demo4_collect.py`. Retain your current, already-fixed `demo4_prompts.py` from the XML-answer and confidence-parser fixes; **do not overwrite it with an earlier version**.
- For **both Qwen methods**, and only in the **confidence stage**, the collector begins the assistant response with `CONFIDENCE: `. This is assistant prefilling, not a change to the system or user prompts. Llama is unaffected.
- Raises the confidence generation ceiling from 32 to 96 tokens. This is a maximum, not a fixed generation length.
- Adds a CPU-only `demo4_reset_pilot_confidence.py` that removes selected confidence-stage checkpoint rows for regeneration, preserving every answer-stage row and making timestamped backups.
- The existing frozen Demo 3 inputs and Slurm scripts are unchanged. No new seeds or parallel jobs.

**Experiment comparability:** The Qwen confidence decoding procedure has changed from the initial pilot. For consistency, regenerate the pilot confidence stages for **both Qwen models and both methods** before full collection. The answer stages are reused. Clearly document the prefix in your methodology; it is used uniformly for the Qwen baseline and new system-prompt variant.

## Install (no GPU)

Upload ZIP to `/home/cxg438/447_demo2/`, check that no Demo 4 Slurm jobs are running, then:

```bash
cd ~/447_demo2
unzip -o demo4_qwen_confidence_prefill_patch.zip
python demo4_selftest.py
```

## Reset pilot confidence stages (CPU only)

These commands will **not** delete or regenerate the answers:

```bash
python demo4_reset_pilot_confidence.py --model qwen_1p7b --all --first-n 2
python demo4_reset_pilot_confidence.py --model qwen_4b --all --first-n 2
```

Inspect counts. If correct, apply:

```bash
python demo4_reset_pilot_confidence.py --model qwen_1p7b --all --first-n 2 --apply
python demo4_reset_pilot_confidence.py --model qwen_4b --all --first-n 2 --apply
```

Expected: 12 confidence stages reset for each model (3 datasets x 2 questions x 2 methods).

## Test again, one model at a time

```bash
sbatch scripts/demo4_qwen_4b.slurm --limit-per-dataset 2
```

Wait for job to finish. Since only confidence stages are missing, the 12 answer generations are reused. The patched collector should report 12 remaining stages. Afterward:

```bash
python demo4_export.py --allow-incomplete
```

Run your previous coverage check; inspect any unexpected `None` score. Test a slightly larger sample only if desired. To verify the unchanged user prompts, note that `structured_answer_prompt` and `structured_confidence_prompt` are untouched.

Then rerun Qwen 1.7B pilot confidence stages:

```bash
sbatch scripts/demo4_qwen_1p7b.slurm --limit-per-dataset 2
```

When both pilots show high coverage, submit the full serial pipeline:

```bash
bash scripts/submit_demo4_serial.sh
```

Use `python demo4_status.py` to monitor and `python demo4_export.py` after completion. **Do not run any reset utility while a collector is running**.

## Caveat

Prefilling the answer with `CONFIDENCE: ` makes numeric-first outputs more likely but cannot mathematically guarantee a number. If any new raw confidence outputs still contain no score, share those samples for additional diagnosis. Do not invent missing confidence values.
