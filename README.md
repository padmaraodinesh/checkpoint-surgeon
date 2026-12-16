# checkpoint-surgeon

A command-line tool that inspects, compares, health-checks and repairs PyTorch checkpoints. Most broken checkpoints load without an error and then go wrong quietly: a NaN in one conv filter, keys saved through `DistributedDataParallel` with a `module.` prefix, or a training run that "resumes" with a fresh LR schedule because nobody saved the scheduler. `checkpoint-surgeon` finds these problems before you spend GPU hours on them. It can also do the mechanical fixes (rename keys by regex, drop keys, cast dtypes), verifies the file it writes, and leaves a JSON audit report.

## Features

- **`inspect PATH`**: lists every tensor (name, shape, dtype, numel), total and per-dtype parameter counts, and the checkpoint layout. It recognises a raw `state_dict`, a training dict (`model` / `optimizer` / `scheduler` / `ema` / `epoch` / `step` / RNG / config) and Lightning-style files (`state_dict`, `optimizer_states`, `lr_schedulers`, `global_step`).
- **`diff A B`**: missing and unexpected keys, shape mismatches, dtype changes, and per-tensor max |a-b| and relative L2 change. It also counts NaN/Inf flips and compares optimizer param groups (lr, step counters), scheduler `last_epoch`, EMA presence and epoch/step. When the key sets differ only by a wrapper prefix (`module.`, `_orig_mod.`, ...), it says so and still compares the values through that mapping.
- **`health PATH`**: NaN/Inf counts, per-layer norms, max |w| and std. Dead-unit heuristic: Linear rows or Conv filters whose norm is ~0, either absolutely or relative to the layer's median. Optimizer sanity: negative or non-finite Adam `exp_avg_sq`, per-parameter step counters that disagree, an optimizer step that differs from the stored step, and optimizer moments whose shapes match no model parameter (an optimizer saved from a different model).
- **`resume-check PATH`**: flags checkpoints that would resume wrong: a bare `state_dict`, missing optimizer state, missing scheduler state (an error when the param groups carry `initial_lr`, which proves a scheduler was attached), missing RNG state, missing EMA weights when the saved config enables EMA, a scheduler `_last_lr` that disagrees with the optimizer lr, and inconsistent epoch/step counters.
- **`repair PATH OUT`**: `--rename REGEX REPL` (repeatable), `--strip-ddp`, `--strip-compile`, `--drop REGEX`, `--cast {float16,bfloat16,float32,...}`. It applies the same edits to EMA weights, refuses key collisions, never overwrites the input, reloads the output to verify it, and writes `OUT.report.json`.
- Every command takes `--json` (strict JSON; non-finite floats become strings). Exit codes are CI-friendly: `0` ok, `1` problems found (`--strict` also fails on warnings), `2` could not load or bad usage.
- Files are loaded with `torch.load(weights_only=True)`. If that fails, the tool stops with a clear message. Full unpickling only happens with an explicit `--allow-pickle`.

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your usual torch build
pip install -e .
```

Requires Python >= 3.10, `torch`, `click` and `rich`.

## Quickstart

```bash
python examples/make_demo_checkpoints.py            # writes demo_ckpts/healthy.pt and demo_ckpts/broken.pt
checkpoint-surgeon inspect demo_ckpts/broken.pt
checkpoint-surgeon resume-check demo_ckpts/broken.pt
checkpoint-surgeon health demo_ckpts/broken.pt
checkpoint-surgeon diff demo_ckpts/healthy.pt demo_ckpts/broken.pt
checkpoint-surgeon repair demo_ckpts/broken.pt demo_ckpts/fixed.pt --strip-ddp
checkpoint-surgeon health demo_ckpts/broken.pt --json | jq '.findings'
```

Without installing, run `PYTHONPATH=src python -m checkpoint_surgeon.cli ...` instead.

The demo script trains a small CNN (2,022 parameters, AdamW, cosine schedule, EMA) for 3 of 10 planned epochs on CPU with a fixed seed and saves a complete checkpoint. It then saves a broken copy with faults that happen in real projects: DDP `module.` key prefixes, one NaN in a conv weight, two conv filters zeroed out, one negative Adam second-moment value, scheduler/RNG/EMA state left out (although the config sets `ema_decay`), and a stale `global_step`.

## Example output

All output below comes from a real run of the commands above (`COLUMNS=100`).

```text
$ checkpoint-surgeon resume-check demo_ckpts/broken.pt
demo_ckpts/broken.pt  (training)  WILL NOT RESUME CORRECTLY
  ok  model weights present
  ok  optimizer state for 12 params
  ok  counters (epoch=3, step=20)
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ severity ┃ code                    ┃ where ┃ message                                             ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ error    │ MISSING_EMA             │       │ config 'config' enables EMA but no EMA weights were │
│          │                         │       │ saved: EMA restarts from current weights            │
│ error    │ MISSING_SCHEDULER       │       │ optimizer param groups carry 'initial_lr' (an LR    │
│          │                         │       │ scheduler was attached) but no scheduler state was  │
│          │                         │       │ saved: the schedule restarts at last_epoch=-1 on    │
│          │                         │       │ resume                                              │
│ warning  │ MISSING_RNG_STATE       │       │ no RNG state: data order, dropout and augmentation  │
│          │                         │       │ diverge from an uninterrupted run                   │
│ warning  │ OPTIMIZER_STEP_MISMATCH │       │ optimizer step counter 30 != stored global_step 20  │
└──────────┴─────────────────────────┴───────┴─────────────────────────────────────────────────────┘
[exit 1]
```

```text
$ checkpoint-surgeon health demo_ckpts/broken.pt --max-rows 8
demo_ckpts/broken.pt  18 tensors
per-layer stats
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━┳━━━━━━━━┳━━━━━┳━━━━━┳━━━━━━━━━━━━┓
┃ tensor                                ┃  norm ┃ max |w| ┃    std ┃ nan ┃ inf ┃ dead/units ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━╇━━━━━━━━╇━━━━━╇━━━━━╇━━━━━━━━━━━━┩
│ module.features.0.weight              │  1.58 │   0.336 │  0.187 │   1 │   0 │        0/8 │
│ module.features.0.bias                │ 0.633 │   0.297 │  0.225 │   0 │   0 │            │
│ module.features.1.weight              │  2.82 │    1.03 │ 0.0287 │   0 │   0 │            │
│ module.features.1.bias                │ 0.085 │  0.0447 │ 0.0294 │   0 │   0 │            │
│ module.features.1.running_mean        │ 0.611 │   0.289 │  0.217 │   0 │   0 │            │
│ module.features.1.running_var         │ 0.922 │   0.456 │ 0.0607 │   0 │   0 │            │
│ module.features.1.num_batches_tracked │     - │       - │      - │   0 │   0 │            │
│ module.features.4.weight              │  2.28 │   0.164 │ 0.0672 │   0 │   0 │       2/16 │
└───────────────────────────────────────┴───────┴─────────┴────────┴─────┴─────┴────────────┘
optimizer: 12 params, step 30..30, negative 2nd-moment tensors=1, non-finite state tensors=0
┏━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ severity ┃ code                             ┃ where                    ┃ message                 ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ error    │ NONFINITE_WEIGHTS                │ module.features.0.weight │ model: 1 NaN and 0 Inf  │
│          │                                  │                          │ of 72 values            │
│ error    │ OPTIMIZER_NEGATIVE_SECOND_MOMENT │ state.4.exp_avg_sq       │ param 4 'exp_avg_sq'    │
│          │                                  │                          │ has 1 negative value(s) │
│          │                                  │                          │ (must be >= 0)          │
│ warning  │ DEAD_UNITS                       │ module.features.4.weight │ model: 2/16 output      │
│          │                                  │                          │ units have ~zero weight │
│          │                                  │                          │ norm                    │
│ warning  │ OPTIMIZER_STEP_MISMATCH          │                          │ optimizer step 30 !=    │
│          │                                  │                          │ stored global_step 20   │
│          │                                  │                          │ (more optimizer updates │
│          │                                  │                          │ than recorded steps)    │
└──────────┴──────────────────────────────────┴──────────────────────────┴─────────────────────────┘
[exit 1]
```

```text
$ checkpoint-surgeon diff demo_ckpts/healthy.pt demo_ckpts/broken.pt --max-rows 5
A demo_ckpts/healthy.pt  (training)
B demo_ckpts/broken.pt  (training)
model tensors: A=18 B=18  compared=18 identical=16
missing in B (18): features.0.bias, features.0.weight, features.1.bias,
features.1.num_batches_tracked, features.1.running_mean (+13 more)
unexpected in B (18): module.features.0.bias, module.features.0.weight, module.features.1.bias,
module.features.1.num_batches_tracked, module.features.1.running_mean (+13 more)
hint: B keys look like A keys with prefix 'module.' added (fix with `checkpoint-surgeon repair`)
values below are compared through that prefix mapping
largest changes (2 tensors differ)
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ tensor                                       ┃ max |a-b| ┃ rel change ┃ NaN/Inf flips ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ features.0.weight ~ module.features.0.weight │         0 │          0 │             1 │
│ features.4.weight ~ module.features.4.weight │      0.16 │      0.341 │             0 │
└──────────────────────────────────────────────┴───────────┴────────────┴───────────────┘
optimizer: step 30 -> 30, lr unchanged, params 12 -> 12
scheduler: present A=True B=False, last_epoch 30 -> None
ema: present A=True B=False
epoch 3 -> 3, step 30 -> 20
[exit 1]
```

```text
$ checkpoint-surgeon repair demo_ckpts/broken.pt demo_ckpts/fixed.pt --strip-ddp
model: renamed 18, dropped 0, cast 0, tensor bytes 7.9 KB -> 7.9 KB
  module.features.0.weight -> features.0.weight
  module.features.0.bias -> features.0.bias
  module.features.1.weight -> features.1.weight
  module.features.1.bias -> features.1.bias
  module.features.1.running_mean -> features.1.running_mean
  ... 13 more renames
wrote demo_ckpts/fixed.pt (36.8 KB); reload check ok
report: demo_ckpts/fixed.pt.report.json
[exit 0]
```

After the repair, `diff healthy.pt fixed.pt` no longer reports missing or unexpected keys. It still exits 1, because the NaN in `features.0.weight` is a real fault that renaming cannot fix:

```text
largest changes (2 tensors differ)
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ tensor            ┃ max |a-b| ┃ rel change ┃ NaN/Inf flips ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ features.0.weight │         0 │          0 │             1 │
│ features.4.weight │      0.16 │      0.341 │             0 │
└───────────────────┴───────────┴────────────┴───────────────┘
```

The healthy checkpoint passes every check (`resume-check` reports `RESUMABLE`, `no problems found`, exit 0). On this machine one CLI call takes about 1.5 s, most of it importing torch. The 44 tests run in about 2.5 s on CPU.

## Design decisions

- **Safe by default.** `torch.load(weights_only=True)` cannot run code embedded in a checkpoint. Falling back to full unpickling silently would defeat that, so the fallback needs `--allow-pickle` and the report records which loader was used.
- **Structure detection by known keys, not by framework.** Common key names (`model`, `state_dict`, `optimizer_states`, `lr_schedulers`, `ema`, `global_step`, ...) are matched in priority order. Each one is validated by shape: an optimizer must have `param_groups` and `state`, and an EMA must be a tensor dict, possibly nested under `shadow`/`state_dict`/`module`. One parser covers hand-rolled loops and Lightning-style files.
- **Evidence over guesses for resume checks.** A missing scheduler is only an *error* when `initial_lr` is present in the optimizer param groups, which PyTorch schedulers write when they attach. Missing EMA is only an error when the saved config turns EMA on (`ema_decay > 0`, `use_ema: true`, `ema: {enabled: true}`).
- **Dead units are relative.** A unit is dead when its weight-row norm is at or below `max(atol, rtol * median row norm)`. This works across layers of very different scale. A layer with every unit dead is an error; a partly dead layer is a warning.
- **Diff survives renames.** If the key sets differ only by a wrapper prefix, the values are compared through that mapping, so a NaN hidden behind a `module.` rename still shows up.
- **Repairs are verified.** The output is reloaded with the same loader, and its keys, shapes and dtypes must match the planned result. Key collisions abort before anything is written.
- **Findings are data.** Every check returns `Finding(severity, code, message, key)`. The same objects drive the rich tables, the JSON output and the exit codes.

## Limitations

- Only single-file `torch.save` checkpoints. Sharded or distributed formats (FSDP/DCP directories, safetensors, DeepSpeed ZeRO shards) are not supported.
- When a checkpoint holds several optimizers or schedulers (lists), only the first is analysed.
- The step-consistency checks assume the optimizer's `step` counts the same updates as the stored `global_step`. With gradient accumulation or several optimizers, `OPTIMIZER_STEP_MISMATCH` can be a false positive. It is a warning for that reason.
- The dead-unit heuristic looks only at weights of dimension 2 or more whose names end in `weight`. It does not use activations, so a unit that is dead because of its bias or the data distribution goes undetected.
- `repair` does not change optimizer state. Optimizer moments are indexed by parameter position, so dropping model keys can misalign them; the tool warns but does not fix this.
- The tool reports and repairs key-level problems. It cannot restore state that was never saved, such as scheduler, RNG or EMA.

## Development

```bash
PYTHONPATH=src pytest -q
```

## License

MIT, see [LICENSE](LICENSE).
