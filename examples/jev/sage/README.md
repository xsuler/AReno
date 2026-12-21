# Sage-Decision-1.5-9B on one 24 GiB GPU

This example uses [InternLM's Sage-Decision-1.5-9B](https://huggingface.co/internlm/Sage-Decision-1.5-9B) for structured text decisions. The model and its Qwen3.5 backbone are available under Apache-2.0. Its published [JevBench Capability score](https://benchmarkheaven.com/jev-models/open-weights) is 78.8. A trained adapter needs its own evaluation.

## Run

Start with a CUDA build of PyTorch, a BF16 GPU, Triton, AReno, the Hugging Face Hub client and ModelScope with its dataset dependencies. The explicitly selected Hugging Face source is pinned by commit. The five public language shards total 17.91 GB. The downloader skips the vision tower, projector and remote code.

```sh
python -m examples.jev.sage.download --output .cache/sage
python -m examples.jev.sage.banking77 --scope transfers --output .cache/transfers.jev.jsonl
python -m areno.experimental.sage --ckpt .cache/sage --dataset .cache/transfers.jev.jsonl --output runs/sage --batch-size 64 --mini-bs 64 --reserve-gib 6
python -m examples.jev.sage.predict --ckpt .cache/sage --adapter runs/sage/final --request examples/jev/sage/transfer.json
```

The example uses the [MTEB Banking77](https://modelscope.cn/datasets/MTEB/banking77) mirror of [Casanueva et al., 2020](https://arxiv.org/abs/2003.04807). It deduplicates inputs before deriving a stratified dev split. Use `--scope all` to cover all 77 intents. For custom JSONL, supply disjoint train, dev and test splits with named questions and targets.

```json
{"split":"train","request":{"state":"Where is my order?","questions":{"intent":{"type":"choice","instructions":"Choose a department.","criteria":{"tracking":"","refund":""}}}},"targets":{"intent":"tracking"}}
```

## Execution

- The text protocol follows the field order and single-token answer symbols in Shanghai AI Laboratory's [inference.py](https://huggingface.co/internlm/Sage-Decision-1.5-9B/blob/main/inference.py). The supported subset has up to eight fields, 255 options per field and 1,536 tokens per prompt. Fields share one forward pass over the same prompt. Each decision is scored immediately before its marker. Targets stay outside the input.
- BF16 covers all 32 blocks. Full attention uses every valid key, while the 24 delta layers remain causal. The embedding table stays memory-mapped on the host. Only the selected code rows of the language head are trainable. The final block also has rank-64 LoRA on the attention output, gate, up and down projections. Frozen features stay in memory.
- The experimental `sage-jev` algorithm uses the public Trainer SDK. It calibrates on dev and reports paired test metrics on unseen rows. A reload check compares predictions exactly. Reserve 6 GiB for other work via `--reserve-gib 6`. The allocator also allows 1 GiB for CUDA overhead.
- Pass `on_checkpoint` and a step-based `save_interval` to `run` for hosted training. Periodic and final adapters are serialized in memory. The CLI writes a final export only when a checkpoint sink is absent.

## Verification

```sh
python -m pytest -q tests/test_sage_jev_cpu.py
python -m examples.jev.sage.validate --ckpt .cache/sage --dataset .cache/transfers.jev.jsonl --output runs/check --batch-size 64 --mini-bs 64 --reserve-gib 6
```

The validation command samples device memory every 100 ms and keeps the model export in RAM. Optimizer timing excludes the one-time download and frozen feature pass. Report these durations separately.

## Banking77 transfer-intent check

With the pinned weights, seed 20260920, rank 64, learning rate 0.0001 and one epoch, the transfer subset has 1,079 training, 121 validation and 318 test examples. The following measurements used the validation command above. The training run updates 4,714,496 parameters over 17 optimizer steps. Both devices reproduced the validation logits exactly after an in-memory export and reload.

| Device | Frozen feature pass | Mean optimizer step | Total after download | Peak PyTorch reserved | Minimum sampled free |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3090, Linux | 87.06 s | 23 ms | 92.14 s | 14,040 MiB | 9,200 MiB |
| RTX 5090 Laptop, Windows | 85.07 s | 60 ms | 103.36 s | 14,576 MiB | 8,499 MiB |

The base model classified 286 of 318 test cases correctly (89.94%). The adapter fixed one error and introduced two, giving 285 correct (89.62%). Macro F1 fell from 0.8978 to 0.8945. This check establishes training and reload behavior. It gives no evidence of an improvement on this subset. Compare held-out results on your own data before deploying an adapter. Downloads, package installation and the time to upload optional versions are outside the measured run.
