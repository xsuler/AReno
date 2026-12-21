# Strands Decider 31B on one GPU

Continue the text decision model from [ModelScope](https://www.modelscope.cn/models/StrandsAgents/strands-decider-31B-gemma4-v2-2611) on [Banking77](https://www.modelscope.cn/datasets/MTEB/banking77). The experimental `strands-jev` algorithm uses the AReno Trainer SDK, native Gemma 4 checkpoint layout, rotary embeddings and LoRA slots. Run it through the module below. The general `areno train --algo jev` command uses a different candidate-scoring protocol.

## Run

Use an editable AReno checkout with a BF16 CUDA GPU and a fast local SSD. The tested Windows environment uses PyTorch 2.11.0+cu128, Transformers 5.20.1, ModelScope 1.40.2, datasets 5.0.1 and triton-windows 3.6.0. With dependencies installed, `ARENO_BUILD_EXT=0` allows a metadata-only editable install. This path uses PyTorch SDPA and linear operations and starts no distributed workers. The native CUDA engine still requires Linux.

The download command bypasses proxies in its own process and pins the model revision. The dataset converter uses ModelScope snapshot_download and MsDataset. Both accept local working directories. Allow roughly 63 GB for the checkpoint and 80 GB for the full corpus feature cache.

```sh
python examples/jev/strands/download.py --output .cache/decider
python examples/jev/strands/banking77.py --output .cache/banking77.jev.jsonl
python -m areno.experimental.strands --ckpt .cache/decider --dataset .cache/banking77.jev.jsonl --output runs/banking77 --cache-dir .cache/bank-hidden --batch-size 64 --mini-bs 16 --reserve-gib 6
```

For a shorter, eight-intent transfer routing task, use the same checkpoint.

```sh
python examples/jev/strands/banking77.py --scope transfers --output .cache/transfer.jev.jsonl
python -m areno.experimental.strands --ckpt .cache/decider --dataset .cache/transfer.jev.jsonl --output runs/transfers --cache-dir .cache/transfer-hidden --batch-size 64 --mini-bs 32 --batch-tokens 4096 --reserve-gib 6
```

Pass `--source` to the converter to reuse a local ModelScope Banking77 snapshot. Each JSONL line contains a JEV `request`, per-question `targets` and a `split` of `train`, `dev` or `test`. The converter removes normalized text overlaps from training, stratifies dev by intent and keeps the source test split. All examples in each task have the same candidate set. The text encoder accepts choice, noul and score questions with hard labels or normalized distributions. It rejects overlong prompts and media.

## Method and limits

- Follow the [public Strands recipe](https://github.com/strands-labs/strands-decider/blob/main/configs/v2/strands-decider-31B-gemma4-v2-2611.yaml) for the answer boundary, prefix-bidirectional attention, 255 code rows, logit softcap, masked cross entropy, shuffled training choices, LoRA rank 64 and alpha 128. Train one epoch with AdamW at 1e-4, zero weight decay, 5% warmup, cosine decay to 10% and gradient clipping at 1.
- For one 24 GiB GPU, stream the frozen BF16 layers 0–57 across length buckets. Cache their outputs on disk. Update LoRA on layers 58 and 59 plus the readout using FP32 master weights. Only the final answer query needs the last layer's attention output and MLP. All keys and values still participate. The original recipe trains more layers and uses 2,680 rows per update.
- `--batch-size` controls real questions per optimizer step. `--mini-bs` bounds simultaneous training examples. Incomplete batches retain the correct per-example weight. `--window-tokens` and `--batch-tokens` cap frozen activations and each padded forward. Reduce these for smaller GPUs or longer prompts. The allocator cap subtracts the requested reserve and 1 GiB from initial free memory. Other processes can change free memory while a job runs.
- Use the same checkpoint, tokenization, layer split and frozen batch layout to reuse cached activations. Each microbatch maps only the files it needs. Keep the cache private like the input data. The training option order is seeded once and fixed across cache reuse and epochs. Reusing a cache starts a fresh optimizer run.
- `events.jsonl`, `metrics.jsonl`, TensorBoard and `results.json` cover cache work, optimization and evaluation. The dev split fits the temperature. The test split measures accuracy, negative log likelihood and Brier score before and after training. The runner reloads a fresh tail and checks exact logits on a dev batch before final evaluation. See `evaluation.json` for paired predictions summarized as metrics, common confusions and test question indices.
- Keep all four files in `final/` together. The PEFT adapter, readout and decision configuration require the original frozen checkpoint for inference. They contain no optimizer state.

## Single-device measurements

One Windows run on an RTX 5090 Laptop GPU with a 6 GiB reserve used 17,902,336 trainable parameters. Step times below come from optimizer updates in `metrics.jsonl`. The first run also pays for feature extraction. Whole-device memory was sampled every 500 ms.

| Task | Train / dev / test | Batch / microbatch | Updates measured | Median / slowest update | Lowest free memory |
| --- | --- | --- | --- | --- | --- |
| Transfer routing | 1,079 / 121 / 318 | 64 / 32 | 17 of 17 | 0.388 / 0.754 s | 15,988 MiB |
| Banking77 | 8,986 / 1,000 / 3,076 | 64 / 16 | 102 of 141 | 1.730 / 2.463 s | 7,797 MiB |

The transfer run used a 524,288-token window. Feature extraction took 214.88 s and the complete run took 233.68 s, or 13.75 s per update including setup and evaluation with local weights. Reloaded logits matched exactly. Test accuracy rose from 86.79% to 87.11% (one more correct answer), while negative log likelihood worsened from 0.4291 to 0.4471 and Brier score from 0.2116 to 0.2212.

The full 77-intent corpus contained 7,311,272 input tokens. Building its 1,648 cached batches took about 113 minutes. The initial process exited during the transition to training. After bounding file mappings to each microbatch, the next run reused all cached batches and completed the base evaluation and 102 updates before a requested stop. The full task has no final adapted score from this measurement.

## Score a request

Use the short transfer model and the supplied [example request](transfer.json). The script returns the highest probability option and the distribution over the supplied candidates for each question. It scans the checkpoint once per invocation. Omit `--adapter` to score with the original weights.

```sh
python examples/jev/strands/predict.py --ckpt .cache/decider --adapter runs/transfers/final --request examples/jev/strands/transfer.json
```

## Reproduce the checks

```sh
python -m pytest -q tests/test_strands_jev_cpu.py
python examples/jev/strands/predict.py --ckpt .cache/decider --verify
```

The CPU tests cover registration, loss, masks, token boundaries, data splits, uneven microbatches, cache invalidation, gradients and adapter round trips on a tiny model. The GPU command checks token IDs and state boundaries for all text questions in the checkpoint's golden vectors. It scores text questions of up to 3,072 tokens against the base model, with the [Strands conformance thresholds](https://github.com/strands-labs/strands-decider/blob/main/tests/core_conformance.py) of at least 1,000 questions, 98% top-1 agreement and a mean maximum probability error of at most 0.02.
