# WeMM-JEV 27B on one 24 GiB GPU

[WeMM-JEV](https://modelscope.cn/models/isLinXu/WeMM-JEV) uses the Qwen3.5 hybrid architecture of Qwen3.8-27B. The model card lists Apache-2.0. This experimental adapter implements its D3 text protocol for choice, noul and score decisions. [JevBench](https://benchmarkheaven.com/jev-models/open-weights) v1.8.50 lists a Capability score of 86.3 for the published model. That score does not measure the INT4 deployment or a user adapter.

## Run

Start in the repository root with a CUDA build of PyTorch supporting ATen INT4 matrix multiplication, a BF16 GPU, Triton, AReno, ModelScope and its dataset dependencies. Reserve at least 60 GB of disk for the pinned public snapshot. No remote modeling code is executed.

```sh
python -m examples.jev.wemm.download --output .cache/wemm
python -m examples.jev.wemm.banking77 --scope transfers --output .cache/transfers.jev.jsonl
python -m areno.experimental.wemm --ckpt .cache/wemm --dataset .cache/transfers.jev.jsonl --output runs/wemm --batch-size 64 --mini-bs 64 --reserve-gib 6
python -m examples.jev.wemm.predict --ckpt .cache/wemm --adapter runs/wemm/final --request examples/jev/wemm/transfer.json
```

The example uses the [MTEB Banking77](https://modelscope.cn/datasets/MTEB/banking77) mirror of [Casanueva et al., 2020](https://arxiv.org/abs/2003.04807). It deduplicates inputs before deriving a stratified dev split. Use `--scope all` to cover all 77 intents. For custom JSONL, supply disjoint train, dev and test splits with named questions and targets.

```json
{"split":"train","request":{"state":"Where is my order?","questions":{"intent":{"type":"choice","instructions":"Choose a department.","criteria":{"tracking":null,"refund":null}}}},"targets":{"intent":"tracking"}}
```

## Training and validation

- The `wemm-jev` registry entry uses the public Trainer SDK. Each prompt ends at the empty non-thinking assistant turn. Ordered score levels keep their order. Choice options are shuffled with a seeded generator only during training. Hard and distribution-valued targets use masked cross entropy.
- The frozen text prefix uses group-64 INT4 matrix weights and BF16 activations. Small gates, normalization, embeddings and the last block retain higher precision. The 16 full-attention layers see all real prompt keys. The 48 gated-delta layers retain causal convolution and recurrence. Each row uses a fresh state.
- Training uses two in-memory vectors per question, computed once with a measured token budget. The last block's output projection, gate, up and down projections receive rank-64 LoRA updates with alpha 128. The FP32 decision readout is trainable. Temperature is fit on the dev split only. The final adapter has to reproduce its logits after reload. The step timer excludes feature extraction and downloads.
- Hosted callers pass `on_checkpoint` and `save_interval` to `run` in `areno.experimental.wemm.__main__`. Periodic snapshots and the calibrated final version are serialized in RAM. The final step is returned once, after verification. With no sink the standalone CLI writes its final export under the output directory.
- The memory-only validation runner also checks INT4 packing, samples GPU memory and can compare against a layer-streamed BF16 reference. The comparison is a numerical spot check on held-out questions.

```sh
python -m pytest -q tests/test_wemm_jev_cpu.py
python -m examples.jev.wemm.validate --ckpt .cache/wemm --dataset .cache/transfers.jev.jsonl --output runs/check --batch-size 64 --mini-bs 64 --reserve-gib 6 --compare-bf16 16
```
