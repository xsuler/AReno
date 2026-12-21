"""Single-GPU execution for Sage-Decision, with optional paired base and adapted scores."""

import torch

from areno import LoraConfig
from areno.experimental.sage.protocol import MARKER_ID, MAX_FIELDS, SageProtocol
from areno.models.qwen3_5.sage import TARGETS, DecisionTail, SageBackbone

from .batching import BUCKETS, MAX_TOKENS, chunks, graph_budget


class Execution:
    def __init__(self, model, adapter, paired, graphs):
        self.device = torch.device("cuda", 0)
        config = SageProtocol(model, MAX_TOKENS).config
        self.backbone = SageBackbone(model, self.device, MAX_TOKENS)
        self.backbone.load()
        lora = LoraConfig(rank=64, alpha=128, target_modules=TARGETS)
        self.tail = DecisionTail(self.backbone, config.copy(), lora, 20260920).eval()
        self.original = self.tail.readout.detach().clone() if paired else None
        if adapter is not None:
            self.tail.restore(adapter)
        self.graphs_enabled = graphs
        self.graphs = {}
        self.replays = 0
        self.pool = torch.cuda.graph_pool_handle() if graphs else None
        self.budget = None

    def _forward(self, embedded, lengths):
        features = self.backbone.features(embedded, lengths[:, 0], lengths[:, 1:].contiguous())
        tuned = self.tail(features)
        if self.original is None:
            return tuned.reshape(embedded.size(0), -1)
        # The base policy has BOTH the untouched readout and disabled LoRA.
        with self.tail.adapters.base_only():
            base = torch.func.functional_call(
                self.tail, {"readout": self.original}, (features,), tie_weights=False
            )
        return torch.cat((base, tuned), -1).reshape(embedded.size(0), -1)

    def _graph(self, embedded, lengths):
        key = (*embedded.shape[:2], lengths.size(1))
        if key not in self.graphs:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                static_x = embedded.clone()
                static_n = lengths.clone()
                reference = self._forward(static_x, static_n)
                graph = torch.cuda.CUDAGraph()
                # Capture a full noncausal forward. Sage has no decode phase.
                with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                    output = self._forward(static_x, static_n)
                graph.replay()
                torch.testing.assert_close(output, reference, atol=0.005, rtol=0.005)
            torch.cuda.current_stream().wait_stream(stream)
            self.graphs[key] = (graph, static_x, static_n, output)
            print("Verified CUDA graph", *key, flush=True)
        graph, static_x, static_n, output = self.graphs[key]
        static_x.copy_(embedded)
        static_n.copy_(lengths)
        graph.replay()
        self.replays += 1
        # The next replay can overwrite every output in the shared pool.
        return output.clone()

    @torch.no_grad()
    def run(self, flat_ids, lengths):
        if self.budget is None:
            self.budget = graph_budget(torch.cuda.mem_get_info(self.device)[0] // 1024**2)
        if sum(lengths) != flat_ids.numel():
            raise ValueError("Expected complete prompts")
        rows = list(flat_ids.cpu().long().split(lengths))
        markers = [(row == MARKER_ID).nonzero().flatten() - 1 for row in rows]
        if any(not 1 <= len(pos) <= MAX_FIELDS or pos[0] < 0 for pos in markers):
            raise ValueError("Invalid decision positions")
        fields = max(map(len, markers))
        outputs = [None] * len(rows)
        for positions, size, width in chunks(lengths, self.budget):
            ids = torch.zeros((size, width), dtype=torch.long, device="cpu")
            sizes = torch.zeros((size, 1 + fields), dtype=torch.long, device="cpu")
            sizes[:, 0] = 1
            for dest, i in enumerate(positions):
                ids[dest, : lengths[i]].copy_(rows[i])
                sizes[dest, 0] = lengths[i]
                sizes[dest, 1 : 1 + len(markers[i])] = markers[i]
            embedded = self.backbone.embed(ids)
            call = self._graph if self.graphs_enabled and width <= BUCKETS[-1] else self._forward
            result = call(embedded, sizes.to(self.device))
            for dest, i in enumerate(positions):
                outputs[i] = result[dest]
        return torch.stack(outputs)
