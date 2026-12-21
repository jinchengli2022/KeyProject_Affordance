"""Replay Valen's unpadded Qwen3.5 language forward with new embeddings and positions."""
from collections import OrderedDict

from transformers.modeling_outputs import BaseModelOutputWithPast

from ..cuda_graph import CudaGraph


class LanguageGraph:
    def __init__(self, forward):
        self.forward = forward
        self.graphs = OrderedDict()

    def _decode(self, inputs, positions):
        return self.forward(inputs_embeds=inputs, position_ids=positions, use_cache=False).last_hidden_state

    def __call__(self, **kwargs):
        inputs, positions = kwargs["inputs_embeds"], kwargs["position_ids"]
        mask = kwargs.get("attention_mask")
        if mask is not None and not mask.all():
            return self.forward(**kwargs)
        key = (inputs.shape, positions.shape)
        if key not in self.graphs:
            if len(self.graphs) == 4:
                self.graphs.popitem(last=False)
            self.graphs[key] = CudaGraph(self._decode, inputs, positions)
        self.graphs.move_to_end(key)
        hidden = self.graphs[key](inputs, positions)
        return BaseModelOutputWithPast(last_hidden_state=hidden)
