"""Replay a fixed tensor computation in one serial model worker."""
import torch


class CudaGraph:
    """Inputs have a fixed shape. Outputs are borrowed until the next replay."""

    def __init__(self, forward, *examples):
        # Keep tensors closed over by forward (e.g. position tables) alive
        # for as long as the graph uses their device addresses.
        self._forward = forward
        self.inputs = [x.clone() for x in examples]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = forward(*self.inputs)

    def __call__(self, *values):
        for target, value in zip(self.inputs, values, strict=True):
            target.copy_(value)
        self.graph.replay()
        return self.outputs
