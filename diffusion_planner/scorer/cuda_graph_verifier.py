"""Experiment 4: opt-in CUDA graph replay of a scalar verifier's timestep network.

Captures kinematic/lane projections, timestep decoder and heads using their original eager kernels. Scene/route
encoding, lane geometry and CPU route progress remain outside the graph. No torch.compile or precision change.
One runner belongs to one immutable eval-mode checkpoint and one input signature (including K). Prepare explicitly
before timing; changed signatures raise instead of silently capturing during inference. Single-threaded use only.
"""
import time
import weakref

import torch


class CudaGraphTimestepNetwork:
    def __init__(self, model):
        if model.arch != "timestep" or model.step_lane != "scalars":
            raise ValueError("CUDA graph experiment requires arch=timestep and step_lane=scalars")
        self._model = weakref.ref(model)
        self.graph = None
        self.preparation = None

    @property
    def model(self):
        model = self._model()
        if model is None:
            raise RuntimeError("The verifier owning this graph no longer exists")
        return model

    def eager(self, memory, mask, candidates, scalars):
        """Same network operations used for capture; geometry and scene encoding are supplied by the caller."""
        model = self.model
        tokens = model.step_tokens({}, candidates, lane_features={"scalars": scalars})
        return model._decode_steps(memory, mask, tokens)

    @staticmethod
    def _signature(values):
        return tuple((tuple(x.shape), tuple(x.stride()), x.dtype, x.device) for x in values)

    def _check_context(self, values):
        if self.model.training or torch.is_grad_enabled():
            raise ValueError("CUDA graph replay requires eval mode with gradients disabled")
        if torch.is_autocast_enabled():
            raise ValueError("This experiment requires autocast disabled")
        if any(x.device.type != "cuda" or x.device != values[0].device for x in values):
            raise ValueError("All CUDA graph inputs must be on the same CUDA device")
        if values[0].shape[0] != 1 or values[2].shape[0] != 1:
            raise ValueError("This inference experiment currently supports B=1")

    @torch.no_grad()
    def prepare(self, memory, mask, candidates, scalars, warmup=3):
        """Warm up and capture once. Capture/allocation time is separate from steady-state replay latency."""
        values = (memory, mask, candidates, scalars)
        self._check_context(values)
        if self.graph is not None:
            raise RuntimeError("Graph is already prepared; construct a new runner for a new signature")
        if warmup < 1:
            raise ValueError("At least one graph warmup is required")
        if any(module.training for module in self.model.modules()):
            raise ValueError("All verifier modules must be in eval mode before capture")
        if next(self.model.parameters()).device != memory.device:
            raise ValueError("Verifier weights and CUDA graph inputs must use the same device")
        torch.cuda.synchronize(memory.device)
        start = time.perf_counter()
        before = torch.cuda.memory_allocated(memory.device)
        # Preserve strides, including the non-contiguous ego slice of sampled multi-agent candidates.
        buffers = tuple(torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device) for x in values)
        for buffer, value in zip(buffers, values):
            buffer.copy_(value)
        with torch.cuda.device(memory.device):
            stream = torch.cuda.Stream(device=memory.device)
            stream.wait_stream(torch.cuda.current_stream(memory.device))
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    self.eager(*buffers)
            torch.cuda.current_stream(memory.device).wait_stream(stream)
            torch.cuda.synchronize(memory.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = self.eager(*buffers)
            torch.cuda.synchronize(memory.device)
        self._buffers = buffers
        self._outputs = outputs
        self._input_signature = self._signature(values)
        self._inference_mode = torch.is_inference_mode_enabled()
        self.graph = graph
        self.preparation = {"K": int(candidates.shape[1]), "warmup": warmup,
                            "prepare_ms": 1000 * (time.perf_counter() - start),
                            "allocated_delta_bytes": torch.cuda.memory_allocated(memory.device) - before}
        return dict(self.preparation)

    def __call__(self, memory, mask, candidates, scalars):
        values = (memory, mask, candidates, scalars)
        self._check_context(values)
        if self.graph is None:
            raise RuntimeError("Call prepare before CUDA graph replay")
        if self._signature(values) != self._input_signature:
            raise ValueError("CUDA graph input signature changed; prepare a new runner outside inference timing")
        if torch.is_inference_mode_enabled() != self._inference_mode:
            raise ValueError("Inference-mode setting differs from graph capture")
        for buffer, value in zip(self._buffers, values):
            buffer.copy_(value)
        self.graph.replay()
        logits, aux = self._outputs
        # Graph outputs are overwritten on every replay. Preserve ordinary forward's ownership semantics.
        # These copies (and input copies above) are included in benchmark timings.
        return logits.clone(), {name: value.clone() for name, value in aux.items()}
