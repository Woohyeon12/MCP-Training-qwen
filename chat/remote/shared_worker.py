"""Select the validated LoRA inside the GPU worker's exclusive generation lease."""

from contextlib import contextmanager, nullcontext


class SharedAdapter:
    def __init__(self, model):
        self.model = model
        self.layers = [layer for layer in model.modules() if hasattr(layer, "lora_A")]
        if not self.layers:
            raise RuntimeError("No LoRA layers loaded")
        self.check(True)

    def check(self, enabled):
        for layer in self.layers:
            if layer.merged or layer.disable_adapters == enabled:
                raise RuntimeError("Unexpected LoRA state")
            if enabled and list(layer.active_adapters) != ["default"]:
                raise RuntimeError("Unexpected active adapter")

    @contextmanager
    def select(self, mode):
        if mode not in ("router", "alpha"):
            raise ValueError("Unknown inference mode")
        enabled = mode == "alpha"
        try:
            with nullcontext() if enabled else self.model.disable_adapter():
                self.check(enabled)
                yield enabled
        finally:
            self.check(True)
