"""Retrieval settings. Keep the underlying SQL field allowlists in code."""

from settings import CONFIG, read

TOOLS = read(CONFIG)["tools"]
EMBEDDINGS = TOOLS["embeddings"]


def _validate(options, fields, maximum=None):
    for field in fields:
        value = options[field]
        if type(value) is not int or value < 1 or (maximum is not None and value > maximum):
            raise ValueError(f"Invalid tools setting {field}={value!r}")


_validate(TOOLS, ("max_reads",))
_validate(TOOLS, ("default_limit",), 100)
_validate(EMBEDDINGS, ("lexical_candidates", "sample_candidates"), 100)
_validate(
    EMBEDDINGS,
    ("batch_size", "max_tokens", "cache_size", "cpu_threads", "gpu_threads", "minimum_gpu_memory_gib"),
)
