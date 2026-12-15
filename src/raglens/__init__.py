"""RAGLens AI — evaluate a retrieval pipeline before wiring it to an LLM."""

from .chunking import Chunk, chunk_corpus, chunk_document
from .evaluate import evaluate_config, sweep_configs
from .index import TfidfIndex

__version__ = "0.1.0"
__all__ = [
    "Chunk",
    "TfidfIndex",
    "chunk_corpus",
    "chunk_document",
    "evaluate_config",
    "sweep_configs",
    "__version__",
]
