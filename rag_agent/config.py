from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_BASE = "https://docs.langchain.com"
DOC_PATHS = [
    "oss/python/deepagents/overview",
    "oss/python/deepagents/rag",
    "oss/python/deepagents/subagents",
    "oss/python/deepagents/streaming",
    "oss/python/deepagents/frontend/subagent-streaming",
]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
LOCAL_EMBEDDING_MODEL = "local-tfidf"
BGE_MODEL = "bge-m3"
BGE_DIR = ROOT / "output" / "models" / BGE_MODEL
BGE_REVISION = "4de13258303883538bd53b696b452bf8099f0858"
# Qwen3-Embedding-0.6B, INT8 ONNX export by Qdrant: a stronger multilingual base to train on.
QWEN_MODEL = "qwen3-embedding"
QWEN_DIR = ROOT / "output" / "models" / QWEN_MODEL
QWEN_REVISION = "af95f2c416ffe9379369ad64f9113e865db6112c"
# BAAI bge-reranker-v2-m3 cross-encoder, INT8 ONNX export by onnx-community: scores question-passage pairs.
RERANKER_MODEL = "bge-reranker"
RERANKER_DIR = ROOT / "output" / "models" / RERANKER_MODEL
RERANKER_REVISION = "6f5ff65298512715a1e669753bc754d2bc8f367b"
RERANKER_TRAIN_MODEL = "bge-reranker-train"
RERANKER_TRAIN_DIR = ROOT / "output" / "reranker-tuning" / "base"
RERANKER_TRAIN_SPEC = ROOT / "rag_agent" / "ranking" / "reranker_base.json"
# Qwen3-0.6B chat model (Apache-2.0): the base that finetune_llm.py tunes with LoRA on your PC.
LLM_BASE_MODEL = "qwen3-0.6b"
LLM_BASE_DIR = ROOT / "output" / "models" / LLM_BASE_MODEL
LLM_BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
# The tuned model, merged and exported for onnxruntime-genai; served when ANSWER_LLM=local.
LOCAL_LLM_DIR = ROOT / "output" / "models" / "local-llm"
MODEL_DIR = ROOT / "output" / "models" / "potion-base-8M"
MODEL_REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
# Your own search model: BGE-M3 or Qwen3 plus a question adapter trained on your files by finetune.py.
MY_MODEL = "my-model"
MY_MODEL_DIR = ROOT / "output" / "models" / MY_MODEL
TRAINING_DIR = ROOT / "ranking_models"
FIXTURES_DIR = TRAINING_DIR / "fixtures"
RANKER_PATH = TRAINING_DIR / "ranker.json"


def bge_ready() -> bool:
    return all((BGE_DIR / name).is_file() for name in ("tokenizer.json", "model_int8.onnx")) and all(
        find_spec(module) is not None for module in ("onnxruntime", "tokenizers")
    )


def qwen_ready() -> bool:
    return all((QWEN_DIR / name).is_file() for name in ("tokenizer.json", "model_quantized.onnx")) and all(
        find_spec(module) is not None for module in ("onnxruntime", "tokenizers")
    )


def reranker_ready(directory: Path | None = None) -> bool:
    directory = directory or RERANKER_DIR
    return all((directory / name).is_file() for name in ("tokenizer.json", "model_int8.onnx")) and all(
        find_spec(module) is not None for module in ("onnxruntime", "tokenizers")
    )


def encoder_ready() -> bool:
    """The local encoder needs both its optional packages and downloaded weights."""
    return all((MODEL_DIR / name).is_file() for name in (
        "config.json", "tokenizer.json", "model.safetensors"
    )) and all(find_spec(module) is not None for module in ("model2vec", "safetensors", "tokenizers"))


def my_model_ready() -> bool:
    """finetune.py writes atlas-model.json last, so its presence marks a complete model."""
    return (bge_ready() or qwen_ready()) and all(
        (MY_MODEL_DIR / name).is_file() for name in ("adapter.npz", "atlas-model.json"))
