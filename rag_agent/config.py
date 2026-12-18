from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "game_guides"
DOCS_BASE = "https://raw.githubusercontent.com/MicrosoftDocs/minecraft-creator/main/creator/Documents"
DOC_PATHS = ["BehaviorPack.md", "ResourcePack.md", "IntroductionToAddEntity.md"]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
LOCAL_EMBEDDING_MODEL = "local-tfidf"
MODEL_DIR = ROOT / "output" / "models" / "potion-base-8M"
MODEL_REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
TRAINING_DIR = ROOT / "ranking_models"
FIXTURES_DIR = TRAINING_DIR / "fixtures"
RANKER_PATH = TRAINING_DIR / "ranker.json"


def encoder_ready() -> bool:
    """The local encoder needs both its optional packages and downloaded weights."""
    return all((MODEL_DIR / name).is_file() for name in (
        "config.json", "tokenizer.json", "model.safetensors"
    )) and all(find_spec(module) is not None for module in ("model2vec", "safetensors", "tokenizers"))
