"""Central configuration for the friend-simulator chatbot.

Everything tunable lives here so the individual scripts stay simple.
Defaults are chosen for an RTX 2070 (8 GB VRAM, Turing -> no bf16) and 16 GB RAM.
"""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Base model
# --------------------------------------------------------------------------- #
# Ollama only ships quantized GGUF files, which cannot be finetuned. We therefore
# pull the same model twice: the Ollama tag (for baseline testing + its chat
# template) and the original Hugging Face weights (for finetuning).
#
# Other combinations that fit 8 GB with QLoRA:
#   "qwen2.5:1.5b" / "Qwen/Qwen2.5-1.5B-Instruct"   (faster, weaker)
#   "qwen2.5:7b"   / "Qwen/Qwen2.5-7B-Instruct"     (tight; set MAX_SEQ_LEN=512, BATCH_SIZE=1)
OLLAMA_BASE_MODEL = "qwen2.5:3b"
HF_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# GGUF quantization used by llama-quantize.
OLLAMA_QUANTIZATION = "Q4_K_M"

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
if project_home := os.environ.get("CYBEROGRE_HOME"):
    WORK_DIR = Path(project_home).expanduser().resolve()
elif data_home := os.environ.get("DATA"):
    WORK_DIR = (Path(data_home).expanduser() / "CyberOgre").resolve()
else:
    local_data_dir = Path.home() / "Files" / "Data" / "CyberOgre"
    WORK_DIR = local_data_dir.resolve() if local_data_dir.is_dir() else ROOT

MODELS_DIR = WORK_DIR / "models"
BASE_MODEL_DIR = MODELS_DIR / "base"          # HF weights
DEFAULT_NAME = "unsorted"
LEGACY_RUN_NAME = "unnamed"
DEFAULT_RUN_NAMES = {"", DEFAULT_NAME, LEGACY_RUN_NAME}
RUN_NAME = os.environ.get("CYBEROGRE_RUN", "")
RUN_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
if RUN_NAME and not RUN_NAME_PATTERN.fullmatch(RUN_NAME):
    raise SystemExit("CYBEROGRE_RUN must contain lowercase letters, digits, or hyphens and start with a letter or digit.")
if RUN_NAME in DEFAULT_RUN_NAMES:
    RUN_NAME = ""


def run_directories(name: str) -> tuple[Path, Path]:
    folder = DEFAULT_NAME if name in DEFAULT_RUN_NAMES else name
    return MODELS_DIR / "runs" / folder, WORK_DIR / "outputs" / "runs" / folder


RUN_MODELS_DIR, RUN_OUTPUT_DIR = run_directories(RUN_NAME)
RUN_BUILD_DIR = WORK_DIR / "build" / (RUN_NAME or DEFAULT_NAME)
ADAPTER_DIR = RUN_MODELS_DIR / "lora_adapter"
MERGED_MODEL_DIR = RUN_MODELS_DIR / "merged"
GGUF_FILE = RUN_MODELS_DIR / "merged.gguf"
CHECKPOINT_DIR = RUN_OUTPUT_DIR / "checkpoints"
TRAINING_RECEIPT = RUN_OUTPUT_DIR / "training.json"
EXPORT_RECEIPT = RUN_OUTPUT_DIR / "export.json"
OLLAMA_FINETUNED_MODEL = f"friends-bot-{RUN_NAME}" if RUN_NAME else "friends-bot"

DATA_ROOT = WORK_DIR / "data"
DATASET_NAME = os.environ.get("CYBEROGRE_DATASET", "")
if DATASET_NAME and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", DATASET_NAME):
    raise SystemExit("CYBEROGRE_DATASET must use lowercase letters, digits, hyphens, or underscores "
                     "and start with a letter or digit.")
if DATASET_NAME in {"raw", "cache"}:
    raise SystemExit("CYBEROGRE_DATASET names 'raw' and 'cache' are reserved.")
if DATASET_NAME == DEFAULT_NAME:
    DATASET_NAME = ""
DATA_DIR = DATA_ROOT / (DATASET_NAME or DEFAULT_NAME)
RAW_DATA_DIR = DATA_DIR / "raw"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VAL_FILE = DATA_DIR / "val.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"
PARTICIPANTS_FILE = DATA_DIR / "participants.json"
DATASET_MANIFEST = DATA_DIR / "manifest.json"

MODELFILE = RUN_MODELS_DIR / "Modelfile"
MERGE_MODES = ("chunked", "cpu", "cuda")

# --------------------------------------------------------------------------- #
# Dataset construction
# --------------------------------------------------------------------------- #
# Your own sender name as it appears in the chat export. Used by chat.py so the
# bot hands the turn back to you whenever it predicts that *you* would speak next.
USER_NAME = "Julian"

# How many previous messages the model sees as context for each prediction.
CONTEXT_MESSAGES = 20
# Messages further apart than this start a new "conversation" (context is not
# carried across). Only used if your parser provides timestamps.
SESSION_GAP_HOURS = 6
# Skip training targets that are shorter than this (e.g. "ok", reactions).
MIN_TARGET_CHARS = 1
# Senders whose messages are never used as training targets (they still appear
# as context). E.g. ["Me"] if the bot should never learn to imitate you.
EXCLUDED_TARGET_SENDERS: list[str] = []
VAL_FRACTION = 0.05
TEST_FRACTION = 0.05
VALIDATION_EXAMPLES = 512
SEED = 42

# --------------------------------------------------------------------------- #
# Finetuning (QLoRA)
# --------------------------------------------------------------------------- #
MAX_SEQ_LEN = 512             # tokens per sample; oldest context is dropped to fit
REPLY_RESERVE_TOKENS = 96     # leave the same reply space in training and chat
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16         # effective batch = BATCH_SIZE * GRAD_ACCUM_STEPS
FP16_INIT_SCALE = 1024        # conservative start for dynamic loss scaling on Turing
LEARNING_RATE = 2e-4
NUM_EPOCHS = 2
WARMUP_STEPS = 20
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LOGGING_STEPS = 10
EVAL_STEPS = 500              # evaluate and save at the same steps
EARLY_STOPPING_PATIENCE = 3  # consecutive evaluations without sufficient improvement
EARLY_STOPPING_MIN_DELTA = 0.001

# --------------------------------------------------------------------------- #
# Inference (chat.py)
# --------------------------------------------------------------------------- #
OLLAMA_HOST = "http://localhost:11434"
TEMPERATURE = 0.8
TOP_P = 0.9
NUM_CTX = 2048
# Max number of friend messages generated in a row before you get the turn back.
MAX_BOT_TURNS = 4
