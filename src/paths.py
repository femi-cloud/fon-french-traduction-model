"""Chemins du projet, calculés depuis la racine du dépôt (indépendants du dossier courant)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "mafand"
CLEAN_DIR = DATA_DIR / "clean"
SPLITS_DIR = DATA_DIR / "splits"
DEMO_DIR = DATA_DIR / "demo"

TOKENIZER_DIR = ROOT / "tokenizer"
FON_SPM = TOKENIZER_DIR / "fon.model"
FR_SPM = TOKENIZER_DIR / "fr.model"

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
