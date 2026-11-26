"""Ajoute src/ au chemin d'import pour les tests (sans installation editable)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
