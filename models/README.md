# Poids des modèles

Les checkpoints (`*.pt`) ne sont pas versionnés : ils dépassent la limite de 100 Mo de GitHub.

| Fichier | Modèle | Taille |
|---|---|---|
| `best.pt` | BiLSTM + attention, meilleur chrF sur le dev (utilisé par `src/translate.py` et `app.py`) | 247 Mo |
| `last_checkpoint.pt` | BiLSTM + attention, dernière époque | 247 Mo |
| `best_baseline.pt` | LSTM simple, meilleur chrF sur le dev | 99 Mo |
| `last_baseline.pt` | LSTM simple, dernière époque | 99 Mo |

Pour les obtenir : réentraîner avec `python scripts/train.py`, ou télécharger les poids publiés (lien à ajouter) et les placer dans ce dossier.
