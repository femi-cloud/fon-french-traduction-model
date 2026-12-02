# Poids des modèles

Les poids ne sont pas versionnés : ils dépassent la limite de 100 Mo de GitHub.

| Emplacement | Modèle | Taille |
|---|---|---|
| `nllb-fon-fr/final/` | **NLLB-200 600M affiné** sur MAFAND + FFR Daily Dialogues, fon -> français, float16 (modèle par défaut de `src/translate.py` et `app.py`) | 1,2 Go |
| `best.pt` | BiLSTM + attention, meilleur chrF sur le dev | 247 Mo |
| `last_checkpoint.pt` | BiLSTM + attention, dernière époque | 247 Mo |
| `best_baseline.pt` | LSTM simple, meilleur chrF sur le dev | 99 Mo |
| `last_baseline.pt` | LSTM simple, dernière époque | 99 Mo |

`src/translate.py` utilise NLLB si `nllb-fon-fr/final/config.json` (ou `nllb-fon-fr/config.json`) existe, sinon le BiLSTM. Pour forcer l'un ou l'autre : variable d'environnement `FON_MT_BACKEND=nllb` ou `FON_MT_BACKEND=bilstm`.

Pour obtenir les poids :
- **NLLB** : relancer `notebooks/09_nllb_donnees_etendues.ipynb` sur Kaggle (environ 1 h 20 sur un GPU T4) et télécharger `nllb-fon-fr/final/` depuis l'onglet Output, ou télécharger les poids publiés sur Hugging Face : [Fysna/nllb-fon-fr](https://huggingface.co/Fysna/nllb-fon-fr) (`hf download Fysna/nllb-fon-fr --local-dir models/nllb-fon-fr/final`).
- **BiLSTM** : réentraîner avec `python scripts/train.py`.
