# Tache 6 - Entrainement et Sauvegarde

## Fichiers produits

- `notebooks/06_entrainement_bilstm_attention.ipynb` : entrainement du modele BiLSTM + Attention.
- `notebooks/05_entrainement_lstm.ipynb` : entrainement du modele LSTM simple (baseline).
- `scripts/train.py` : script Python d'entrainement (`python scripts/train.py`).
- `docs/figures/courbes_apprentissage.png` : courbes Train Loss, Val Loss et Val chrF (BiLSTM + Attention).
- `docs/figures/courbes_apprentissage_lstm.png` : courbes Train Loss, Val Loss et Val chrF (LSTM Baseline).
- `models/best.pt` : meilleur checkpoint BiLSTM + Attention (Epoch 30, Val chrF = 21.61).
- `models/last_checkpoint.pt` : dernier checkpoint BiLSTM + Attention (Epoch 30).
- `models/best_baseline.pt` : meilleur checkpoint LSTM Baseline (Epoch 22, Val chrF = 20.45).
- `models/last_baseline.pt` : dernier checkpoint LSTM Baseline (Epoch 30).

## Configuration et resultats

| Parametre / Metrique | BiLSTM + Attention (`models/best.pt`) | LSTM Baseline (`models/best_baseline.pt`) |
|---|---|---|
| Direction | `fon-fr` | `fon-fr` |
| `src_vocab` / `tgt_vocab` | 8000 / 4000 | 8000 / 4000 |
| `emb_dim` | 256 | 256 |
| `hid_dim` | 512 | 512 |
| `n_layers` | 2 | 1 |
| `dropout` | 0.1 | 0.3 |
| Optimiseur | Adam (`lr=1e-3`) | Adam (`lr=1e-3`) |
| Gradient clipping | `max_norm=1.0` | `max_norm=1.0` |
| Loss | `CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)` | `CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)` |
| Teacher forcing | Decroissance lineaire `1.0 -> 0.7` (30 epoques) | Decroissance lineaire `1.0 -> 0.7` (30 epoques) |
| Meilleur Val chrF | **21.61** (Epoch 30) | **20.45** (Epoch 22) |

## Contenu d'un fichier checkpoint (`.pt`)

Chaque checkpoint contient un dictionnaire Python avec les cles suivantes :
- `cfg` : dictionnaire des hyperparametres du modele
- `model` : poids du modele (`state_dict`)
- `optimizer` : etat de l'optimiseur Adam
- `epoch` : indice de l'epoque (0-indexe)
- `best_chrf` : meilleur score chrF atteint sur le jeu de validation
- `history` : dictionnaire `{"train_loss": [...], "val_loss": [...], "val_chrf": [...]}`

## Procedure de rechargement (Taches 7, 8 et 9)

### 1. Recharger le modele BiLSTM + Attention (`models/best.pt`)

```python
import json
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("models/BILSTM_with_Attention/model.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        src = "".join(cell["source"])
        if "if __name__" not in src:
            exec(src)

ckpt = torch.load("models/best.pt", map_location=device)
cfg = ckpt["cfg"]

model = Seq2Seq(cfg).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
```

### 2. Recharger le modele LSTM Baseline (`models/best_baseline.pt`)

```python
import torch
from models.lstm import Seq2SeqBaseline

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load("models/best_baseline.pt", map_location=device)
cfg = ckpt["cfg"]

model = Seq2SeqBaseline(cfg).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
```
