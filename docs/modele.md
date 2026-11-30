# Modèle de traduction fon → français (BiLSTM + attention)

Modèle seq2seq : encodeur BiLSTM, décodeur LSTM avec attention (Luong, forme « general »). Aucun Transformer.

## Structure

```
src/model.py        Encoder, Attention, Decoder, Seq2Seq, make_mask
src/config.py       build_cfg, check_batch
src/viz.py          plot_attention
tests/test_model.py tests sur données factices
```

## Configuration (`cfg`)

Le modèle est entièrement défini par un dictionnaire `cfg`. Ne jamais écrire ces valeurs en dur dans le code.

| Clé | Rôle |
|---|---|
| `src_vocab`, `tgt_vocab` | Tailles des vocabulaires fon et français (issues de SentencePiece) |
| `pad_id`, `bos_id`, `eos_id` | Ids spéciaux, identiques pour le fon et le français (convention : 0, 2, 3) |
| `emb_dim` | Dimension des embeddings |
| `hid_dim` | Dimension cachée du LSTM (sorties de l'encodeur : `2 * hid_dim`) |
| `n_layers` | Nombre de couches LSTM (encodeur et décodeur) |
| `dropout` | Taux de dropout |
| `tie_weights` | Optionnel : partage embedding et couche de sortie du décodeur (impose `emb_dim == hid_dim`) |

Création depuis les tokenizers :

```python
from src.config import build_cfg
from src.model import Seq2Seq

cfg = build_cfg("tokenizer/fon.model", "tokenizer/fr.model", hid_dim=256, dropout=0.3)
model = Seq2Seq(cfg)
```

`build_cfg` lit les tailles de vocabulaire et les ids spéciaux dans les fichiers `.model`, et s'arrête si les ids diffèrent entre les deux tokenizers ou si le pad est désactivé. Les arguments passés en plus (`hid_dim=...`) remplacent les valeurs par défaut.

## Rôle des classes et fonctions

**`make_mask(src, pad_id)`** : masque booléen `(batch, n)`, `True` pour un vrai token, `False` pour le padding.

**`Encoder`** : embedding, dropout, BiLSTM. Le padding est ignoré grâce à `pack_padded_sequence`. Retourne les sorties `(batch, n, 2*hid_dim)` et les états finaux `(h, c)` de forme `(n_layers*2, batch, hid_dim)`.

**`Attention`** : à chaque pas, calcule un poids par mot source (produit scalaire avec une matrice apprise, masque sur le padding, softmax) et le vecteur de contexte. Retourne `(contexte, poids)`.

**`Decoder`** :
- `init_state(h, c)` : fusionne les directions avant et arrière de l'encodeur et projette vers `hid_dim` pour initialiser le décodeur.
- `step(token, state, enc_out, mask)` : un pas de décodage. Retourne `(logits, nouvel_état, poids_attention)`.

**`Seq2Seq`** :
- `encode(src, src_lens)` : retourne `(enc_out, mask, state)`.
- `forward(src, src_lens, tgt, teacher_forcing_ratio=1.0)` : entraînement avec teacher forcing.
- `greedy_decode(src, src_lens, max_len=50, return_attn=False)` : traduction gloutonne, avec les poids d'attention si demandé.

**`check_batch(src, src_lens, tgt, cfg)`** : vérifie un batch (début par `<s>`, ids dans le vocabulaire, longueurs cohérentes). À appeler sur le premier batch réel.

**`plot_attention(weights, src_tokens, tgt_tokens, path)`** : heatmap de l'attention (lignes : mots générés, colonnes : mots source).

## Format des données

| Tenseur | Forme | Contenu |
|---|---|---|
| `src` | `(batch, n)` | ids fon (`long`), complétés par `pad_id`. `<s>` et `</s>` non requis |
| `src_lens` | `(batch,)` | longueur réelle de chaque phrase, hors padding, tous ≥ 1 |
| `tgt` | `(batch, T)` | ids français, **commence par `<s>`, finit par `</s>`**, puis padding |

Sortie de `forward` : `(batch, T-1, tgt_vocab)`, qui prédit `tgt[:, 1:]`.

## Instructions par rôle

### Tokenisation
- Entraîner les deux modèles SentencePiece avec les mêmes ids : `pad_id=0, unk_id=1, bos_id=2, eos_id=3`. Le pad est désactivé par défaut dans SentencePiece, il faut l'activer explicitement.
- Vérifier : `sp.pad_id(), sp.unk_id(), sp.bos_id(), sp.eos_id()` doivent donner `0 1 2 3` pour les deux fichiers.

### Pipeline de données
- Produire `src`, `src_lens`, `tgt` selon le format ci-dessus. Côté français : `sp.encode(texte, add_bos=True, add_eos=True)`.
- Limiter la longueur (environ 50 à 60 sous-mots) pour garder l'entraînement rapide.
- Appeler `check_batch` sur le premier batch.

### Entraînement et sauvegarde
- Appeler `out = model(src, src_lens, tgt, teacher_forcing_ratio)`, avec un ratio qui peut décroître au fil des époques.
- Calcul de la perte :

```python
crit = nn.CrossEntropyLoss(ignore_index=cfg["pad_id"], label_smoothing=0.1)
loss = crit(out.reshape(-1, out.size(-1)), tgt[:, 1:].reshape(-1))
```

- Utiliser `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` avant `opt.step()`.
- Sauvegarder la configuration avec les poids :

```python
torch.save({"cfg": cfg, "model": model.state_dict(),
            "epoch": ep, "best_chrf": best}, "models/best.pt")
```

- Recharger sans ré-entraîner :

```python
ckpt = torch.load("models/best.pt", map_location=device)
model = Seq2Seq(ckpt["cfg"]).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
```

- Penser à `model.to(device)` et `.to(device)` sur `src` et `tgt` (`src_lens` peut rester sur CPU).

### Inférence et beam search
- Appeler `model.eval()` et utiliser `torch.no_grad()`.
- Pour le beam search : `enc_out, mask, state = model.encode(src, src_lens)`, puis répéter `model.decoder.step(token, state, enc_out, mask)`.
- Les états `(h, c)` ont la forme `(n_layers, batch, hid_dim)` : la dimension du batch est la dimension 1. Pour dupliquer ou réordonner les hypothèses, agir sur `enc_out` et `mask` (dimension 0) et sur `h`, `c` (dimension 1, par exemple avec `index_select`).
- Exemple de traduction simple (gloutonne) :

```python
ids = sp_fon.encode(texte)[:60]
src = torch.tensor([ids], device=device)
lens = torch.tensor([len(ids)])
pred = model.greedy_decode(src, lens, max_len=60)[0].tolist()
if cfg["eos_id"] in pred:
    pred = pred[:pred.index(cfg["eos_id"])]
traduction = sp_fr.decode(pred)
```

- Charger le modèle et les tokenizers une seule fois, pas à chaque traduction.

### Évaluation
- Utiliser `greedy_decode` comme point de départ, puis le beam search pour les scores finaux.
- Mesurer avec chrF++ et BLEU (SacreBLEU) sur le jeu de test, en comparant les deux modèles.
- Les poids d'attention (`return_attn=True`) peuvent servir à illustrer des erreurs dans le rapport.

### Interface
- Utiliser la fonction de traduction fournie par le rôle inférence. En attendant, une fonction factice avec la même signature suffit.
- Charger le modèle une seule fois au démarrage de l'application.

## Visualiser l'attention

```python
from src.viz import plot_attention
pred, attn = model.greedy_decode(src, lens, max_len=15, return_attn=True)
p = pred[0].tolist()
T = p.index(cfg["eos_id"]) + 1 if cfg["eos_id"] in p else len(p)
w = attn[0, :T, :lens[0]].cpu().numpy()
plot_attention(w, [str(x) for x in src[0, :lens[0]].tolist()],
               [str(x) for x in p[:T]], "attention.png")
```

## Tests

> Note : `tests/test_model.py` et `src/viz.py` ne font pas partie du dépôt actuel. Les tests disponibles sont dans `tests/test_beam.py`.

Le script vérifiait : perte initiale proche de ln(V), gradients sur tous les paramètres, surapprentissage de 20 phrases factices (perte proche de 0), décodage exact, invariance au padding. Il utilise des données factices et son propre `cfg`, sans dépendre des tokenizers.

## Statut et limites

- Les tests sur données factices passent.
- Non encore validé : entraînement sur le corpus réel fon-français, exécution sur GPU, beam search.
- Avec un corpus de quelques dizaines de milliers de paires, les scores seront modestes : à documenter honnêtement dans les résultats.