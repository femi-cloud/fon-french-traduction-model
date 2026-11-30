# Traduction automatique fon -> français

Projet de hackathon en traitement automatique du langage naturel : un modèle de traduction du **fon** (langue parlée principalement au Bénin) vers le **français**, avec une interface web Gradio.

Le modèle actuel est un **Seq2Seq BiLSTM avec attention**, entraîné de zéro sur le corpus MAFAND (fr-fon). Une version affinée de NLLB-200 est en préparation.

## Résultats

Évaluation sur le jeu de test (538 phrases, `data/splits/test_split.csv`), avec SacreBLEU 2.6 (`nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp`) :

| Modèle | Décodage | BLEU | chrF++ |
|---|---|---:|---:|
| BiLSTM + attention | glouton | 3,45 | 17,30 |
| BiLSTM + attention | beam 5, alpha 0,6 | 3,32 | 15,62 |

Ces scores sont faibles. Avec environ 4 300 paires d'entraînement, le modèle apprend le corpus par cœur (chrF++ d'environ 50 sur le train) mais généralise mal : sur des phrases inconnues, il produit du français fluide sans rapport avec la source.

> Le découpage `data/splits/` a été refait (80/10/10) à partir des trois fichiers MAFAND réunis. Ces scores ne sont donc **pas comparables** aux résultats publiés sur le test officiel de MAFAND.

## Installation

```bash
git clone <url-du-depot>
cd <dossier>
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### Poids du modèle

Les checkpoints ne sont pas dans le dépôt (247 Mo, au-delà de la limite de GitHub). Placez `best.pt` dans `models/` : voir [models/README.md](models/README.md).

## Utilisation

Toutes les commandes se lancent depuis la racine du dépôt.

```bash
python app.py                                  # interface web Gradio
python scripts/evaluate_bleu.py                # BLEU et chrF++ sur le test complet
python scripts/evaluate_bleu.py --beam 1       # même chose en décodage glouton
python scripts/compare_decoding.py             # glouton vs beam sur 20 phrases
python scripts/train.py                        # réentraîner le BiLSTM + attention
python -m pytest tests                         # tests du beam search
```

En Python :

```python
from src.translate import translate

print(translate("Wǔ kú mi tàwùn.", "fon2fr"))
```

## Structure du dépôt

```
app.py                  interface Gradio
src/
  model.py              Seq2Seq BiLSTM + attention (Encoder, Attention, Decoder)
  baseline_lstm.py      LSTM simple sans attention (modèle de référence)
  data.py               Dataset et DataLoader (tri par longueur, padding)
  tokeniser.py          surcouche des tokenizers SentencePiece
  translate.py          chargement du modèle, beam search, translate()
  paths.py              chemins du projet
scripts/
  train.py              entraînement
  evaluate_bleu.py      évaluation BLEU / chrF++ sur le jeu de test
  compare_decoding.py   comparaison glouton / beam search
  check_overlap.py      doublons exacts entre train et test
  make_demo.py          génération des phrases de démonstration
tests/                  tests pytest
notebooks/              notebooks de travail, dans l'ordre du pipeline (00 à 06)
data/
  raw/mafand/           corpus MAFAND fr-fon d'origine (train, dev, test)
  clean/                corpus nettoyé (normalisation Unicode NFC, doublons retirés)
  splits/               nouveau découpage 80/10/10 utilisé pour l'entraînement
  tokenizer_corpus/     textes ayant servi à entraîner les tokenizers
  demo/                 petits échantillons pour la démonstration
tokenizer/              modèles SentencePiece fon (8 000 sous-mots) et français (4 000)
models/                 checkpoints (non versionnés)
docs/                   rapports : analyse des données, modèle, entraînement, inférence
```

Les notebooks retracent le travail de chaque étape. Ils ont été écrits avant la réorganisation du dépôt et certains chemins qu'ils contiennent peuvent être à adapter. Les scripts de `scripts/` sont la version reproductible.

## Pipeline

1. **Données** : téléchargement de MAFAND fr-fon, audit et nettoyage ([docs/rapport_analyse_dataset.md](docs/rapport_analyse_dataset.md), [docs/preparation_donnees.md](docs/preparation_donnees.md)).
2. **Tokenisation** : SentencePiece séparé pour le fon et le français, puis découpage 80/10/10.
3. **Modèle** : encodeur BiLSTM à 2 couches, attention, décodeur LSTM ([docs/modele.md](docs/modele.md)).
4. **Entraînement** : Adam, label smoothing 0,1, teacher forcing décroissant, sélection du meilleur checkpoint sur le chrF du dev ([docs/entrainement.md](docs/entrainement.md)).
5. **Inférence** : beam search avec pénalité de longueur GNMT ([docs/inference.md](docs/inference.md)).
6. **Interface** : application Gradio qui découpe le texte en phrases et les traduit une à une.

## Limites

- Une seule direction : fon vers français.
- Source limitée à 60 sous-mots par phrase.
- Qualité faible sur du texte inconnu (voir Résultats).

## Données et licence

Le corpus provient de [MAFAND-MT](https://github.com/masakhane-io/lafand-mt) (Adelani et al., 2022, *A Few Thousand Translations Go a Long Way!*, NAACL). Les données restent soumises à la licence de leurs auteurs.

## Équipe

| Étape | Membre |
|---|---|
| Chargement des données | Forlène |
| Nettoyage et prétraitement | Canisius |
| Tokenisation et découpage | Félicité |
| Modèle BiLSTM + attention | Ken |
| Entraînement | à compléter |
| Inférence et décodage | à compléter |
| Interface | à compléter |
