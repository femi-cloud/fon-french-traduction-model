# Traduction automatique fon -> français
# Traduction automatique fon -> français

Projet de hackathon en traitement automatique du langage naturel : un modèle de traduction du **fon** (langue parlée principalement au Bénin) vers le **français**, avec une interface web Gradio.

Deux approches sont comparées : un **Seq2Seq BiLSTM avec attention** entraîné de zéro sur le corpus MAFAND (fr-fon), et **NLLB-200** (600M, distillé) affiné sur ce même corpus. L'interface et `src/translate.py` utilisent NLLB par défaut, le BiLSTM reste disponible.

## Résultats

Évaluation sur le **test officiel MAFAND** (1 579 phrases, `data/clean/test_clean.csv`), avec SacreBLEU 2.6 (`nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp`). Aucune phrase du test n'est utilisée à l'entraînement.

| Modèle | Données d'entraînement | Décodage | BLEU | chrF++ |
|---|---|---|---:|---:|
| BiLSTM + attention (de zéro) | train MAFAND (2 634) | glouton | 0,69 | 15,43 |
| BiLSTM + attention (de zéro) | train MAFAND (2 634) | beam 5, alpha 0,6 | 0,43 | 12,20 |
| NLLB-200 600M, sans affinage | — | beam 4 | 6,17 | 24,33 |
| NLLB-200 600M, affiné (notebook 08) | train MAFAND (2 634) | beam 4 | 9,26 | 29,38 |
| **NLLB-200 600M, affiné (notebook 09)** | MAFAND + FFR Daily Dialogues (33 915) | beam 4 | **10,87** | **31,18** |

Avec si peu de données, le BiLSTM apprend le corpus par cœur et produit du français fluide mais sans rapport avec la source. NLLB, déjà pré-entraîné sur le fon, part de bien plus haut, et un premier affinage sur le seul train MAFAND ajoute environ 3 points de BLEU et 5 de chrF++ ([notebooks/08_entrainement_kaggle.ipynb](notebooks/08_entrainement_kaggle.ipynb)).

Le modèle livré ([notebooks/09_nllb_donnees_etendues.ipynb](notebooks/09_nllb_donnees_etendues.ipynb)) gagne encore 1,6 BLEU et 1,8 chrF++ avec plus de données : le train MAFAND répété 3 fois, 827 phrases du dev MAFAND (400 autres sont gardées pour la sélection du modèle) et 23 532 paires de FFR Daily Dialogues, après retrait de tout ce qui figure dans le test ou le dev de sélection. Trois époques, environ 1 h 20 sur un GPU T4.

> Le tokenizer NLLB ne connaît pas la ponctuation typographique de MAFAND (’ « » “ ” en français, ‚ en fon) et la transforme en `<unk>`. Le notebook 09 la convertit en ASCII avant l'entraînement, et `src/translate.py` fait de même en entrée puis remet l'apostrophe et les guillemets français en sortie.

> Une première version du projet reportait un BLEU de 3,45 pour le BiLSTM. Il était mesuré sur un découpage refait (`data/splits/`, 80/10/10 des trois fichiers MAFAND réunis) dans lequel des phrases du test officiel se retrouvaient dans le train. Ce chiffre était donc optimiste et n'est pas comparable aux résultats publiés.

## Installation

```bash
git clone <url-du-depot>
cd <dossier>
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### Poids du modèle

Les poids ne sont pas dans le dépôt (au-delà de la limite de GitHub). Le modèle NLLB affiné (1,2 Go, float16) est publié sur Hugging Face : [Fysna/nllb-fon-fr](https://huggingface.co/Fysna/nllb-fon-fr). Téléchargez-le dans `models/nllb-fon-fr/final/` :

```bash
pip install -U huggingface_hub
hf download Fysna/nllb-fon-fr --local-dir models/nllb-fon-fr/final
```

Si besoin, placez aussi le BiLSTM `best.pt` dans `models/` : voir [models/README.md](models/README.md).

Le moteur est choisi automatiquement : NLLB s'il est présent, sinon le BiLSTM. Pour forcer l'un ou l'autre, définissez `FON_MT_BACKEND=nllb` ou `FON_MT_BACKEND=bilstm`.

## Utilisation

Toutes les commandes se lancent depuis la racine du dépôt.

```bash
python app.py                                       # interface web Gradio
python scripts/evaluate_bleu.py --backend nllb      # NLLB : BLEU et chrF++ sur le test officiel
python scripts/evaluate_bleu.py --backend bilstm    # BiLSTM (--beam 1 pour le glouton)
python scripts/compare_decoding.py                  # BiLSTM : glouton vs beam sur 20 phrases
python scripts/train.py                             # réentraîner le BiLSTM + attention
python -m pytest tests                         # tests du beam search
```

En Python :

```python
from src.translate import translate, translate_batch

print(translate("Wǔ kú mi tàwùn."))                        # Merci beaucoup.
print(translate_batch(["Wǔ kú mi tàwùn.", "Un ɖu nǔ."]))  # plusieurs phrases en un lot
print(translate("Wǔ kú mi tàwùn.", backend="bilstm"))      # forcer le BiLSTM
```

## Structure du dépôt

```
app.py                  interface Gradio
src/
  model.py              Seq2Seq BiLSTM + attention (Encoder, Attention, Decoder)
  baseline_lstm.py      LSTM simple sans attention (modèle de référence)
  data.py               Dataset et DataLoader (tri par longueur, padding)
  tokeniser.py          surcouche des tokenizers SentencePiece
  translate.py          NLLB et BiLSTM : chargement, beam search, translate() / translate_batch()
  paths.py              chemins du projet
scripts/
  train.py              entraînement
  evaluate_bleu.py      évaluation BLEU / chrF++ sur le jeu de test
  compare_decoding.py   comparaison glouton / beam search
  check_overlap.py      doublons exacts entre train et test
  make_demo.py          génération des phrases de démonstration
tests/                  tests pytest
notebooks/              notebooks de travail, dans l'ordre du pipeline (00 à 09 ; 07-09 : affinage de NLLB)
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
6. **NLLB-200** : affinage de `facebook/nllb-200-distilled-600M` (Adafactor, lr 1e-4, label smoothing 0,1, sélection sur le chrF du dev), d'abord sur le train MAFAND seul ([notebook 08](notebooks/08_entrainement_kaggle.ipynb)), puis sur MAFAND + FFR Daily Dialogues ([notebook 09](notebooks/09_nllb_donnees_etendues.ipynb)) ; la ponctuation typographique est convertie en ASCII avant tokenisation, car le tokenizer NLLB la change en `<unk>`.
7. **Interface** : application Gradio qui découpe le texte en phrases et les traduit en un lot.

## Limites

- Une seule direction : fon vers français.
- Phrases limitées à 128 tokens avec NLLB (60 sous-mots avec le BiLSTM).
- NLLB demande environ 2,5 Go de mémoire, et une phrase prend quelques secondes sur CPU.
- Qualité encore limitée : les traductions gardent souvent le thème mais pas le sens exact (voir Résultats).

## Données et licence

Le corpus provient de [MAFAND-MT](https://github.com/masakhane-io/lafand-mt) (Adelani et al., 2022, *A Few Thousand Translations Go a Long Way!*, NAACL). Les données restent soumises à la licence de leurs auteurs.

Le modèle NLLB final utilise aussi [FFR Daily Dialogues](https://zenodo.org/records/4432712) (Dossou et Emezue, *FFR v1.1: Fon-French Neural Machine Translation*, licence CC BY 4.0), téléchargé par le notebook 09.

