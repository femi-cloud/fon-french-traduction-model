# Inférence et décodage fon vers français (tâche 7)

Ce document décrit `src/translate.py` : la fonction de traduction utilisée par l'interface  et par l'évaluation. Elle charge le modèle BiLSTM avec attention de Ken, les tokenizers et le checkpoint, puis traduit avec un beam search.

## Emplacement des fichiers

Toutes les commandes se lancent depuis la racine du projet (`Hackathon/`).

```
src/translate.py              fonction translate() et beam search (livrable principal)
src/model.py                  Seq2Seq, Encoder, Decoder, Attention
src/paths.py                  chemins du projet
tests/test_beam.py            tests du beam search (pytest)
scripts/evaluate_bleu.py      BLEU et chrF++ sur le jeu de test complet
scripts/compare_decoding.py   comparaison décodage glouton et beam search
scripts/make_demo.py          génère un CSV de phrases de démonstration
scripts/check_overlap.py      vérifie les doublons exacts entre train et test
tokenizer/fon.model           tokenizer SentencePiece fon
tokenizer/fr.model            tokenizer SentencePiece français
models/best.pt                checkpoint {"cfg", "model", "epoch", "best_chrf"} (non versionné)
data/demo/demo_sentences.csv  20 phrases du jeu de test (colonnes fon, fr)
data/demo/demo_train.csv      20 phrases du jeu d'entraînement (diagnostic)
```

Les chemins des tokenizers et du checkpoint sont définis dans le dictionnaire `DIRECTIONS` en haut de `src/translate.py`. Pour les changer, il suffit de modifier ce dictionnaire.

## Utilisation

```python
from src.translate import translate

print(translate("Wǔ kú mi tàwùn.", "fon2fr"))
```

Signature convenue avec la chargée du front :

```python
def translate(text: str, direction: str = "fon2fr") -> str
```

- Seule la direction `"fon2fr"` est supportée. Le sens français vers fon n'est pas prévu.
- Une `ValueError` est levée si la direction est inconnue ou si le texte est vide. L'interface doit les attraper.
- Le modèle et les tokenizers sont chargés une seule fois, au premier appel, puis gardés en mémoire (classe `Translator`).
- Le texte est normalisé en Unicode NFC avant la tokenisation, comme le corpus nettoyé. Le fon contient beaucoup d'accents combinants, et un texte tapé dans l'interface peut être en NFD.
- La source est tronquée à 60 sous-mots, la limite utilisée à l'entraînement. Un texte long doit être découpé en phrases avant l'appel.

## Fonctionnement

1. Tokenisation de la source avec `fon.model`, suivie de `<eos>` comme dans `src/data.py` à l'entraînement (option `add_src_eos` de `Translator`). Mesuré sur le test (538 phrases) : sans `<eos>`, BLEU 3,45 / 3,32 (glouton / beam) ; avec, 3,42 / 3,27. L'écart est négligeable, mais l'ajout reproduit les conditions d'entraînement.
2. `model.encode(src, src_lens)` retourne `(enc_out, mask, state)`.
3. Beam search : à chaque pas, `model.decoder.step(token, state, enc_out, mask)` donne les logits de chaque hypothèse, convertis en log-probabilités. On garde les `beam_size` meilleures hypothèses non terminées, et on réordonne les états `(h, c)` sur la dimension 1 avec `index_select`.
4. Une hypothèse qui produit `<eos>` est mise de côté si elle fait partie des `beam_size` meilleurs candidats du pas.
5. Arrêt quand le meilleur résultat terminé bat le meilleur résultat encore en cours, ou à `max_len`.
6. Score final : log-probabilité divisée par la pénalité de longueur GNMT `((5 + longueur) / 6) ** alpha`.
7. Détokenisation avec `fr.model`.

Paramètres par défaut : `beam_size=5`, `alpha=0.6`, `max_len=120`. Le décodage glouton est le cas `beam_size=1, alpha=0.0`.

## Dépendances avec les autres rôles

| Rôle | Ce que `src/translate.py` utilise |
|---|---|
| (modèle) | `Seq2Seq(cfg)`, `model.encode(src, src_lens)`, `model.decoder.step(...)` |
| (tokenisation) | `fon.model` et `fr.model`, ids spéciaux pad=0, unk=1, bos=2, eos=3 lus dans les tokenizers |
| (entraînement) | `models/best.pt` au format `{"cfg", "model", "epoch", "best_chrf"}` |
| (interface) | Appelle `translate(text, "fon2fr")` |

## Tests

```
python -m pytest tests
```

- `test_beam_on_deterministic_model` : faux modèle déterministe, vérifie la logique du beam search (tailles de faisceau 1, 3 et 5).
- `test_beam_runs_on_real_model` : vrai `Seq2Seq` aux poids aléatoires, vérifie les formes de tenseurs et que `beam_size=1` donne la même sortie que `greedy_decode` de Ken.

Résultat : 2 tests passés.

## Comparaison glouton et beam search

```
python scripts/compare_decoding.py                            # échantillon de test (data/demo/demo_sentences.csv)
python scripts/compare_decoding.py data/demo/demo_train.csv   # diagnostic sur le train
```

`scripts/compare_decoding.py` affiche, pour chaque phrase, la référence et les sorties gloutonne/beam, puis calcule chrF++ et BLEU avec SacreBLEU. L'échantillon de test contient 20 phrases ; ces scores ne représentent pas l'ensemble du jeu de test. Pour le jeu de test complet (538 phrases), utiliser `scripts/evaluate_bleu.py` : BLEU 3,32 en beam 5 et 3,45 en glouton.

| Échantillon (20 phrases) | chrF++ glouton | chrF++ beam (5) | BLEU glouton | BLEU beam (5) |
|---|---:|---:|---:|---:|
| Test (jamais vu à l'entraînement) | 19,06 | 15,85 | 5,39 | 4,55 |
| Train (diagnostic) | 49,64 | 52,69 | non mesuré | non mesuré |

Vérification des doublons : 0 phrase fon du test sur 538 apparaît à l'identique dans le train (`scripts/check_overlap.py`). Les quasi-doublons n'ont pas été testés.

## Lecture des résultats

- Le pipeline complet fonctionne : chargement du checkpoint, tokenizers, décodage. Sur le train, le modèle restitue presque exactement les références, ce qui confirme que l'entraînement et l'inférence traitent la source de la même manière.
- Sur le test, les sorties sont du français fluide mais sans rapport avec la phrase fon. Le modèle a surappris le corpus d'entraînement et généralise mal.
- Le beam search aide quand le modèle est sûr de lui (train) et n'aide pas quand il improvise (test), puisqu'il choisit alors la phrase la plus probable en français sans lien avec la source. L'écart de 3 points sur 20 phrases reste fragile. Il ne permet pas de conclure que le beam search est mauvais, seulement que la qualité est limitée par le modèle.
- Un nouveau checkpoint se teste sans modifier le code : remplacer `models/best.pt` et relancer `scripts/compare_decoding.py` sur les deux CSV.

## Limites connues

- Une seule direction : fon vers français.
- Source limitée à 60 sous-mots. Un paragraphe doit être découpé en phrases avant la traduction.
- Une phrase à la fois, pas de traduction par lots.
- Sorties coupées possibles au-delà de `max_len` tokens générés.
- Qualité sur texte inconnu faible avec le checkpoint actuel (voir ci-dessus).