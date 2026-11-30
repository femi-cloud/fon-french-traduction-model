# Rapport d'analyse et de préparation du dataset français--Fon (MAFAND)

## 1. Objectif

L'objectif de cette étape est de préparer un corpus parallèle
français--Fon exploitable pour entraîner et évaluer un modèle de
traduction automatique **du français vers le Fon**.

Le travail réalisé porte sur le chargement des fichiers, l'inspection de
leur structure, l'extraction des phrases dans deux colonnes distinctes,
l'audit de qualité et l'exportation d'une version nettoyée.

## 2. Source et organisation des données

Les données proviennent des fichiers JSON du corpus MAFAND, dans la
paire de langues `fr-fon`.

Trois partitions sont utilisées :

  Partition      Fichier source     Nombre de lignes observé
  -------------- ---------------- --------------------------
  Entraînement   `train.json`                          2 637
  Validation     `dev.json`                            1 227
  Test           `test.json`                           1 579
  **Total**                                        **5 443**

Ces nombres correspondent aux dimensions observées lors du chargement
des fichiers dans le notebook.

### Structure des fichiers d'origine

Chaque ligne contient un champ `translation`. Ce champ est un
dictionnaire qui contient les deux textes associés :

``` json
{
  "translation": {
    "fr": "Phrase en français",
    "fon": "Phrase correspondante en Fon"
  }
}
```

-   `fr` : phrase source en français.
-   `fon` : traduction correspondante en Fon.

Les fichiers bruts ont donc initialement une seule colonne
(`translation`), dont chaque cellule contient un dictionnaire. Ils ne
sont pas encore directement organisés sous la forme de deux colonnes
textuelles.

## 3. Extraction et organisation

Le contenu du champ `translation` a été extrait afin d'obtenir, pour
chaque partition, un tableau à deux colonnes :

  fr                           fon
  ---------------------------- ------------------------------
  Phrase en français           Phrase correspondante en Fon
  Une autre phrase française   Sa traduction en Fon

Cette organisation permet de manipuler directement les paires de phrases
avec Pandas et de les transmettre plus facilement aux étapes suivantes
du projet.

Les trois partitions restent séparées : - **train** : données destinées
à l'apprentissage du modèle ; - **validation** : données utilisées pour
suivre les performances pendant le développement et comparer les
configurations ; - **test** : données réservées à l'évaluation finale.

## 4. Analyse de qualité effectuée

L'inspection du dataset a porté sur les éléments suivants :

-   **Structure et types de données :** vérification des colonnes et de
    la structure des enregistrements.
-   **Valeurs manquantes :** recherche de champs français ou Fon
    absents.
-   **Textes vides :** repérage des chaînes ne contenant que des espaces
    ou aucun contenu.
-   **Doublons :** vérification des paires français--Fon répétées.
-   **Longueur des phrases :** observation du nombre de mots et de
    caractères afin de repérer d'éventuelles valeurs atypiques.
-   **Histogrammes :** visualisation de la distribution des longueurs.
-   **Unicode :** inspection de la représentation des caractères,
    particulièrement importante pour les signes diacritiques du Fon.
-   **Espaces et caractères :** vérification des espaces superflus et
    des caractères inhabituels.
-   **Rapport de longueur :** comparaison indicative de la longueur des
    phrases françaises et Fon.
-   **Chevauchement entre partitions :** vérification éventuelle de la
    présence de paires communes entre les ensembles.

Ces contrôles servent à repérer les problèmes potentiels. Une phrase
longue ou une différence importante de longueur entre les deux langues
ne signifie pas automatiquement que la traduction est incorrecte : ces
cas doivent être examinés avant toute suppression.

## 5. Nettoyage final appliqué avant exportation

Le nettoyage final est volontairement conservateur afin de ne pas
dégrader les textes en Fon.

Les opérations appliquées sont :

1.  Normalisation Unicode en **NFC**, pour harmoniser les
    représentations équivalentes des caractères.
2.  Suppression des espaces au début et à la fin des textes.
3.  Réduction des suites d'espaces à un seul espace.
4.  Suppression des lignes dont le texte français ou Fon est absent,
    invalide ou vide.
5.  Suppression des doublons exacts de paires `(fr, fon)` à l'intérieur
    de chaque partition.

### Éléments volontairement conservés

-   Les accents et signes diacritiques du Fon.
-   La ponctuation et les guillemets.
-   Les chiffres présents dans les phrases.
-   Les différences de longueur entre les deux langues.

Aucune suppression automatique n'est effectuée sur la base de la
longueur d'une phrase ou de son rapport de longueur. Les éventuels
préfixes numériques dans les textes ne sont pas retirés sans
vérification de leur signification.

**Remarque :** les doublons sont supprimés séparément dans chaque
partition. Cette opération ne garantit pas l'absence de chevauchement
entre train, validation et test. Ce point doit être pris en compte lors
de l'évaluation du modèle.

## 6. Fichiers exportés

Les données nettoyées sont exportées dans le dossier `data/processed/`.

  Fichier               Contenu
  --------------------- ------------------------------------------
  `train_clean.csv`     Paires français--Fon pour l'entraînement
  `dev_clean.csv`       Paires français--Fon pour la validation
  `test_clean.csv`      Paires français--Fon pour le test
  `train_clean.jsonl`   Même partition au format JSONL
  `dev_clean.jsonl`     Même partition au format JSONL
  `test_clean.jsonl`    Même partition au format JSONL

Chaque fichier contient les champs `fr` et `fon`.

-   **CSV** : pratique pour consulter les données, utiliser Pandas ou
    partager le dataset.
-   **JSONL** : pratique pour charger les exemples ligne par ligne dans
    un pipeline de traitement.

Les fichiers CSV sont enregistrés en UTF-8 avec BOM (`utf-8-sig`) pour
faciliter leur ouverture dans certains tableurs. Les fichiers JSONL
conservent les caractères Unicode sans les convertir en séquences
échappées.

Les nombres exacts de lignes après nettoyage sont affichés par le
notebook lors de l'exécution de la cellule de nettoyage. Ils ne sont pas
fixés dans ce rapport, car ils dépendent des résultats réels de cette
opération.

## 7. Comment utiliser les données pour la suite du projet

Pour entraîner un modèle de traduction français vers Fon, chaque exemple
doit être lu comme une paire :

-   **Entrée du modèle :** texte de la colonne `fr`.
-   **Texte cible attendu :** texte de la colonne `fon`.

Le modèle apprend à associer une phrase française à sa traduction en
Fon.

Répartition recommandée des fichiers :

1.  Utiliser `train_clean.csv` pour l'apprentissage.
2.  Utiliser `dev_clean.csv` pour suivre les performances et ajuster les
    choix de développement.
3.  Garder `test_clean.csv` de côté jusqu'à l'évaluation finale, afin
    d'obtenir une mesure aussi indépendante que possible.

Avant l'entraînement, l'équipe devra choisir et documenter la méthode de
tokenisation et la représentation des caractères du Fon. Il faudra
notamment vérifier que cette méthode préserve correctement les
diacritiques.

## 8. Conclusion

Les fichiers JSON d'origine ont été chargés et leur structure imbriquée
a été transformée en paires de textes français--Fon organisées en deux
colonnes. Une analyse de qualité a été menée, puis un nettoyage
conservateur et un export dans deux formats ont été préparés.

Le résultat constitue une base de données parallèle organisée pour
poursuivre le projet de traduction automatique. La qualité linguistique
de chaque paire n'est toutefois pas certifiée par le seul nettoyage
automatique : les exemples suspects et les éventuels chevauchements
entre partitions peuvent nécessiter une vérification supplémentaire.
