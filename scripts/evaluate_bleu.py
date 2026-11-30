"""Évalue le modèle fon -> français sur le jeu de test complet (BLEU et chrF++ avec SacreBLEU).

Usage (depuis la racine du projet) :
    python scripts/evaluate_bleu.py                                  # beam 5, test_split.csv
    python scripts/evaluate_bleu.py --beam 1                         # décodage glouton
    python scripts/evaluate_bleu.py --csv autre.csv --limit 50       # autre fichier, 50 phrases
"""
import argparse
import csv
import os
import sys
import time
import unicodedata

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sacrebleu.metrics import BLEU, CHRF

from src.paths import RESULTS_DIR, SPLITS_DIR
from src.translate import Translator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(SPLITS_DIR / "test_split.csv"))
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=str(RESULTS_DIR / "hypotheses_fon2fr.csv"))
    args = p.parse_args()

    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["fon"].strip() and r["fr"].strip()]
    if args.limit:
        rows = rows[: args.limit]

    alpha = args.alpha if args.beam > 1 else 0.0
    tr = Translator()
    hyps, refs = [], []
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        hyps.append(tr.translate(row["fon"], "fon2fr", beam_size=args.beam, alpha=alpha))
        refs.append(unicodedata.normalize("NFC", row["fr"].strip()))
        if i % 50 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} phrases traduites ({time.time() - t0:.0f} s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fon", "reference", "hypothese"])
        for row, r, h in zip(rows, refs, hyps):
            w.writerow([row["fon"], r, h])

    bleu = BLEU()
    chrf = CHRF(word_order=2)  # chrF++
    b = bleu.corpus_score(hyps, [refs])
    c = chrf.corpus_score(hyps, [refs])
    print()
    print(f"Fichier   : {args.csv} ({len(rows)} phrases)")
    print(f"Décodage  : beam={args.beam}, alpha={alpha}")
    print(f"BLEU      : {b.score:.2f}   ({b})")
    print(f"chrF++    : {c.score:.2f}")
    print(f"Signature : {bleu.get_signature()}")
    print(f"Traductions enregistrées dans {args.out}")


if __name__ == "__main__":
    main()
