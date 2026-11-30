"""Compare décodage glouton et beam search sur un petit CSV (colonnes fon, fr).

Usage : python scripts/compare_decoding.py [data/demo/demo_sentences.csv]
"""
import csv
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sacrebleu.metrics import BLEU, CHRF

from src.paths import DEMO_DIR
from src.translate import Translator

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else str(DEMO_DIR / "demo_sentences.csv")


def main():
    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    tr = Translator()
    greedy_out, beam_out, refs = [], [], []

    for row in rows:
        g = tr.translate(row["fon"], "fon2fr", beam_size=1, alpha=0.0)
        b = tr.translate(row["fon"], "fon2fr", beam_size=5, alpha=0.6)
        greedy_out.append(g)
        beam_out.append(b)
        refs.append(row["fr"])
        print(f"FON    : {row['fon']}")
        print(f"REF    : {row['fr']}")
        print(f"GREEDY : {g}")
        print(f"BEAM   : {b}")
        print("-" * 60)

    chrf = CHRF(word_order=2)  # chrF++
    bleu = BLEU()
    print(f"chrF++ greedy: {chrf.corpus_score(greedy_out, [refs]).score:.2f}")
    print(f"chrF++ beam  : {chrf.corpus_score(beam_out, [refs]).score:.2f}")
    print(f"BLEU greedy  : {bleu.corpus_score(greedy_out, [refs]).score:.2f}")
    print(f"BLEU beam    : {bleu.corpus_score(beam_out, [refs]).score:.2f}")


if __name__ == "__main__":
    main()