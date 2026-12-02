"""Évalue un modèle fon -> français sur un jeu de test complet (BLEU et chrF++ avec SacreBLEU).

Usage (depuis la racine du projet) :
    python scripts/evaluate_bleu.py --backend nllb                   # NLLB affiné, beam 4, test officiel MAFAND
    python scripts/evaluate_bleu.py --backend bilstm                 # BiLSTM, beam 5, test_split.csv
    python scripts/evaluate_bleu.py --beam 1                         # décodage glouton
    python scripts/evaluate_bleu.py --csv autre.csv --limit 50       # autre fichier, 50 phrases
    python scripts/evaluate_bleu.py --csv data/clean/test_clean.csv         --ckpt models/official/best.pt --tokenizer-dir tokenizer/official   # découpage officiel
"""
import argparse
import csv
import os
import sys
import time
import unicodedata

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sacrebleu.metrics import BLEU, CHRF

from src.paths import CLEAN_DIR, RESULTS_DIR, SPLITS_DIR
from src.translate import NLLBTranslator, Translator, default_backend

# Jeu de test par défaut de chaque modèle : models/best.pt (BiLSTM) a été entraîné sur le découpage
# data/splits/, qui contient des phrases du test officiel ; NLLB n'a vu que le train officiel.
DEFAULT_CSV = {"nllb": CLEAN_DIR / "test_clean.csv", "bilstm": SPLITS_DIR / "test_split.csv"}
DEFAULT_BEAM = {"nllb": 4, "bilstm": 5}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["nllb", "bilstm"], default=None,
                   help="modèle à évaluer (défaut : NLLB s'il est présent dans models/, sinon BiLSTM)")
    p.add_argument("--csv", default=None, help="défaut : test officiel pour NLLB, test_split.csv pour le BiLSTM")
    p.add_argument("--beam", type=int, default=None, help="défaut : 4 pour NLLB, 5 pour le BiLSTM")
    p.add_argument("--alpha", type=float, default=0.6)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=None, help="défaut : results/hypotheses_<backend>.csv")
    p.add_argument("--ckpt", default=None, help="BiLSTM : checkpoint (défaut models/best.pt) ; NLLB : dossier du modèle")
    p.add_argument("--tokenizer-dir", default=None, help="dossier contenant fon.model et fr.model (défaut : tokenizer/)")
    p.add_argument("--no-src-eos", action="store_true", help="n'ajoute pas <eos> en fin de source (ancien comportement)")
    args = p.parse_args()
    backend = args.backend or default_backend()
    args.csv = args.csv or str(DEFAULT_CSV[backend])
    args.beam = args.beam or DEFAULT_BEAM[backend]
    args.out = args.out or str(RESULTS_DIR / f"hypotheses_{backend}.csv")

    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["fon"].strip() and r["fr"].strip()]
    if args.limit:
        rows = rows[: args.limit]

    alpha = args.alpha if args.beam > 1 else 0.0
    refs = [unicodedata.normalize("NFC", row["fr"].strip()) for row in rows]
    hyps = []
    t0 = time.time()
    if backend == "nllb":
        tr = NLLBTranslator(model_dir=args.ckpt, num_beams=args.beam)
        step = 64
        for i in range(0, len(rows), step):
            hyps.extend(tr.translate_batch([r["fon"] for r in rows[i:i + step]], "fon2fr"))
            print(f"{len(hyps)}/{len(rows)} phrases traduites ({time.time() - t0:.0f} s)", flush=True)
    else:
        tr = Translator(ckpt=args.ckpt, tokenizer_dir=args.tokenizer_dir, add_src_eos=not args.no_src_eos)
        for i, row in enumerate(rows, 1):
            hyps.append(tr.translate(row["fon"], "fon2fr", beam_size=args.beam, alpha=alpha))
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
    if backend == "nllb":
        print(f"Modèle    : NLLB affiné ({tr.model_dir})")
        print(f"Décodage  : beam={args.beam}")
    else:
        print(f"Modèle    : BiLSTM {args.ckpt or 'models/best.pt'} | tokenizers : {args.tokenizer_dir or 'tokenizer/'}")
        print(f"Décodage  : beam={args.beam}, alpha={alpha}, eos source={not args.no_src_eos}")
    print(f"BLEU      : {b.score:.2f}   ({b})")
    print(f"chrF++    : {c.score:.2f}")
    print(f"Signature : {bleu.get_signature()}")
    print(f"Traductions enregistrées dans {args.out}")


if __name__ == "__main__":
    main()
