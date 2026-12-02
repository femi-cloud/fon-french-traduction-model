"""Entraîne les tokenizers SentencePiece fon et français sur un fichier d'entraînement.

Mêmes réglages que le notebook 03 (BPE, ids pad=0 unk=1 bos=2 eos=3, nmt_nfkc).
Seul le train sert à apprendre les sous-mots, pour éviter toute fuite du dev ou du test.

Usage :
    python scripts/train_tokenizers.py --train data/clean/train_clean.csv --out tokenizer/official
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import sentencepiece as spm


def train_spm(lines, model_prefix, vocab_size):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as f:
        f.write("\n".join(lines) + "\n")
        path = f.name
    try:
        spm.SentencePieceTrainer.train(
            input=path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            pad_piece="<pad>", unk_piece="<unk>",
            bos_piece="<sos>", eos_piece="<eos>",
            normalization_rule_name="nmt_nfkc",
            minloglevel=2,
        )
    finally:
        os.remove(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/clean/train_clean.csv")
    p.add_argument("--out", default="tokenizer/official")
    p.add_argument("--fon-vocab", type=int, default=8000)
    p.add_argument("--fr-vocab", type=int, default=4000)
    args = p.parse_args()

    df = pd.read_csv(args.train).dropna(subset=["fon", "fr"])
    os.makedirs(args.out, exist_ok=True)
    train_spm(df["fon"].str.strip().tolist(), os.path.join(args.out, "fon"), args.fon_vocab)
    train_spm(df["fr"].str.strip().tolist(), os.path.join(args.out, "fr"), args.fr_vocab)
    print(f"Tokenizers écrits dans {args.out}/ (fon={args.fon_vocab}, fr={args.fr_vocab}, {len(df)} phrases)")


if __name__ == "__main__":
    main()
