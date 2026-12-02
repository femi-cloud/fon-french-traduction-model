import argparse
import os
import sys
import time
import random
from collections import Counter
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.data import get_loader
from src.model import Seq2Seq, build_cfg
from src.tokeniser import Tokenizer


def compute_chrf(hyps, refs, max_n=6, beta=2.0):
    try:
        import sacrebleu
        return sacrebleu.corpus_chrf(hyps, [refs]).score
    except ImportError:
        total_f = 0.0
        for n in range(1, max_n + 1):
            match, hyp_total, ref_total = 0, 0, 0
            for h, r in zip(hyps, refs):
                h_ngrams = Counter([h[i:i+n] for i in range(max(0, len(h)-n+1))])
                r_ngrams = Counter([r[i:i+n] for i in range(max(0, len(r)-n+1))])
                match += sum((h_ngrams & r_ngrams).values())
                hyp_total += sum(h_ngrams.values())
                ref_total += sum(r_ngrams.values())
            prec = match / hyp_total if hyp_total > 0 else 0.0
            rec = match / ref_total if ref_total > 0 else 0.0
            if prec + rec > 0:
                total_f += (1 + beta**2) * prec * rec / ((beta**2 * prec) + rec)
        return (total_f / max_n) * 100.0


def train_epoch(model, loader, optimizer, criterion, clip, tf_ratio, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        src_lens = batch["src_lens"]

        optimizer.zero_grad()
        out = model(src, src_lens, tgt, teacher_forcing_ratio=tf_ratio)
        loss = criterion(out.reshape(-1, out.size(-1)), tgt[:, 1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, tok, cfg, device):
    model.eval()
    total_loss = 0.0
    hyps, refs = [], []
    for batch in loader:
        src = batch["src"].to(device)
        tgt = batch["tgt"].to(device)
        src_lens = batch["src_lens"]

        out = model(src, src_lens, tgt, teacher_forcing_ratio=1.0)
        loss = criterion(out.reshape(-1, out.size(-1)), tgt[:, 1:].reshape(-1))
        total_loss += loss.item()

        preds = model.greedy_decode(src, src_lens, max_len=60)
        for p, t in zip(preds.cpu().tolist(), tgt.cpu().tolist()):
            if cfg["eos_id"] in p:
                p = p[:p.index(cfg["eos_id"])]
            hyps.append(tok.decode_fr(p))
            refs.append(tok.decode_fr(t))

    val_chrf = compute_chrf(hyps, refs)
    return total_loss / len(loader), val_chrf


def parse_args():
    p = argparse.ArgumentParser(description="Entraîne le Seq2Seq BiLSTM + attention fon -> français.")
    p.add_argument("--train", default=f"{ROOT}/data/splits/train_split.csv")
    p.add_argument("--dev", default=f"{ROOT}/data/splits/dev_split.csv")
    p.add_argument("--tokenizer-dir", default=f"{ROOT}/tokenizer")
    p.add_argument("--out-dir", default=f"{ROOT}/models", help="dossier où écrire best.pt et last_checkpoint.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--emb-dim", type=int, default=256)
    p.add_argument("--hid-dim", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    SEED = args.seed
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device :", device)

    TRAIN_CSV = args.train
    VAL_CSV = args.dev
    FON_MODEL = os.path.join(args.tokenizer_dir, "fon.model")
    FR_MODEL = os.path.join(args.tokenizer_dir, "fr.model")

    BATCH_SIZE = args.batch_size
    MAX_LEN = 60

    train_loader = get_loader(TRAIN_CSV, FON_MODEL, FR_MODEL, taille_batch=BATCH_SIZE, direction="fon-fr", melange=True, max_len=MAX_LEN)
    val_loader = get_loader(VAL_CSV, FON_MODEL, FR_MODEL, taille_batch=BATCH_SIZE, direction="fon-fr", melange=False, max_len=MAX_LEN)

    tok = Tokenizer(fon_model=FON_MODEL, fr_model=FR_MODEL)

    cfg = build_cfg(
        FON_MODEL,
        FR_MODEL,
        emb_dim=args.emb_dim,
        hid_dim=args.hid_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        tie_weights=False,
        lr=args.lr,
        clip=1.0,
        label_smoothing=0.1,
        tf_start=1.0,
        tf_end=0.7,
        num_epochs=args.epochs,
        patience=args.patience
    )

    model = Seq2Seq(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.CrossEntropyLoss(ignore_index=cfg["pad_id"], label_smoothing=cfg["label_smoothing"])

    os.makedirs(args.out_dir, exist_ok=True)
    best_path = os.path.join(args.out_dir, "best.pt")
    last_path = os.path.join(args.out_dir, "last_checkpoint.pt")

    start_epoch = 0
    best_chrf = -1.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_chrf": []}

    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        if ckpt.get("cfg") == cfg and not ckpt.get("finished", False):
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = ckpt["epoch"] + 1
            best_chrf = ckpt.get("best_chrf", -1.0)
            history = ckpt.get("history", history)
            patience_counter = ckpt.get("patience_counter", 0)
            print(f"Reprise a l'epoque {start_epoch + 1} (Meilleur chrF : {best_chrf:.2f})")

    num_epochs = cfg["num_epochs"]

    for epoch in range(start_epoch, num_epochs):
        tf_ratio = cfg["tf_start"] - ((cfg["tf_start"] - cfg["tf_end"]) * (epoch / max(1, num_epochs - 1)))
        t0 = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, cfg["clip"], tf_ratio, device)
        val_loss, val_chrf = evaluate(model, val_loader, criterion, tok, cfg, device)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_chrf"].append(val_chrf)

        print(f"Epoch {epoch+1:02d}/{num_epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val chrF: {val_chrf:.2f} | TF: {tf_ratio:.2f} | {elapsed:.1f}s")

        if val_chrf > best_chrf:
            best_chrf = val_chrf
            patience_counter = 0
            # best.pt sert à l'inférence : on n'y garde pas l'état d'Adam (2/3 de la taille du fichier).
            # La reprise d'entraînement passe par last_checkpoint.pt.
            torch.save({
                "cfg": cfg,
                "model": model.state_dict(),
                "epoch": epoch,
                "best_chrf": best_chrf,
                "history": history
            }, best_path)
        else:
            patience_counter += 1

        finished = (epoch + 1 == num_epochs) or (patience_counter >= cfg["patience"])
        torch.save({
            "cfg": cfg,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_chrf": best_chrf,
            "patience_counter": patience_counter,
            "history": history,
            "finished": finished
        }, last_path)

        if patience_counter >= cfg["patience"]:
            print(f"Early stopping a l'epoque {epoch+1}")
            break


if __name__ == "__main__":
    main()
