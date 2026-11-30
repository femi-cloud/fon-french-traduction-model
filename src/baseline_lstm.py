import random
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

# Ids fixés par SentencePiece (vérifiés sur fon.model et fr.model)
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

# Tailles de vocabulaire réelles des tokenizers de Félicité
VOCAB = {"fon": 8000, "fr": 4000}


def make_cfg(direction="fon-fr", **overrides):
    """Construit cfg selon la direction (les vocabulaires source/cible s'inversent)."""
    src, tgt = direction.split("-")
    cfg = {
        "direction": direction,
        "src_vocab": VOCAB[src],   # vocabulaire de la langue source
        "tgt_vocab": VOCAB[tgt],   # vocabulaire de la langue cible
        "emb_dim": 256,            # dimension des embeddings
        "hid_dim": 512,            # dimension cachée du LSTM
        "dropout": 0.3,            # dropout sur les embeddings
    }
    cfg.update(overrides)
    return cfg


class Encoder(nn.Module):
    """Lit la phrase source et renvoie son résumé final (h, c)."""

    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.Embedding(cfg["src_vocab"], cfg["emb_dim"], padding_idx=PAD_ID)
        self.drop = nn.Dropout(cfg["dropout"])
        self.rnn = nn.LSTM(cfg["emb_dim"], cfg["hid_dim"], batch_first=True)

    def forward(self, src, src_lens):
        x = self.drop(self.emb(src))                       # (B, S, emb_dim)
        # pack : le LSTM ignore le padding, donc (h, c) = état du DERNIER vrai token
        packed = pack_padded_sequence(
            x, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, c) = self.rnn(packed)                       # (1, B, hid_dim)
        return h, c


class Decoder(nn.Module):
    """Génère un token à la fois à partir du token précédent et de l'état (h, c)."""

    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.Embedding(cfg["tgt_vocab"], cfg["emb_dim"], padding_idx=PAD_ID)
        self.drop = nn.Dropout(cfg["dropout"])
        self.rnn = nn.LSTM(cfg["emb_dim"], cfg["hid_dim"], batch_first=True)
        self.out = nn.Linear(cfg["hid_dim"], cfg["tgt_vocab"])

    def forward(self, token, h, c):
        x = self.drop(self.emb(token.unsqueeze(1)))        # (B, 1, emb_dim)
        o, (h, c) = self.rnn(x, (h, c))                    # (B, 1, hid_dim)
        return self.out(o.squeeze(1)), h, c                # logits (B, tgt_vocab)


class Seq2SeqBaseline(nn.Module):
    """Assemble encodeur + décodeur."""

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or make_cfg()                       # gardée pour le checkpoint
        self.encoder = Encoder(self.cfg)
        self.decoder = Decoder(self.cfg)

    def forward(self, batch, teacher_forcing=1.0):
        """
        Entraînement. `batch` est le dictionnaire produit par data.py.
        Renvoie les logits (B, T-1, tgt_vocab), alignés avec tgt[:, 1:].
        """
        src, src_lens, tgt = batch["src"], batch["src_lens"], batch["tgt"]
        T = tgt.size(1)
        h, c = self.encoder(src, src_lens)                 # résumé de la source
        token = tgt[:, 0]                                  # premier token = BOS
        outputs = []
        for t in range(1, T):
            logits, h, c = self.decoder(token, h, c)
            outputs.append(logits)
            # Teacher forcing : vrai token, sinon la prédiction du modèle
            token = tgt[:, t] if random.random() < teacher_forcing else logits.argmax(-1)
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def generate(self, src, src_lens, max_len=100):
        """Traduction gloutonne : meilleur token à chaque pas. Renvoie (B, L) ids."""
        self.eval()
        B = src.size(0)
        h, c = self.encoder(src, src_lens)
        token = torch.full((B,), BOS_ID, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        result = []
        for _ in range(max_len):
            logits, h, c = self.decoder(token, h, c)
            token = logits.argmax(-1).masked_fill(done, PAD_ID)
            result.append(token)
            done |= token == EOS_ID
            if done.all():
                break
        return torch.stack(result, dim=1)


def loss_fn():
    """Perte : on ignore le padding de la cible. Utilisation : loss(logits.flatten(0,1), tgt[:,1:].flatten())."""
    return nn.CrossEntropyLoss(ignore_index=PAD_ID)


def save_checkpoint(model, epoch, path):
    """Poids + cfg + époque (format commun avec Osias)."""
    torch.save({"state_dict": model.state_dict(), "cfg": model.cfg, "epoch": epoch}, path)


def load_checkpoint(path, device="cpu"):
    """Reconstruit le modèle depuis cfg, charge les poids, passe en eval()."""
    ckpt = torch.load(path, map_location=device)
    model = Seq2SeqBaseline(ckpt["cfg"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    # Test sur de vraies données. Lancer depuis la racine : python -m src.baseline_lstm
    from src.data import get_loader
    from src.paths import FON_SPM, FR_SPM, SPLITS_DIR
    direction = "fon-fr"
    loader = get_loader(SPLITS_DIR / "train_split.csv", str(FON_SPM), str(FR_SPM),
                        taille_batch=4, direction=direction)
    batch = next(iter(loader))
    model = Seq2SeqBaseline(make_cfg(direction))
    logits = model(batch)
    assert logits.shape == (batch["tgt"].size(0), batch["tgt"].size(1) - 1, VOCAB["fr"])
    loss = loss_fn()(logits.flatten(0, 1), batch["tgt"][:, 1:].flatten())
    gen = model.generate(batch["src"], batch["src_lens"], max_len=20)
    print("logits", tuple(logits.shape), "| loss", round(loss.item(), 3), "| gen", tuple(gen.shape))
    print("OK")