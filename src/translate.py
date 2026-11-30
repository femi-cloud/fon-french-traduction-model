import torch
import unicodedata
import sentencepiece as spm

from src.model import Seq2Seq
from src.paths import FON_SPM, FR_SPM, MODELS_DIR

# Seule la direction fon -> français est entraînée pour l'instant.
DIRECTIONS = {
    "fon2fr": {"src_sp": FON_SPM, "tgt_sp": FR_SPM, "ckpt": MODELS_DIR / "best.pt"},
}


def _length_penalty(length: int, alpha: float) -> float:
    # GNMT length penalty
    return ((5 + length) / 6) ** alpha


def _reorder_state(state, idx):
    # LSTM state convention: tensors of shape [layers, beam, hidden]
    if isinstance(state, (tuple, list)):
        return type(state)(_reorder_state(s, idx) for s in state)
    return state.index_select(1, idx)

@torch.no_grad()
def beam_search(model, src_ids, bos_id, eos_id, max_len=60, beam_size=5, alpha=0.6):
    """src_ids: LongTensor [1, S]. Returns the best list of token ids (without bos/eos)."""
    device = src_ids.device
    src_lens = torch.tensor([src_ids.size(1)])
    enc_out, src_mask, state = model.encode(src_ids, src_lens)  # enc_out: [1, S, 2H]

    hyps = [[bos_id]]
    scores = torch.zeros(1, device=device)
    finished = []

    for _ in range(max_len):
        k = len(hyps)
        prev = torch.tensor([h[-1] for h in hyps], device=device)
        logits, state, _ = model.decoder.step(
            prev, state, enc_out.expand(k, -1, -1), src_mask.expand(k, -1)
        )
        log_probs = logits.log_softmax(dim=-1)  # [k, V]

        vocab = log_probs.size(-1)
        cand = (scores.unsqueeze(1) + log_probs).view(-1)
        top_scores, top_idx = cand.topk(min(2 * beam_size, cand.numel()))

        new_hyps, new_scores, keep_idx = [], [], []
        for rank, (sc, flat) in enumerate(zip(top_scores.tolist(), top_idx.tolist())):
            b, tok = divmod(flat, vocab)
            if tok == eos_id:
                if rank < beam_size:  # only top-ranked eos candidates count as finished
                    finished.append((sc / _length_penalty(len(hyps[b]), alpha), hyps[b][1:]))
            else:
                new_hyps.append(hyps[b] + [tok])
                new_scores.append(sc)
                keep_idx.append(b)
                if len(new_hyps) == beam_size:
                    break

        if not new_hyps:
            break

        hyps = new_hyps
        scores = torch.tensor(new_scores, device=device)
        state = _reorder_state(state, torch.tensor(keep_idx, device=device))

        if len(finished) >= beam_size:
            best_done = max(f[0] for f in finished)
            best_alive = scores.max().item() / _length_penalty(len(hyps[0]), alpha)
            if best_done >= best_alive:
                break

    if not finished:  # nothing reached eos, fall back to alive hypotheses
        finished = [(s / _length_penalty(len(h) - 1, alpha), h[1:]) for s, h in zip(scores.tolist(), hyps)]
    return max(finished, key=lambda x: x[0])[1]


@torch.no_grad()
def greedy_search(model, src_ids, bos_id, eos_id, max_len=100):
    return beam_search(model, src_ids, bos_id, eos_id, max_len, beam_size=1, alpha=0.0)


class Translator:
    """Loads models and tokenizers once, then serves translations."""

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._cache = {}

    def _load(self, direction):
        if direction in self._cache:
            return self._cache[direction]
        paths = DIRECTIONS[direction]
        if not paths["ckpt"].exists():
            raise FileNotFoundError(
                f"Checkpoint introuvable : {paths['ckpt']}. Voir la section « Poids du modèle » du README."
            )
        src_sp = spm.SentencePieceProcessor(model_file=str(paths["src_sp"]))
        tgt_sp = spm.SentencePieceProcessor(model_file=str(paths["tgt_sp"]))
        ckpt = torch.load(paths["ckpt"], map_location=self.device)
        model = Seq2Seq(ckpt["cfg"])
        model.load_state_dict(ckpt["model"])
        model.to(self.device).eval()
        self._cache[direction] = (model, src_sp, tgt_sp)
        return self._cache[direction]

    def translate(self, text, direction="fon2fr", beam_size=5, alpha=0.6):
        if direction not in DIRECTIONS:
            raise ValueError(f"Unknown direction: {direction}")
        if not text or not text.strip():
            raise ValueError("Empty input text")
        model, src_sp, tgt_sp = self._load(direction)
        text = unicodedata.normalize("NFC", text.strip())
        ids = src_sp.encode(text)[:60]
        src = torch.tensor([ids], device=self.device)
        out = beam_search(model, src, tgt_sp.bos_id(), tgt_sp.eos_id(),
                          max_len=120, beam_size=beam_size, alpha=alpha)
        return tgt_sp.decode(out)


_translator = Translator()


def translate(text: str, direction: str = "fon2fr") -> str:
    return _translator.translate(text, direction)