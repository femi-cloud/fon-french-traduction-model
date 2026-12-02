import os
import re
import unicodedata

import torch
from pathlib import Path

import sentencepiece as spm

from src.model import Seq2Seq
from src.paths import FON_SPM, FR_SPM, MODELS_DIR

MAX_SRC_LEN = 60  # même limite que max_len dans src/data.py à l'entraînement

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

    def __init__(self, device=None, ckpt=None, tokenizer_dir=None, add_src_eos=True):
        """ckpt / tokenizer_dir : remplacent les chemins par défaut de DIRECTIONS (pour évaluer un autre modèle).
        add_src_eos : ajoute <eos> en fin de source, comme src/data.py le fait à l'entraînement."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = Path(ckpt) if ckpt else None
        self.tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir else None
        self.add_src_eos = add_src_eos
        self._cache = {}

    def _load(self, direction):
        if direction in self._cache:
            return self._cache[direction]
        paths = dict(DIRECTIONS[direction])
        if self.ckpt:
            paths["ckpt"] = self.ckpt
        if self.tokenizer_dir:
            paths["src_sp"] = self.tokenizer_dir / paths["src_sp"].name
            paths["tgt_sp"] = self.tokenizer_dir / paths["tgt_sp"].name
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
        if self.add_src_eos:
            ids = src_sp.encode(text)[:MAX_SRC_LEN - 1] + [src_sp.eos_id()]
        else:
            ids = src_sp.encode(text)[:MAX_SRC_LEN]
        src = torch.tensor([ids], device=self.device)
        out = beam_search(model, src, tgt_sp.bos_id(), tgt_sp.eos_id(),
                          max_len=120, beam_size=beam_size, alpha=alpha)
        return tgt_sp.decode(out)

    def translate_batch(self, texts, direction="fon2fr", beam_size=5, alpha=0.6):
        return [self.translate(t, direction, beam_size, alpha) for t in texts]


# ---------------------------------------------------------------------------
# NLLB-200 affiné (notebooks/08_entrainement_kaggle.ipynb)
# ---------------------------------------------------------------------------

NLLB_LANGS = {"fon2fr": ("fon_Latn", "fra_Latn")}  # seule direction affinée
NLLB_MAX_LEN = 128  # même valeur qu'à l'entraînement

# Le tokenizer NLLB ne connaît pas la ponctuation typographique de MAFAND : sans conversion,
# ’ « » “ ” (français) et ‚ (virgule basse, utilisée comme virgule dans le fon) deviennent <unk>.
_PUNCT_TO_ASCII = str.maketrans({
    "’": "'", "‘": "'", "ʼ": "'", "‚": ",",
    "“": '"', "”": '"', "«": '"', "»": '"',
    "–": "-", "—": "-",
})


def normalize_punct(text: str) -> str:
    """Ponctuation typographique -> ASCII, avant la tokenisation NLLB (source, et cible à l'entraînement)."""
    return re.sub(r"\s+", " ", text.translate(_PUNCT_TO_ASCII)).strip()


def french_punct(text: str) -> str:
    """Inverse pour la sortie française : apostrophe typographique et guillemets « », comme dans MAFAND.
    Remplace aussi les <unk> du premier modèle (entraîné sans normalisation) : apostrophe entre deux
    lettres, guillemet sinon."""
    text = re.sub(r"(?<=\w)<unk>(?=\w)", "’", text)
    text = text.replace("<unk>", '"')
    text = re.sub(r"(?<=\w)'(?=\w)", "’", text)
    text = re.sub(r'"\s*([^"]*?)\s*"', r"« \1 »", text)  # paires de guillemets
    text = text.replace('"', "«" if text.count("«") <= text.count("»") else "»")  # guillemet orphelin
    return re.sub(r"\s{2,}", " ", text).strip()


def find_nllb_dir():
    """Dossier du modèle NLLB affiné : models/nllb-fon-fr/final (sortie Kaggle) ou models/nllb-fon-fr."""
    for d in (MODELS_DIR / "nllb-fon-fr" / "final", MODELS_DIR / "nllb-fon-fr"):
        if (d / "config.json").exists():
            return d
    return None


class NLLBTranslator:
    """NLLB-200 600M affiné sur MAFAND fon -> français. Chargé à la première traduction."""

    def __init__(self, model_dir=None, device=None, num_beams=4, batch_size=16):
        self.model_dir = Path(model_dir) if model_dir else find_nllb_dir()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_beams = num_beams
        self.batch_size = batch_size
        self._model = self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        if self.model_dir is None or not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Modèle NLLB introuvable dans {MODELS_DIR / 'nllb-fon-fr'}. Voir la section « Poids du modèle » du README."
            )
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # import tardif : lourd

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir, dtype=dtype)
        self._model.generation_config.max_length = None  # on passe max_new_tokens à generate()
        self._model.to(self.device).eval()

    @torch.no_grad()
    def translate_batch(self, texts, direction="fon2fr", num_beams=None):
        if direction not in NLLB_LANGS:
            raise ValueError(f"Unknown direction: {direction}")
        texts = [normalize_punct(unicodedata.normalize("NFC", t)) for t in texts]
        if not texts or not all(texts):
            raise ValueError("Empty input text")
        self._load()
        src_lang, tgt_lang = NLLB_LANGS[direction]
        tok = self._tokenizer
        tok.src_lang = src_lang
        forced_bos = tok.convert_tokens_to_ids(tgt_lang)
        # on garde <unk> au décodage pour pouvoir le remplacer (voir french_punct)
        drop = [i for i in tok.all_special_ids if i != tok.unk_token_id] + [forced_bos]
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = tok(texts[i:i + self.batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=NLLB_MAX_LEN).to(self.device)
            gen = self._model.generate(**enc, forced_bos_token_id=forced_bos,
                                       num_beams=num_beams or self.num_beams, max_new_tokens=NLLB_MAX_LEN)
            for seq in gen.tolist():
                seq = [t for t in seq if t not in drop]
                out.append(french_punct(tok.decode(seq, skip_special_tokens=False)))
        return out

    def translate(self, text, direction="fon2fr", num_beams=None):
        return self.translate_batch([text], direction, num_beams)[0]


# ---------------------------------------------------------------------------
# Point d'entrée commun (app.py, scripts)
# ---------------------------------------------------------------------------

BACKENDS = ("nllb", "bilstm")


def default_backend():
    """Variable d'environnement FON_MT_BACKEND (nllb | bilstm), sinon NLLB s'il est présent, sinon BiLSTM."""
    env = os.environ.get("FON_MT_BACKEND", "").strip().lower()
    if env:
        if env not in BACKENDS:
            raise ValueError(f"FON_MT_BACKEND doit valoir l'un de {BACKENDS}, pas {env!r}")
        return env
    return "nllb" if find_nllb_dir() else "bilstm"


_translators = {}


def get_translator(backend=None):
    backend = backend or default_backend()
    if backend not in _translators:
        _translators[backend] = NLLBTranslator() if backend == "nllb" else Translator()
    return _translators[backend]


def translate(text: str, direction: str = "fon2fr", backend: str = None) -> str:
    return get_translator(backend).translate(text, direction)


def translate_batch(texts, direction: str = "fon2fr", backend: str = None):
    return get_translator(backend).translate_batch(texts, direction)