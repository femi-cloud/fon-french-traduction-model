import sentencepiece as spm
import torch

class Tokenizer:
    def __init__(self, fon_model="tokenizer/fon.model", fr_model="tokenizer/fr.model"):
        self.fon = spm.SentencePieceProcessor(model_file=fon_model)
        self.fr  = spm.SentencePieceProcessor(model_file=fr_model)
        # IDs stables (fixés à l'entraînement SPM)
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    # --- Encode une seule phrase ---
    def encode_fon(self, text, add_bos=True, add_eos=True):
        ids = self.fon.encode(text, out_type=int)
        if add_bos: ids = [self.bos_id] + ids
        if add_eos: ids = ids + [self.eos_id]
        return ids

    def encode_fr(self, text, add_bos=True, add_eos=True):
        ids = self.fr.encode(text, out_type=int)
        if add_bos: ids = [self.bos_id] + ids
        if add_eos: ids = ids + [self.eos_id]
        return ids

    # --- Encode une paire (fon, fr) ---
    def encode_pair(self, fon_text, fr_text):
        return self.encode_fon(fon_text), self.encode_fr(fr_text)

    # --- Décode des IDs vers texte ---
    def decode_fon(self, ids):
        return self.fon.decode([i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)])

    def decode_fr(self, ids):
        return self.fr.decode([i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)])

    # --- Tailles de vocab (utile pour l'embedding PyTorch) ---
    @property
    def fon_vocab_size(self): return self.fon.get_piece_size()
    @property
    def fr_vocab_size(self):  return self.fr.get_piece_size()

    # --- Padding pour un batch ---
    def pad_batch(self, batch_ids, pad_id=None):
        pad_id = self.pad_id if pad_id is None else pad_id
        max_len = max(len(x) for x in batch_ids)
        return torch.tensor([
            x + [pad_id] * (max_len - len(x)) for x in batch_ids
        ], dtype=torch.long)


if __name__ == "__main__":
    tok = Tokenizer()
    fon, fr = "Un nɔ kplɔn wema", "Je suis en train d'apprendre"
    f_ids, r_ids = tok.encode_pair(fon, fr)
    print(f"fon {len(f_ids):3d} tokens → {tok.decode_fon(f_ids)}")
    print(f"fr  {len(r_ids):3d} tokens → {tok.decode_fr(r_ids)}")
    print(f"Vocab fon={tok.fon_vocab_size} | Vocab fr={tok.fr_vocab_size}")