# %%
#imports 
import numpy as np 
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch.nn.functional as F
import random
import math
import sentencepiece as spm


# %% [markdown]
# ### Contrat d'interface
# Forme des entrées , tokens spéciaux  

# %%

def build_cfg(fon_model="fon.model", fr_model="fr.model", **kw):
    sp_src = spm.SentencePieceProcessor(model_file=fon_model)
    sp_tgt = spm.SentencePieceProcessor(model_file=fr_model)
    assert (sp_src.pad_id(), sp_src.bos_id(), sp_src.eos_id()) == \
           (sp_tgt.pad_id(), sp_tgt.bos_id(), sp_tgt.eos_id()), "ids différents"
    assert sp_tgt.pad_id() >= 0, "pad désactivé dans SentencePiece"
    cfg = dict(src_vocab=sp_src.get_piece_size(), tgt_vocab=sp_tgt.get_piece_size(),
               pad_id=sp_tgt.pad_id(), bos_id=sp_tgt.bos_id(), eos_id=sp_tgt.eos_id(),
               emb_dim=256, hid_dim=256, n_layers=2, dropout=0.3, tie_weights=False)
    cfg.update(kw)
    return cfg

# %%
# Embedding et encodeur BILSTM 

class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embedding = nn.Embedding(cfg["src_vocab"], cfg["emb_dim"],
                                      padding_idx=cfg["pad_id"])
        self.dropout = nn.Dropout(cfg["dropout"]) #désactive certaines parties du RNN pendant l'entrainement pour éviter le overfitting
        self.lstm = nn.LSTM(
            input_size=cfg["emb_dim"], #dimension de l'embedding pour chaque mot
            hidden_size=cfg["hid_dim"], #dimension de l'état caché du LSTM
            num_layers=cfg["n_layers"], # 2 couches de LSTM (BILTM)
            bidirectional=True, # un LSTM parcours de droite a gauche et l'autre inversement 
            batch_first=True, #
            dropout=cfg["dropout"] if cfg["n_layers"] > 1 else 0.0, #application du dropout seulement si le nombre de couches est supérieur à 1
        )

    def forward(self, src, src_lens):
        """
        Cette fonction construit l'encodeur BILSTM. Elle prend en entrée une séquence de mots et leurs longueurs ,
        puis elle renvoie les sorties du LSTM ainsi que les états cachés finaux (h, c).
        """
        
        emb = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(emb, src_lens.cpu(),
                                      batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True,
                                         total_length=src.size(1))
        return outputs, (h, c)

# %%
#Méchanisme d'attention avec masque de  padding

def make_mask(src, pad_id):
    """
    Empeche l'attention de se concentrer sur les tokens de padding 
    (Tokens artificiels ajoutés pour avoir des phrases de même longueur dans un batch)
    """
    return src != pad_id

class Attention(nn.Module):
    def __init__(self, enc_dim, dec_dim):
        
        super().__init__()
        self.W = nn.Linear(dec_dim, enc_dim, bias=False) # transforme l'état du décodeur en un vecteur de taille des sorties de l'encodeur pour calculer les scores d'attention

    def forward(self, dec_h, enc_out, mask):
        query = self.W(dec_h).unsqueeze(2) 
        scores = torch.bmm(enc_out, query).squeeze(2) # permet de calculer le produit matriciel entre les sorties de l'encodeur et l'état du décodeur transformé pour obtenir les scores d'attention
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min) # masque les scores correspondant aux tokens de padding
        weights = F.softmax(scores, dim=1) # transforme les scores en poids positifs de somme 1  sur les mots d'entrée
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1) # calcule le vecteur de contexte en effectuant une moyenne pondérée des sorties de l'encodeur en utilisant les poids d'attention
        return context, weights



# %%
# Décodeur LSTM avec attention 

class Decoder(nn.Module):
    def __init__(self, cfg, attention):
        super().__init__()
        hid = cfg["hid_dim"]
        enc_dim = 2 * hid
        self.n_layers = cfg["n_layers"] #nombre de couches du décodeur 
        self.attention = attention # appel de l'attention pour le décodeur 
        self.embedding = nn.Embedding(cfg["tgt_vocab"], cfg["emb_dim"],
                                      padding_idx=cfg["pad_id"])
        self.dropout = nn.Dropout(cfg["dropout"])
        self.lstm = nn.LSTM(
      
            
            input_size=cfg["emb_dim"],
            hidden_size=hid,
            num_layers=self.n_layers,
            batch_first=True,
            dropout=cfg["dropout"] if self.n_layers > 1 else 0.0,
        )
        self.init_h = nn.Linear(enc_dim, hid)
        self.init_c = nn.Linear(enc_dim, hid)
        self.concat = nn.Linear(hid + enc_dim, hid)
        self.out = nn.Linear(hid, cfg["tgt_vocab"])
        if cfg.get("tie_weights", False):
            assert cfg["emb_dim"] == hid, "weight tying : emb_dim doit valoir hid_dim"
            self.out.weight = self.embedding.weight

    def init_state(self, h, c):
        """
        Transforme l'état final de l'encodeur en état initial du décodeur.
        """
        
        def fuse(x, proj):
            b = x.size(1)
            x = x.reshape(self.n_layers, 2, b, -1)
            x = torch.cat([x[:, 0], x[:, 1]], dim=2)
            return torch.tanh(proj(x))
        return fuse(h, self.init_h), fuse(c, self.init_c)

    def step(self, token, state, enc_out, mask):
        emb = self.dropout(self.embedding(token)).unsqueeze(1)
        out, state = self.lstm(emb, state)
        h_top = out.squeeze(1)
        context, weights = self.attention(h_top, enc_out, mask)
        h_att = torch.tanh(self.concat(torch.cat([h_top, context], dim=1)))
        logits = self.out(self.dropout(h_att))
        return logits, state, weights



# %%
#seq2seq avec teacher forcing 
"""
Le seq2seq relie les trois parties , l'encodeur BILSTM qui lit le fon , 
le décodeur qui génère la traduction française avec l'attention

"""
class Seq2Seq(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.pad_id = cfg["pad_id"]
        self.encoder = Encoder(cfg)
        attention = Attention(2 * cfg["hid_dim"], cfg["hid_dim"])
        self.decoder = Decoder(cfg, attention)

    def encode(self, src, src_lens):
        enc_out, (h, c) = self.encoder(src, src_lens)
        mask = make_mask(src, self.pad_id)
        state = self.decoder.init_state(h, c)
        return enc_out, mask, state

    def forward(self, src, src_lens, tgt, teacher_forcing_ratio=1.0):
        enc_out, mask, state = self.encode(src, src_lens)
        token = tgt[:, 0]
        all_logits = []
        for t in range(1, tgt.size(1)):
            logits, state, _ = self.decoder.step(token, state, enc_out, mask)
            all_logits.append(logits)
            if random.random() < teacher_forcing_ratio:
                token = tgt[:, t]
            else:
                token = logits.argmax(dim=1)
        return torch.stack(all_logits, dim=1)

    @torch.no_grad()
    def greedy_decode(self, src, src_lens, max_len=50, return_attn=False):
        enc_out, mask, state = self.encode(src, src_lens)
        token = torch.full((src.size(0),), self.cfg["bos_id"],
                           dtype=torch.long, device=src.device)
        result, attn = [], []
        for _ in range(max_len):
            logits, state, w = self.decoder.step(token, state, enc_out, mask)
            token = logits.argmax(dim=1)
            result.append(token)
            attn.append(w)
            if (token == self.cfg["eos_id"]).all():
                break
        tokens = torch.stack(result, dim=1)
        if return_attn:
            return tokens, torch.stack(attn, dim=1)
        return tokens



