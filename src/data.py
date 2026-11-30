# data.py - pipeline de données pour la traduction fon <-> français
#
# Utilisation :
#   from src.data import get_loader
#   loader = get_loader("data/splits/train_split.csv", "tokenizer/fon.model",
#                       "tokenizer/fr.model", taille_batch=32)
#   for batch in loader:
#       src = batch["src"]
#
# Chaque batch est un dictionnaire :
#   src       : ids de la phrase source (+ <eos>), complétés par <pad>
#   tgt       : ids de la phrase cible (<bos> ... <eos>), complétés par <pad>
#   src_lens  : longueurs réelles des phrases source
#   src_mask  : True pour un vrai token, False pour le padding
#   tgt_mask  : pareil pour la cible
# Pour traduire dans l'autre sens : direction="fr-fon"

import random

import pandas as pd
import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader, Sampler


class MonDataset(Dataset):
    def __init__(self, fichier, sp_src, sp_tgt, direction="fon-fr", max_len=100):
        data = pd.read_csv(fichier)
        data = data.dropna(subset=["fon", "fr"])
        langue_src, langue_tgt = direction.split("-")

        self.phrases_src = []
        self.phrases_tgt = []

        for texte in data[langue_src]:
            ids = sp_src.encode(texte)[:max_len - 1]
            ids.append(sp_src.eos_id())
            self.phrases_src.append(ids)

        for texte in data[langue_tgt]:
            ids = sp_tgt.encode(texte)[:max_len - 2]
            ids = [sp_tgt.bos_id()] + ids + [sp_tgt.eos_id()]
            self.phrases_tgt.append(ids)

    def __len__(self):
        return len(self.phrases_src)

    def __getitem__(self, i):
        return self.phrases_src[i], self.phrases_tgt[i]


class SamplerLongueur(Sampler):
    # regroupe les phrases de longueur proche pour avoir moins de padding
    def __init__(self, longueurs, taille_batch, melange=True):
        self.longueurs = longueurs
        self.taille_batch = taille_batch
        self.melange = melange

    def __iter__(self):
        indices = list(range(len(self.longueurs)))
        if self.melange:
            random.shuffle(indices)

        liste_batchs = []
        taille_bloc = self.taille_batch * 50
        for debut in range(0, len(indices), taille_bloc):
            bloc = indices[debut:debut + taille_bloc]
            bloc.sort(key=lambda i: self.longueurs[i])
            for k in range(0, len(bloc), self.taille_batch):
                liste_batchs.append(bloc[k:k + self.taille_batch])

        if self.melange:
            random.shuffle(liste_batchs)
        return iter(liste_batchs)

    def __len__(self):
        return (len(self.longueurs) + self.taille_batch - 1) // self.taille_batch


def collate(batch, pad_src, pad_tgt):
    liste_src = []
    liste_tgt = []
    longueurs = []
    for s, t in batch:
        liste_src.append(torch.tensor(s))
        liste_tgt.append(torch.tensor(t))
        longueurs.append(len(s))

    src = pad_sequence(liste_src, batch_first=True, padding_value=pad_src)
    tgt = pad_sequence(liste_tgt, batch_first=True, padding_value=pad_tgt)

    return {
        "src": src,
        "tgt": tgt,
        "src_lens": torch.tensor(longueurs),
        "src_mask": src != pad_src,
        "tgt_mask": tgt != pad_tgt,
    }


def get_loader(fichier, modele_src, modele_tgt, taille_batch=32,
               direction="fon-fr", melange=True, max_len=100):
    sp_src = spm.SentencePieceProcessor(model_file=modele_src)
    sp_tgt = spm.SentencePieceProcessor(model_file=modele_tgt)

    dataset = MonDataset(fichier, sp_src, sp_tgt, direction, max_len)
    longueurs = [len(s) for s in dataset.phrases_src]
    sampler = SamplerLongueur(longueurs, taille_batch, melange)

    pad_src = sp_src.pad_id()
    pad_tgt = sp_tgt.pad_id()
    loader = DataLoader(dataset, batch_sampler=sampler,
                        collate_fn=lambda b: collate(b, pad_src, pad_tgt))
    return loader


if __name__ == "__main__":
    # petit test sur un batch
    from src.paths import FON_SPM, FR_SPM, SPLITS_DIR
    loader = get_loader(SPLITS_DIR / "train_split.csv", str(FON_SPM),
                        str(FR_SPM), taille_batch=4)
    batch = next(iter(loader))
    print("src :", batch["src"].shape)
    print("tgt :", batch["tgt"].shape)
    print("longueurs :", batch["src_lens"].tolist())
    assert batch["src"].shape == batch["src_mask"].shape
    assert batch["tgt"].shape == batch["tgt_mask"].shape
    assert (batch["src_mask"].sum(dim=1) == batch["src_lens"]).all()
    print("test ok")
