---
language:
  - fon
  - fr
license: cc-by-nc-4.0
base_model: facebook/nllb-200-distilled-600M
pipeline_tag: translation
tags:
  - translation
  - nllb
  - fon
  - low-resource
datasets:
  - masakhane/mafand
metrics:
  - bleu
  - chrf
model-index:
  - name: nllb-fon-fr
    results:
      - task:
          type: translation
          name: Fon to French translation
        dataset:
          name: MAFAND-MT fr-fon (official test set, 1,579 sentences)
          type: masakhane/mafand
        metrics:
          - type: bleu
            value: 10.87
            name: BLEU (SacreBLEU)
          - type: chrf
            value: 31.18
            name: chrF++
---

# NLLB-200 600M fine-tuned for Fon → French

This model translates **Fon** (Fɔngbè, spoken mainly in Benin) into **French**. It is [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) fine-tuned on about 34,000 Fon-French sentence pairs.

It was built for a natural language processing hackathon project. Translations often get the topic and part of the meaning right, but they are rarely exact. Do not rely on it where a mistranslation could cause harm.

## Results

Official MAFAND fr-fon test set, 1,579 sentences, beam search with 4 beams. Scores from SacreBLEU 2.6 (`nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp`). No test sentence was used for training.

| Model | BLEU | chrF++ |
|---|---:|---:|
| NLLB-200 600M, no fine-tuning | 6.17 | 24.33 |
| NLLB-200 600M, fine-tuned on the MAFAND train set only | 9.26 | 29.38 |
| **This model** (MAFAND + FFR Daily Dialogues) | **10.87** | **31.18** |

For comparison, a BiLSTM Seq2Seq model with attention trained from scratch on the MAFAND train set reaches 0.69 BLEU and 15.43 chrF++.

## Usage

The NLLB tokenizer does not know typographic punctuation (’ « » “ ” and the low comma ‚ used in written Fon) and turns it into `<unk>`. The model was trained on text where this punctuation was converted to ASCII, so apply the same conversion before translating:

```python
import re
import unicodedata
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

repo = "Fysna/nllb-fon-fr"
tokenizer = AutoTokenizer.from_pretrained(repo, src_lang="fon_Latn")
model = AutoModelForSeq2SeqLM.from_pretrained(repo)

PUNCT = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "‚": ",",
                       "“": '"', "”": '"', "«": '"', "»": '"', "–": "-", "—": "-"})

def normalize(text):
    text = unicodedata.normalize("NFC", text).translate(PUNCT)
    return re.sub(r"\s+", " ", text).strip()

sentences = ["Nǔ bǐ ɖo yiyi wɛ ɖó ganjí.", "Mɛsi gege kplɔn nǔ ɖò Russie."]
inputs = tokenizer([normalize(s) for s in sentences], return_tensors="pt", padding=True)
outputs = model.generate(
    **inputs,
    forced_bos_token_id=tokenizer.convert_tokens_to_ids("fra_Latn"),
    num_beams=4,
    max_new_tokens=128,
)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
# ['Tout marche parfaitement.', 'Plusieurs professeurs étudient en Russie.']
```

Write Fon with its own letters (ɖ, ɔ, ɛ) and, if possible, its tone marks. The weights are stored in float16 (1.2 GB).

## Training data

The model was trained on 33,915 examples:

- the **MAFAND-MT fr-fon train set** (2,634 sentence pairs from Beninese news articles), repeated 3 times;
- 827 sentences from the **MAFAND dev set**; the other 400 were kept to select the best checkpoint;
- 23,532 pairs from **[FFR Daily Dialogues](https://zenodo.org/records/4432712)** (everyday sentences), after removing any sentence found in the test set or the selection dev set.

## Training

- Base model: `facebook/nllb-200-distilled-600M`, `fon_Latn` → `fra_Latn`.
- Adafactor, learning rate 1e-4, label smoothing 0.1, 3 epochs.
- Batch size 8 with 2 gradient accumulation steps, fp16, sequences of at most 128 tokens.
- Best checkpoint selected on chrF over the selection dev set.
- About 1 h 20 min on one T4 GPU (Kaggle).

## Limitations

- One direction only: Fon to French.
- The training data is mostly news and short dialogues; other registers are translated less well.
- The model often invents proper names, places and numbers.
- Its translations are a little too short: the BLEU brevity penalty is 0.842 on the test set.
- Inputs are limited to 128 tokens.

## License

The weights inherit the license of NLLB-200, **CC BY-NC 4.0**: non-commercial use only. MAFAND-MT and FFR remain under their authors' licenses (FFR Daily Dialogues: CC BY 4.0).

## Citations

```bibtex
@inproceedings{adelani-etal-2022-thousand,
  title     = {A Few Thousand Translations Go a Long Way! Leveraging Pre-trained Models for African News Translation},
  author    = {Adelani, David Ifeoluwa and others},
  booktitle = {Proceedings of NAACL 2022},
  year      = {2022}
}

@article{dossou2020ffr,
  title   = {FFR v1.1: Fon-French Neural Machine Translation},
  author  = {Dossou, Bonaventure F. P. and Emezue, Chris C.},
  journal = {arXiv preprint arXiv:2006.09217},
  year    = {2020}
}

@article{nllb2022,
  title   = {No Language Left Behind: Scaling Human-Centered Machine Translation},
  author  = {{NLLB Team}},
  journal = {arXiv preprint arXiv:2207.04672},
  year    = {2022}
}
```
