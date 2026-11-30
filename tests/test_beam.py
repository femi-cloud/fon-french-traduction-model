import torch
from src.translate import beam_search


class ToyDecoder:
    V = 6

    def step(self, token, state, enc_out, mask):
        k = token.size(0)
        logits = torch.full((k, self.V), -20.0)
        for i, t in enumerate(token.tolist()):
            logits[i, {0: 3, 3: 4}.get(t, 2)] = 20.0  # chain: 0, 3, 4, then eos (2)
        h, c = state
        return logits, (h.expand(-1, k, -1).contiguous(), c.expand(-1, k, -1).contiguous()), None


class ToyModel:
    def __init__(self):
        self.decoder = ToyDecoder()

    def encode(self, src, src_lens):
        n = src.size(1)
        state = (torch.zeros(1, 1, 4), torch.zeros(1, 1, 4))
        return torch.zeros(1, n, 4), torch.ones(1, n, dtype=torch.bool), state


def test_beam_on_deterministic_model():
    src = torch.tensor([[7, 8, 9]])
    for beam_size in (1, 3, 5):
        out = beam_search(ToyModel(), src, bos_id=0, eos_id=2, beam_size=beam_size)
        assert out == [3, 4]


def test_beam_runs_on_real_model():
    from src.model import Seq2Seq

    cfg = dict(src_vocab=50, tgt_vocab=50, pad_id=0, bos_id=2, eos_id=3,
               emb_dim=16, hid_dim=16, n_layers=2, dropout=0.0, tie_weights=False)
    model = Seq2Seq(cfg).eval()
    src = torch.randint(4, 50, (1, 7))

    out = beam_search(model, src, bos_id=2, eos_id=3, max_len=10, beam_size=4)
    assert isinstance(out, list) and len(out) <= 10

    mine = beam_search(model, src, bos_id=2, eos_id=3, max_len=10, beam_size=1, alpha=0.0)
    ref = model.greedy_decode(src, torch.tensor([7]), max_len=10)[0].tolist()
    if 3 in ref:
        ref = ref[:ref.index(3)]
    assert mine == ref