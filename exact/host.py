"""Frozen lookup only. Keep transformations, LSTMs and tagger on CUDA."""


def to_host(synth):
    import torch

    m = synth.stress.nlp.processors["pos"].trainer.model
    original = m.pretrained_emb
    assert isinstance(original, torch.nn.Embedding)
    assert not original.weight.requires_grad and original.max_norm is None

    class Lookup(torch.nn.Module):
        def __init__(self, src):
            super().__init__()
            self.register_buffer("weight", src.detach().cpu())
            assert torch.equal(self.weight, src.detach().cpu())

        def forward(self, indices):
            host = indices.to("cpu")
            selected = torch.nn.functional.embedding(host, self.weight)
            return selected.to(indices.device)

    m.pretrained_emb = Lookup(original.weight).eval()
