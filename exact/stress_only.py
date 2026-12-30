"""Stress-only adapter pinned to Stanza 1.15.1 and ukrainian-word-stress 1.1.1.
Use on a dedicated stress pipeline, never return its partial document as annotated NLP.
"""

import copy
from contextvars import ContextVar
from functools import lru_cache
from importlib.metadata import version
from stanza.models.common.doc import Document
from stanza.models.common.vocab import EMPTY_ID
from ukrainian_word_stress import Stressifier, OnAmbiguity


def required(entries):
    """Skip policy: if every match implies a conflicting match the resolver always returns []."""
    if len(entries) < 2:
        return None
    rules = [(frozenset(tags), tuple(accent)) for tags, accent in entries]
    if all(
        any(other <= tags and alt != accent for other, alt in rules)
        for tags, accent in rules
    ):
        return None
    return frozenset(
        t.partition("=")[0]
        for tags, _ in rules
        for t in tags
        if t.partition("=")[0] != "upos"
    )


class _View:
    """Forward pass using only original feature classifiers needed by the dictionary."""

    def __init__(self, model, ids):
        self.source = model
        self.ids = ids
        self.tag_names = ["upos", "feats"] if ids else ["upos"]
        self.eval_order = ["feats"] if ids else []
        v = copy.copy(model.vocab["feats"])
        keys = list(v._id2unit)
        v._id2unit = {keys[i]: v._id2unit[keys[i]] for i in ids}
        self.vocab = {"feats": v}
        self.tag_clf = {"feats": [model.tag_clf["feats"][i] for i in ids]}
        if len(v) != len(ids):
            raise ValueError("Unexpected feature vocabulary")

    def __getattr__(self, key):
        return getattr(self.source, key)


def heads(model):
    if model.tag_names != ["upos", "xpos", "feats"] or model.column_parents[
        "feats"
    ] != ("upos",):
        raise RuntimeError("Different tag dependencies")
    if hasattr(model, "_stress_needed"):
        raise ValueError("Already installed")
    request = ContextVar("stress_features", default=None)
    model._stress_needed = request
    full = model.forward
    names = list(model.vocab["feats"]._id2unit)
    nx = len(model.vocab["xpos"])

    @lru_cache(maxsize=64)
    def view(ids):
        return _View(model, ids)

    def sparse(*args, **kw):
        needed = request.get()
        if needed is None or model.training or kw or len(args) != 10:
            return full(*args, **kw)
        ids = tuple(i for i, k in enumerate(names) if k in needed)
        # Only inference. Gold labels and loss are not inputs to Stanza's eval predictions.
        x = list(args)
        x[4] = [None] * 3
        _, result = type(model).forward(view(ids), *x)
        u = result[0].cpu()
        feats = u.new_full((*u.shape, len(names)), EMPTY_ID)
        if ids:
            feats[:, :, list(ids)] = result[1].cpu()
        xpos = u.new_full((*u.shape, nx), EMPTY_ID)
        return 0.0, [u, xpos, feats]

    model.forward = sparse
    return request


class StressOnly:
    def __init__(self, stress, *, prune=True, reduce_heads=True, whole=False):
        if version("stanza") != "1.15.1" or version("ukrainian-word-stress") != "1.1.1":
            raise RuntimeError("Unverified packages")
        if stress.on_ambiguity != OnAmbiguity.Skip:
            raise RuntimeError("Only Skip is supported")
        self.nlp, self.trie = stress.nlp, stress.dict
        resolver = Stressifier.__call__.__globals__["find_accent_positions"]
        self.parse = resolver.__globals__["_parse_dictionary_value"]
        self.prune, self.whole = prune, whole
        m = self.nlp.processors["pos"].trainer.model
        self.request = (
            (getattr(m, "_stress_needed", None) or heads(m)) if reduce_heads else None
        )

    def features(self, t):
        word = t.to_dict()[0]["text"]
        for key in (word, word.lower(), word.title()):
            if key in self.trie:
                entries = self.parse(self.trie[key][0])
                if len(entries) < 2:
                    return None
                if self.prune:
                    return required(entries)
                return frozenset(
                    t.partition("=")[0]
                    for tags, _ in entries
                    for t in tags
                    if not t.startswith("upos=")
                )
        return None

    def __call__(self, text):
        doc = self.nlp(text, processors=["tokenize", "mwt"])
        selected = []
        needed = set()
        for sentence in doc.sentences:
            use = False
            for token in sentence.tokens:
                keys = self.features(token)
                if keys is not None:
                    use = True
                    needed.update(keys)
            if use:
                selected.append(sentence)
        if not selected:
            return doc
        part = doc
        if not self.whole and len(selected) != len(doc.sentences):
            part = Document([])
            part.sentences = selected
            part.num_words = sum(len(s.words) for s in selected)
            part.num_tokens = sum(len(s.tokens) for s in selected)
        marker = None
        if self.request is not None:
            marker = self.request.set(needed)
        try:
            self.nlp.processors["pos"].process(part)
        finally:
            if marker is not None:
                self.request.reset(marker)
        return doc


def optimized(stress, **opts):
    result = copy.copy(stress)
    result.nlp = StressOnly(stress, **opts)
    return result
