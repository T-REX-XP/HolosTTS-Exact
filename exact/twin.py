# SPDX-License-Identifier: Apache-2.0
# Portions adapted from Stanford Stanza v1.15.1, stanza/models/common/char_model.py
# Copyright 2019 The Board of Trustees of The Leland Stanford Junior University
# Modified by Vasyl Sup for HolosTTS Exact: parallel CUDA streams for the two
# character language models and asynchronous transfers of token offsets.
# See LICENSES/Stanza.txt and LICENSES/Apache-2.0.txt.
"""Parallel evaluation of two character LMs with the original Stanza 1.15.1 operations."""

import torch
import threading


class Pair:
    def __init__(self, tag):
        self.left = tag.charmodel_forward
        self.right = tag.charmodel_backward
        self.a = self.left.build_char_representation
        self.b = self.right.build_char_representation
        self.work = torch.cuda.Stream(priority=-3)
        self.local = threading.local()
        self.state = False
        self.counters = [0, 0]
        assert self.left.is_forward_lm and not self.right.is_forward_lm
        assert not self.left.training and not self.right.training
        self.g = self.a.__func__.__globals__
        self.left.build_char_representation = self.first
        self.right.build_char_representation = self.second

    def enc(self, lm, sentences):
        g = self.g
        v = lm.char_vocab()
        device = next(lm.parameters()).device
        info = []
        for i, words in enumerate(sentences):
            x = [g["CHARLM_START"]]
            ids = []
            if not lm.is_forward_lm:
                words = [w[::-1] for w in reversed(words)]
            for w in words:
                x.extend(w)
                x.append(g["CHARLM_END"])
                ids.append(len(x) - 1)
            if not lm.is_forward_lm:
                ids.reverse()
            z = v.map(x)
            info.append((z, ids, len(z), i))
        info.sort(key=lambda a: a[2], reverse=True)
        seq, idx, lengths, order = zip(*info)
        x = g["get_long_tensor"](seq, len(seq), pad_id=v.unit2id(g["CHARLM_END"])).to(
            device, non_blocking=True
        )
        offs = [
            torch.tensor(j, dtype=torch.long).to(device, non_blocking=True) for j in idx
        ]
        y, _, _ = lm.forward(x, lengths)
        return g["unsort"]([y[i, j] for i, j in enumerate(offs)], order)

    def first(self, text):
        self.local.value = None
        if not self.state or torch.is_grad_enabled():
            return self.a(text)
        here = torch.cuda.current_stream()
        self.work.wait_stream(here)
        with torch.cuda.stream(self.work):
            other = self.enc(self.right, text)
        left = self.enc(self.left, text)
        here.wait_stream(self.work)
        for x in other:
            x.record_stream(here)
        self.local.value = (text, other)
        self.counters[0] += 1
        return left

    def second(self, text):
        v = getattr(self.local, "value", None)
        self.local.value = None
        if v is None or text is not v[0]:
            return self.b(text)
        self.counters[1] += 1
        return v[1]
