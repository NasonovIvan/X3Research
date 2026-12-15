"""Recurrent-medium IFM and native BaseLoop Llama with checkpoint-specified prelude/core/coda."""

from pathlib import Path
import torch
from torch.nn import functional as F
from model import SharedBlock, digest, load


class MuonLayout(SharedBlock):
    def __init__(self, w, cfg):
        super().__init__("muon", w)
        b = cfg["baseloop"]
        assert b["loop_strategy"] == "naive_loop"
        assert all(
            b[k]["type"] == "none"
            for k in ("history_injection", "input_injection", "timestep_conditioning")
        )
        self.depths = (b["prelude_depth"], b["shared_depth"], b["coda_depth"])
        self.names = ("prelude.layers", "layers.layers", "coda.layers")
        for name, depth in zip(self.names, self.depths):
            actual = {
                int(k.split(".")[3]) for k in w if k.startswith("model." + name + ".")
            }
            assert actual == set(range(depth)), (name, actual, depth)

    def stack(self, x, index):
        for i in range(self.depths[index]):
            x = self.layer(x, f"model.{self.names[index]}.{i}.")
        return x

    def prepare(self, ids):
        return self.stack(self.w["model.embed_tokens.weight"][ids], 0)

    def steps(self, e, params, max_d, cache=None, resume=None):
        x = e if resume is None else resume
        for _ in range(max_d):
            x = self.stack(x, 1)
            if cache is not None:
                cache[:] = [x]
            yield self.norm(self.stack(x, 2), "model.norm.weight")


def network(tag, config, files, device="cuda"):
    weights = load(files, device)
    cfg = config["config"]
    ali = config["backend"]
    net = MuonLayout(weights, cfg) if ali == "muon" else SharedBlock(ali, weights)

    def run(ids, rows, pos, depths):
        state = net.prepare(ids)
        return torch.stack(
            [
                x[rows, pos]
                for j, x in enumerate(net.steps(state, None, max(depths)), 1)
                if j in depths
            ],
            1,
        )

    def output(x):
        return F.linear(x.to(net.head.dtype), net.head).float()

    return net, run, output
