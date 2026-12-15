"""Common recurrent readout for the original checkpoint cohort."""

import torch
from torch.nn import functional as F
from bounded import Bank
from model import Huginn, Model, SharedBlock, load
from runtime import EXTRA


def network(tag, config, files, device="cuda"):
    if tag == "recsmol":
        from external_net import network as recursive_smol

        return recursive_smol(tag, config, files, device)
    if tag == "ink":
        import ink

        with torch.device("meta"):
            net = ink._TextModel(ink._text_config(config["config"])).eval()
        head = ink.load_weights(net, Bank(files), torch.device(device))

        def run(ids, rows, pos, depths):
            return net(ids, rows, pos, depths=tuple(depths))

    else:
        if tag in EXTRA:
            from extra import Extra

            net = Extra(tag, files, device)
        else:
            base = tag.replace("think", "ouro")
            model_type = (
                Model
                if base.startswith("ouro")
                else Huginn if tag == "huginn" else SharedBlock
            )
            net = model_type(base, load(files, device))
        head = net.head

        def run(ids, rows, pos, depths):
            prep = net.prepare(ids)
            if hasattr(net, "states"):
                states = net.states(prep, None, depths)
            else:
                states = (
                    x
                    for j, x in enumerate(net.steps(prep, None, max(depths)), 1)
                    if j in depths
                )
            return torch.stack([x[rows, pos] for x in states], 1)

    def logits(x):
        values = F.linear(x.to(head.dtype), head).float()
        return 30 * torch.tanh(values / 30) if tag == "ink" else values

    return net, run, logits
