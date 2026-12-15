"""Same question and readout, one extra cached recurrent transition. Labels only on calibration."""

from pathlib import Path
import json, time, random
import torch
import numpy as np
from runtime import ROOT, DEVICE
from runtime import backend, timer
from predict import METHODS, setup, route, calibrate_text
import parts


def batch(rows, width=None):
    lens = [len(x[0]) for x in rows]
    if width is None:
        width = max(lens)
    ids = torch.tensor([p + [0] * (width - len(p)) for p, _, _ in rows], device=DEVICE)
    return (
        ids,
        torch.arange(len(rows), device=DEVICE),
        torch.tensor(lens, device=DEVICE) - 1,
        torch.tensor([a for _, a, _ in rows], device=DEVICE),
        torch.tensor([pos for _, _, pos in rows], device=DEVICE),
    )


def read(head, h, letters):
    return head(h.float()).gather(1, letters).float()


def cached(tag, net, run, b, depths, previous=None):
    ids, ri, pos, letters = b
    saved = []
    if tag == "ink":
        hs = net(ids, ri, pos, depths=depths, cache=saved, resume=previous)
    elif tag == "recsmol":
        levels = depths if previous is None else [1]
        hs = run(
            ids,
            ri,
            pos,
            levels,
            cache=saved,
            resume=None if previous is None else previous[0],
        )
    elif tag.startswith(("ouro", "think")):
        assert previous is not None
        x = previous[0]
        for j in range(net.start, net.last + 1):
            x = net.layer(x, j)
        hs = net.read(x)[ri, pos].unsqueeze(1)
    else:
        if previous is None:
            prepared = net.prepare(ids)
            e = prepared[0] if isinstance(prepared, tuple) else prepared
            levels = depths
            resume = None
        else:
            e, resume = previous
            levels = [1]
            if hasattr(net, "_stack"):
                angle = torch.outer(
                    torch.arange(ids.size(1), device=ids.device, dtype=torch.float32),
                    net.freq,
                )
                prepared = (e, ids, angle.cos(), angle.sin())
            else:
                prepared = e
        if hasattr(net, "states"):
            it = net.states(prepared, None, levels, cache=saved, resume=resume)
        else:
            it = (
                x
                for i, x in enumerate(
                    net.steps(prepared, None, max(levels), cache=saved, resume=resume),
                    1,
                )
                if i in levels
            )
        hs = torch.stack([x[ri, pos] for x in it], 1)
        saved.insert(0, e)
    return hs, saved


def indices(b):
    pos = torch.cat((b[2][:, None], b[4]), 1)
    return b[1][:, None].expand_as(pos).reshape(-1), pos.reshape(-1)


def early(tag, net, run, head, b, e, two):
    ids, ri, pos, letters = b[:4]
    with_text = two == 2
    two = two == 1
    if with_text:
        ri, pos = indices(b)
    b = (ids, ri, pos, letters)
    depths = [e - 1, e] if two else [e]
    if tag.startswith(("ouro", "think")):
        out = [
            x
            for i, x in enumerate(net.steps(net.prepare(ids), None, e), 1)
            if i in depths
        ]
        hs = torch.stack([x[ri, pos] for x in out], 1)
        saved = [out[-1]]
    else:
        hs, saved = cached(tag, net, run, b, depths)
    o = None
    if with_text:
        v = hs.reshape(len(ids), letters.size(1) + 1, 1, -1)
        hs = v[:, 0]
        o = v[:, 1:, 0]
    return (
        read(head, hs[:, -1], letters),
        read(head, hs[:, 0], letters) if two == 1 else None,
        saved,
        hs[:, -1],
        o,
    )


def load_panel(rows):
    width = max(len(x[0]) for x in rows)
    return [batch(rows[i : i + 8], width) for i in range(0, len(rows), 8)]


def calibrate(rows, netrun, head, e):
    samples = []
    states = []
    options = []
    for i in range(0, len(rows), 96):
        g = rows[i : i + 96]
        values = []
        hidden = []
        opt = []
        for j in range(0, len(g), 8):
            b = batch([a for a, _ in g[j : j + 8]])
            hs = netrun(b[0], *indices(b), [e - 1, e, e + 1]).reshape(
                len(b[0]), b[3].size(1) + 1, 3, -1
            )
            opt.append(hs[:, 1:, 1].contiguous())
            hs = hs[:, 0].contiguous()
            hidden.append(hs[:, 1])
            values.append(torch.stack([read(head, h, b[3]) for h in hs.unbind(1)], 1))
        old, z, late = torch.cat(values).unbind(1)
        y = torch.tensor([y for _, y in g], device=DEVICE)
        options.append(torch.cat(opt))
        states.append(torch.cat(hidden))
        samples.append((z, old, late, y))
    return setup(samples, states), calibrate_text(samples, states, options)


@torch.inference_mode()
def answer(tag, config, files, done, save):
    start = time.monotonic()
    load = lambda f: json.loads((ROOT / f).read_bytes())
    payload = load("payload.json")
    net, run, head = backend(tag, payload).network(tag, config, files, device=DEVICE)
    e = config["depths"][1]
    h = config["tokenizer_hash"]
    trainrows = [(r["tokens"][h], r["gold"]) for r in load("train.json")]
    weights, ms = timer(lambda: calibrate(trainrows, run, head, e))
    heads = load("heads.json")
    head_params = heads["params"][heads["family"][tag]]
    assert tag not in head_params["sources"] and all(
        heads["family"][k] != heads["family"][tag] for k in head_params["sources"]
    )
    weights = (
        *weights,
        *(
            torch.tensor(head_params[k], device=DEVICE, dtype=torch.float32)
            for k in ("beta", "zero", "platt")
        ),
    )
    fp, store, records = parts.restore(tag)
    panels = load("prompts.json")
    for task, panel in panels.items():
        if task in records:
            continue
        batches = load_panel(panel["tokens"][h])

        def initial(two):
            result = [early(tag, net, run, head, b, e, two) for b in batches]
            z = torch.cat([v[0] for v in result])
            old = torch.cat([v[1] for v in result]) if two == 1 else None
            state = [torch.cat(s) for s in zip(*(v[2] for v in result))]
            data = [torch.cat([b[j] for b in batches]) for j in (0, 2, 3)]
            return z, old, state, data, [v[3] for v in result], [v[4] for v in result]

        def step(ix, state, data):
            ids, pos, letters = [x.index_select(0, ix) for x in data]
            b = (ids, batches[0][1], pos, letters)
            hs, _ = cached(
                tag, net, run, b, [e + 1], [x.index_select(0, ix) for x in state]
            )
            return read(head, hs[:, 0], letters)

        def trial():
            out = {}
            order = list(METHODS)
            rng.shuffle(order)
            for two in phase:
                (z, old, state, data, hidden, options), dur = timer(
                    lambda: initial(two)
                )
                for m in order:
                    if (
                        2
                        if m
                        in ("text_only", "content", "mix", "cross", "platt", "risk")
                        else int(
                            m
                            not in (
                                "margin",
                                "entropy",
                                "zero",
                                "static_pair",
                                "forecast",
                                "instability",
                                "paired",
                            )
                        )
                    ) != two:
                        continue

                    def rank():
                        priority = route(
                            z,
                            old,
                            (
                                torch.cat(hidden)
                                if m
                                in (
                                    "forecast",
                                    "instability",
                                    "paired",
                                    "content",
                                    "text_only",
                                    "mix",
                                    "cross",
                                    "platt",
                                    "risk",
                                )
                                else None
                            ),
                            torch.cat(options) if two == 2 else None,
                            weights,
                            m,
                        )
                        return (
                            priority.argsort(descending=True, stable=True),
                            z.argmax(1).tolist(),
                        )

                    (idx, pred), rank_ms = timer(rank)
                    late = []
                    ts = []
                    for j in range(0, 64, 8):
                        y, t = timer(
                            lambda: step(idx[j : j + 8], state, data).argmax(1).tolist()
                        )
                        late.extend(y)
                        ts.append(t)
                    out[m] = dict(
                        early=pred,
                        late=late,
                        order=idx[:64].tolist(),
                        early_ms=dur + rank_ms,
                        chunk_ms=ts,
                        rank_ms=rank_ms,
                    )
                del state, data
            return out

        rng = random.Random("s57/" + task + "/" + tag)
        phase = [0, 2]
        rng.shuffle(phase)
        z, old, state, data, hidden, options = initial(0)
        ztext, _, st2, da2, h2, opt2 = initial(2)
        assert torch.equal(ztext.argmax(1), z.argmax(1))
        del st2, da2
        idx = torch.arange(96, device=DEVICE)
        late = torch.cat([step(i, state, data) for i in idx.split(8)])
        forecasts = {
            m: route(z, old, torch.cat(h2), torch.cat(opt2), weights, m).tolist()
            for m in METHODS + ("sign", "probe", "cross_sign", "calibrated")
        }
        from predict import evidence

        choice = evidence(torch.cat(opt2), torch.cat(h2)) @ weights[1]
        audit = route(
            z, old, torch.cat(h2), torch.cat(opt2), weights, "readout"
        ).tolist()
        reference = run(*batches[0][:3], [e, e + 1])
        direct = torch.stack(
            [read(head, hid, batches[0][3]) for hid in reference.unbind(1)], 1
        )
        cached_logits = torch.stack([z[:8], late[:8]], 1)
        err = float((direct - cached_logits).abs().max())
        assert torch.equal(direct.argmax(2), cached_logits.argmax(2)), (tag, task, err)
        del state, data
        runs = [trial()]
        phase.reverse()
        runs.append(trial())
        rng.shuffle(phase)
        runs.append(trial())
        records[task] = dict(
            ids=panel["row_ids"],
            runs=runs,
            early=z.argmax(1).tolist(),
            late=late.argmax(1).tolist(),
            direct=choice.argmax(1).tolist(),
            combined=(z + choice).argmax(1).tolist(),
            audit=audit,
            cache_error=err,
            confidence=forecasts["margin"],
            forecasts=forecasts,
        )
        parts.save(tag, task, records[task], fp, store)
    save(
        tag + "_trajectory",
        dict(
            tag=tag,
            depths=[e, e + 1],
            tasks=records,
            fit_ms=ms,
            calibration_count=len(trainrows),
        ),
        start,
    )
