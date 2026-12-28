"""Regenerate the browser-independent numerical oracle with CPU PyTorch 2.8."""

import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
N = 3


def evaluate(ops, initial):
    tensors = []
    for i, (op, a, b, rows, cols) in enumerate(ops):
        if op in (0, 1):
            tensors.append(initial[i])
            continue
        x, y = tensors[a], tensors[b]
        z = {
            2: lambda: x @ y,
            3: lambda: x + y,
            4: lambda: x * y,
            5: lambda: x.tanh(),
            6: lambda: x.relu(),
            7: lambda: x.sigmoid(),
            8: lambda: F.silu(x),
            9: lambda: x.sin(),
            10: lambda: x.reshape(N, rows, cols).clone(),
            11: lambda: F.layer_norm(x, (cols,)),
            12: lambda: x.softmax(dim=-1),
            13: lambda: x @ y.transpose(-1, -2) / math.sqrt(x.shape[-1]),
            14: lambda: x @ y,
            15: lambda: x.mean(dim=1, keepdim=True),
            16: lambda: (
                F.pad(x, (0, 0, 1, 1))
                .unfold(1, 3, 1)
                .transpose(-2, -1)
                .reshape(N, rows, cols)
            ),
            17: lambda: F.binary_cross_entropy_with_logits(x, y, reduction="none"),
            18: lambda: x.square(),
            19: lambda: x.mean(),
            20: lambda: -x,
            21: lambda: x.exp(),
            22: lambda: x.log(),
        }[op]()
        tensors.append(z)
    return tensors


def flat(t):
    return t.detach().flatten().tolist()


def fixture(name, ops, optimize=False):
    initial = {}
    for i, (op, _, _, rows, cols) in enumerate(ops):
        if op in (0, 1):
            shape = (rows, cols) if op else (N, rows, cols)
            x = torch.arange(math.prod(shape)).reshape(shape)
            value = (x * 1.13 + i + 0.3).sin() * 0.63
            if op == 0 and i > 0:
                value = (x % 2).double()
            initial[i] = value.requires_grad_()
    nodes = evaluate(ops, initial)
    grads = torch.autograd.grad(nodes[-1], nodes, create_graph=True)
    ids = [i for i, op in enumerate(ops) if op[0] == 1]
    weights = [initial[i] for i in ids]
    g = torch.cat([grads[i].flatten() for i in ids])
    H = torch.stack(
        [
            torch.cat(
                [
                    v.flatten()
                    for v in torch.autograd.grad(t, weights, retain_graph=True)
                ]
            )
            for t in g
        ]
    )
    direction = torch.cos(torch.arange(g.numel()).double() + 0.8)
    ref = dict(
        name=name,
        ops=ops,
        values=list(map(flat, nodes)),
        grads=list(map(flat, grads)),
        direction=flat(direction),
        hvp=flat(H @ direction),
        largest=torch.linalg.eigvalsh(H)[-1].item(),
        trajectories=[],
    )
    if optimize:
        ref["stress"] = []
        ref["stress32"] = []
        for dtype, lr, collection in [
            (torch.float64, 0.002, ref["trajectories"]),
            (torch.float64, 0.007, ref["stress"]),
            (torch.float32, 0.007, ref["stress32"]),
        ]:
            for optimizer, kwargs in [
                (torch.optim.SGD, dict(momentum=0.8)),
                (torch.optim.AdamW, dict(betas=(0.8, 0.999))),
                (torch.optim.RMSprop, dict(alpha=0.8)),
                (torch.optim.Adagrad, dict(eps=1e-8)),
            ]:
                init = {
                    i: t.detach().clone().to(dtype).requires_grad_(i in ids)
                    for i, t in initial.items()
                }
                params = [init[i] for i in ids]
                opt = optimizer(params, lr=lr, weight_decay=0.012, **kwargs)
                samples = []
                for step in range(1, 241):
                    opt.zero_grad()
                    loss = evaluate(ops, init)[-1]
                    loss.backward()
                    opt.step()
                    if step in (1, 2, 10, 100, 239, 240):
                        samples.append(
                            [step, flat(torch.cat([v.flatten() for v in params]))]
                        )
                collection.append(samples)
    return ref


cases = [
    fixture(
        "binary",
        [
            (0, 0, 0, 1, 2),
            (1, 0, 0, 2, 1),
            (2, 0, 1, 1, 1),
            (1, 0, 0, 1, 1),
            (3, 2, 3, 1, 1),
            (0, 0, 0, 1, 1),
            (17, 4, 5, 1, 1),
            (19, 6, 0, 1, 1),
        ],
        True,
    ),
    fixture(
        "branches",
        [
            (0, 0, 0, 1, 2),
            (1, 0, 0, 2, 3),
            (2, 0, 1, 1, 3),
            (5, 2, 0, 1, 3),
            (8, 2, 0, 1, 3),
            (4, 3, 4, 1, 3),
            (9, 5, 0, 1, 3),
            (3, 2, 6, 1, 3),
            (11, 7, 0, 1, 3),
            (7, 8, 0, 1, 3),
            (18, 9, 0, 1, 3),
            (19, 10, 0, 1, 1),
        ],
    ),
    fixture(
        "tokens",
        [
            (0, 0, 0, 1, 2),
            (10, 0, 0, 2, 1),
            (16, 1, 0, 2, 3),
            (1, 0, 0, 3, 2),
            (2, 2, 3, 2, 2),
            (13, 4, 4, 2, 2),
            (12, 5, 0, 2, 2),
            (14, 6, 4, 2, 2),
            (15, 7, 0, 1, 2),
            (18, 8, 0, 1, 2),
            (19, 9, 0, 1, 1),
        ],
    ),
    fixture(
        "elementwise",
        [
            (0, 0, 0, 1, 2),
            (1, 0, 0, 2, 2),
            (2, 0, 1, 1, 2),
            (6, 2, 0, 1, 2),
            (20, 3, 0, 1, 2),
            (21, 4, 0, 1, 2),
            (22, 5, 0, 1, 2),
            (18, 6, 0, 1, 2),
            (19, 7, 0, 1, 1),
        ],
    ),
]
assert {op[0] for case in cases for op in case["ops"]} == set(range(23))
# Exact storage oracles for parameter initialization and cast-after-update policies.
values = torch.tensor(
    [
        0.0,
        -1.0,
        -0.000023,
        0.001953125,
        0.111111,
        0.333333,
        0.625,
        0.9375,
        1 + 1 / 256,
        1 + 3 / 256,
        -1.876,
        2.0,
        3.25,
        123.5,
        447.0,
    ],
    dtype=torch.float32,
)
storage = dict(
    values=flat(values),
    formats=[
        flat(values.to(dtype).float())
        for dtype in [
            torch.bfloat16,
            torch.float16,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ]
    ],
)
Path(__file__).with_name("torch.json").write_text(
    json.dumps(
        dict(torch=torch.__version__, batch=N, cases=cases, storage=storage),
        allow_nan=False,
        indent=2,
    )
    + "\n"
)
