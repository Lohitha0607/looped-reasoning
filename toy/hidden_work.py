# Level 12, step 6: where is the hidden work?
# Test 1 (switch loops off): run the trained model with only k loops (then the coda) - does accuracy drop?
# Test 2 (pointer jumping): at each FACT position (a -> b), after each loop, can a probe read b's next letter (2 arrows ahead)
#                           and the letter after that (3 arrows ahead)? Chance = 6%.
import glob

import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

import looped as L
device = L.device


def run(model, x, k):
    """the model's forward pass with only the first k loops, returning answers + the full state after each loop"""
    facts = model.src(x[:, :L.N_FACTS, 0]) + model.tgt(x[:, :L.N_FACTS, 1])
    question = (model.qry(x[:, L.N_FACTS, 0]) + model.hop(x[:, L.N_FACTS, 1])).unsqueeze(1)
    h = torch.cat([facts, question], dim=1) + model.pos(torch.arange(L.SEQ, device=x.device))
    start = model.prelude(h)
    h = torch.zeros_like(start)
    states = []
    for i in range(k):
        block = model.middle if model.looped else model.middle[i]
        h = block(start + model.gate[i] * h)
        states.append(h)
    out = model.out(model.norm(model.coda(h)))[:, -1]
    return out, states


def probe_accuracy(train_x, train_y, test_x, test_y, steps=300):
    probe = nn.Linear(train_x.shape[1], len(L.VOCAB)).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(probe(train_x), train_y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (probe(test_x).argmax(-1) == test_y).float().mean().item()


def jump_data(model, n, loops):
    """states at fact positions + the letter 2 and 3 arrows ahead of each fact's source (only where those exist)"""
    x, _, _ = L.make_batch(n, hops=1)
    with torch.no_grad():
        _, states = run(model, x, loops)
    feats = {2: [[] for _ in range(loops)], 3: [[] for _ in range(loops)]}
    labels = {2: [], 3: []}
    for b in range(n):
        nxt = {int(x[b, i, 0]): int(x[b, i, 1]) for i in range(L.N_FACTS)}
        for i in range(L.N_FACTS):
            a, t = int(x[b, i, 0]), int(x[b, i, 1])
            for jump in (2, 3):
                cur = t
                for _ in range(jump - 1):
                    cur = nxt.get(cur)
                    if cur is None:
                        break
                if cur is not None:
                    labels[jump].append(cur)
                    for l in range(loops):
                        feats[jump][l].append(states[l][b, i])
    return ({j: [torch.stack(f) for f in feats[j]] for j in feats}, {j: torch.tensor(labels[j], device=device) for j in labels})


import sys
for path in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "*_l*_s*.pt")):
    name, loops, seed = re.match(r"(\w+?)_l(\d+)_s(\d+)\.pt", path).groups()
    loops = int(loops)
    model = L.LoopLM(name.startswith("looped"), loops=loops).to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"\n{name.upper()}  loops={loops}  seed={seed}")

    random.seed(3); torch.manual_seed(3)
    with torch.no_grad():
        for k in range(1, loops + 1):
            accs = []
            for hops in range(1, L.MAX_HOPS + 1):
                x, y, _ = L.make_batch(1000, hops)
                accs.append((run(model, x, k)[0].argmax(-1) == y).float().mean().item())
            print(f"  test 1 | only {k} loop(s): accuracy by hops " + " ".join(f"{h + 1}:{a:4.0%}" for h, a in enumerate(accs)))

    random.seed(4); torch.manual_seed(4)
    tr_f, tr_y = jump_data(model, 1500, loops)
    te_f, te_y = jump_data(model, 400, loops)
    for jump in (2, 3):
        row = [probe_accuracy(tr_f[jump][l], tr_y[jump], te_f[jump][l], te_y[jump]) for l in range(loops)]
        print(f"  test 2 | facts know the letter {jump} arrows ahead: " + " ".join(f"loop{l + 1}:{a:4.0%}" for l, a in enumerate(row)))
