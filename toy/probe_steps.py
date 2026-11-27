# Level 12, step 5: probes on every trained model and every puzzle length.
# For each model and each hop count, report WHEN each hop becomes readable: the first loop where a linear probe reads it (>90%).
# "P" = already readable right after the prelude-fed loop 1; "coda" = never readable in the loops (done after them).
import glob

import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

import looped as L
device = L.device


def collect(model, n, hops):
    x, _, examples = L.make_batch(n, hops=hops)
    model.eval()
    with torch.no_grad():
        _, states = model(x)
    hop_letters = torch.tensor([[L.stoi[c] for c in chain[1:hops + 1]] for _, _, chain in examples], device=device)
    return [s.float() for s in states], hop_letters


def probe_accuracy(train_x, train_y, test_x, test_y, steps=300):
    probe = nn.Linear(train_x.shape[1], len(L.VOCAB)).to(device)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(probe(train_x), train_y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (probe(test_x).argmax(-1) == test_y).float().mean().item()


import sys
for path in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "*_l*_s*.pt")):
    name, loops, seed = re.match(r"(\w+?)_l(\d+)_s(\d+)\.pt", path).groups()
    loops = int(loops)
    model = L.LoopLM(name.startswith("looped"), loops=loops).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"\n{name.upper()}  loops={loops}  seed={seed}   (accuracy: {L.accuracy_by_hops(model, 500)})")
    for hops in range(2, L.MAX_HOPS + 1):
        random.seed(1); torch.manual_seed(1)
        tr_s, tr_h = collect(model, 4000, hops)
        te_s, te_h = collect(model, 1000, hops)
        table = [[probe_accuracy(tr_s[l], tr_h[:, j], te_s[l], te_h[:, j]) for j in range(hops)] for l in range(loops)]
        when = []
        for j in range(hops):
            first = next((l + 1 for l in range(loops) if table[l][j] > 0.9), None)
            when.append(f"hop{j + 1}@loop{first}" if first else f"hop{j + 1}@coda")
        rows = " | ".join("loop%d: " % (l + 1) + " ".join(f"{a:4.0%}" for a in table[l]) for l in range(loops))
        print(f"  {hops}-hop puzzles: {'  '.join(when)}\n      {rows}")
