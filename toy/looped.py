# Level 12, step 1-2: the N-hop task + a LOOPED model vs a NORMAL model (same compute)
# Research question: "Watching a looped model think: does each loop do one step?" (Thinking Machines' open call)

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

import blocks as gpt                       # the attention + MLP block (blocks.py)
device = gpt.device

# ---- the task: N-hop lookup ----
ENTITIES = "ABCDEFGHIJKLMNOP"
VOCAB = list(ENTITIES)                     # the model answers with one of the 16 letters
stoi = {c: i for i, c in enumerate(VOCAB)}
MAX_HOPS = 4
N_FACTS = 8
SEQ = N_FACTS + 1                          # 8 fact positions + 1 question position


def make_example(hops):
    """one real chain of 5 letters + one distractor chain, facts shuffled; ask for the letter `hops` steps from a RANDOM start
    (always starting at the chain's first letter let the model cheat: "answer the letter after a chain start")"""
    letters = random.sample(ENTITIES, 10)
    chain, distractor = letters[:5], letters[5:]
    facts = list(zip(chain, chain[1:])) + list(zip(distractor, distractor[1:]))
    random.shuffle(facts)
    s = random.randint(0, len(chain) - 1 - hops)
    text = ";".join(f"{a}>{b}" for a, b in facts) + f"|{chain[s]}{hops}="
    return text, facts, hops, chain[s + hops], chain[s:]


def make_batch(n, hops=None, max_hops=MAX_HOPS):
    """x[:, :8] = the facts as (from, to) pairs; x[:, 8] = the question as (start letter, number of hops)"""
    examples = [make_example(hops or random.randint(1, max_hops)) for _ in range(n)]
    x = torch.tensor([[[stoi[a], stoi[b]] for a, b in facts] + [[stoi[chain[0]], h]]
                      for _, facts, h, _, chain in examples], device=device)
    y = torch.tensor([stoi[answer] for _, _, _, answer, _ in examples], device=device)
    return x, y, [(text, answer, chain) for text, _, _, answer, chain in examples]


class LoopLM(nn.Module):
    """prelude block -> middle block(s) run LOOPS times -> coda block -> answer.
    looped=True: ONE shared middle block reused every loop (Inkling-style). looped=False: a different block each time."""

    def __init__(self, looped, loops=4):
        super().__init__()
        self.looped, self.loops = looped, loops
        # ONE position per fact: its "from" letter's vector + its "to" letter's vector (like WHAT + WHERE),
        # so one hop = one attention step (query "who starts with A?" -> key match -> copy the value "K")
        self.src = nn.Embedding(len(VOCAB), gpt.n_embd)
        self.tgt = nn.Embedding(len(VOCAB), gpt.n_embd)
        self.qry = nn.Embedding(len(VOCAB), gpt.n_embd)
        self.hop = nn.Embedding(MAX_HOPS + 1, gpt.n_embd)
        self.pos = nn.Embedding(SEQ, gpt.n_embd)
        self.prelude = gpt.Block()
        self.middle = gpt.Block() if looped else nn.ModuleList([gpt.Block() for _ in range(loops)])
        self.coda = gpt.Block()
        # Inkling's trick: every loop restarts from the prelude output; the previous loop's "message" is let in
        # through a learned gate that starts CLOSED (0), so training begins like a normal model and opens it gradually
        self.gate = nn.Parameter(torch.zeros(loops, gpt.n_embd))
        self.norm = nn.RMSNorm(gpt.n_embd)
        self.out = nn.Linear(gpt.n_embd, len(VOCAB))

    def forward(self, x):
        facts = self.src(x[:, :N_FACTS, 0]) + self.tgt(x[:, :N_FACTS, 1])
        question = (self.qry(x[:, N_FACTS, 0]) + self.hop(x[:, N_FACTS, 1])).unsqueeze(1)
        h = torch.cat([facts, question], dim=1) + self.pos(torch.arange(SEQ, device=x.device))
        start = self.prelude(h)                              # the prelude output: re-injected at every loop
        h = torch.zeros_like(start)                          # no message yet before loop 1
        states = []                                          # the hidden state at the question position after EACH loop
        for i in range(self.loops):
            block = self.middle if self.looped else self.middle[i]
            h = block(start + self.gate[i] * h)              # prelude output + gated message from the previous loop
            states.append(h[:, -1])
        h = self.coda(h)
        return self.out(self.norm(h))[:, -1], states         # loss only on the answer (loss masking, Level 9)


def block_fact_mixing(model):
    """change every block's attention mask: each fact sees only itself; the question (last position) sees everything.
    This removes pointer jumping (facts pre-combining A->K + K->P into A->P). The mask is saved with the model."""
    for module in model.modules():
        if hasattr(module, "allowed"):
            mask = torch.eye(module.allowed.shape[0], device=module.allowed.device)
            mask[N_FACTS, :SEQ] = 1
            module.allowed.copy_(mask)


def accuracy_by_hops(model, n=1000):
    model.eval()
    result = {}
    with torch.no_grad():
        for hops in range(1, MAX_HOPS + 1):
            x, y, _ = make_batch(n, hops)
            result[hops] = (model(x)[0].argmax(-1) == y).float().mean().item()
    model.train()
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=["looped", "normal"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--no-fact-mixing", action="store_true",
                    help="block the shortcut: facts may not look at other facts, so every hop must happen at the question")
    args = ap.parse_args()
    t, _, _, a, c = make_example(3)
    print(f"example puzzle: {t}  answer {a}   (chain from the start: {'->'.join(c)})")
    for name in args.models:
        looped = name == "looped"
        random.seed(args.seed); torch.manual_seed(args.seed)
        model = LoopLM(looped, loops=args.loops).to(device)
        tag = name
        if args.no_fact_mixing:
            block_fact_mixing(model)
            tag = name + "B"                             # "B" = shortcut Blocked
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
        print(f"\n{name.upper()} loops={args.loops} seed={args.seed}: {sum(p.numel() for p in model.parameters()):,} learned numbers")
        max_hops = 1                                     # CURRICULUM: start with 1-hop puzzles only
        for step in range(1, args.steps + 1):
            x, y, _ = make_batch(256, max_hops=max_hops)
            loss = F.cross_entropy(model(x)[0], y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 500 == 0:
                acc = accuracy_by_hops(model, 500)
                print(f"  step {step:5d} | trained up to {max_hops} hops | loss {loss.item():.3f} | " +
                      " ".join(f"{h}:{v:.0%}" for h, v in acc.items()), flush=True)
                if acc[max_hops] > 0.9 and max_hops < MAX_HOPS:
                    max_hops += 1                        # passed this level -> add one more hop
        torch.save(model.state_dict(), f"{tag}_l{args.loops}_s{args.seed}.pt")
