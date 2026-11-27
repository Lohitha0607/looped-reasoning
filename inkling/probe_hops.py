# Cheap test: are Inkling's hidden N-hop steps readable by a TRAINED probe (where the logit lens saw almost nothing)?
# Phase 1 (NDIF): save Inkling's thought at the last token, at selected layer visits, for many fictional N-hop puzzles.
# Phase 2 (Mac):  per visit, train a linear probe "which of the 16 names is <target>?" and test on held-out puzzles.
# Targets: the start name, hop 1, hop 2, and a CONTROL (a distractor-chain name: mentioned in the prompt, but not on the path).
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lenses.py lives next to this file
import torch
import torch.nn.functional as F

HERE = os.path.dirname(__file__)
STATES = os.path.join(HERE, "hop_states.pt")
NAMES = ["Anna", "Tom", "Ben", "Sara", "Emma", "Jack", "Leo", "Sam", "Paul", "Kate", "Dan", "Eva", "Hugo", "Rosa", "Adam", "Carl"]
WRAP = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_text|>"
N_PER_HOPS = int(os.environ.get("N_PER_HOPS", 300))


def make_puzzle(hops, rng):
    people = rng.sample(NAMES, 8)
    chain, other = people[:5], people[5:]
    facts = [f"{a}'s friend is {b}." for a, b in zip(chain, chain[1:])] + [f"{a}'s friend is {b}." for a, b in zip(other, other[1:])]
    rng.shuffle(facts)
    s = rng.randint(0, 4 - hops)
    question = "Who is " + "the friend of " * hops + f"{chain[s]}? Answer in one word."
    return {"prompt": " ".join(facts) + " " + question, "hops": hops, "path": chain[s:s + hops + 1], "control": rng.choice(other)}


if not os.path.exists(STATES):
    import nnsight
    from nnsight import TransformersModel
    from transformers import AutoTokenizer
    import lenses

    MODEL_ID = "thinkingmachines/Inkling-2-Mini"
    rng = random.Random(7)
    puzzles = [make_puzzle(h, rng) for h in (2, 3) for _ in range(N_PER_HOPS)]
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    nnsight.register(lenses)
    model = TransformersModel(MODEL_ID)
    cfg = model.config.text_config
    addresses = [lenses.visit_address(cfg, v) for v in range(48)]
    wanted = {(3, 0), (5, 0)} | {(l, r) for l in (7, 9, 11, 12, 13, 15, 17) for r in (0, 1, 2)} | {(l, 0) for l in (18, 19, 21, 23)}
    visits = [v for v, a in enumerate(addresses) if a in wanted]

    def collect_batch(batch):
        out = []
        with model.session(remote=True):
            for p in batch:
                ids = torch.tensor([tok(WRAP.format(q=p["prompt"]), add_special_tokens=False)["input_ids"]])
                with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                    per = []
                    for v in visits:
                        layer, run = addresses[v]
                        for _ in tracer.iter[run]:
                            per.append(lenses.layers(model)[layer].input[0, -1].to(torch.float16).cpu())
                    answer = model.output.logits[0, -1].argmax().cpu()
                    out.append((per, answer))
            nnsight.save(out)
        return out
    import time
    PARTIAL = STATES + ".partial"                                # saved after every batch, so a crash can resume
    saved = torch.load(PARTIAL) if os.path.exists(PARTIAL) else {"states": [], "answers": []}
    states, answers = saved["states"], saved["answers"]
    for start in range(len(states), len(puzzles), 20):
        batch = puzzles[start:start + 20]
        for attempt in range(5):                                 # NDIF is shared: retry on timeouts
            try:
                import signal
                def too_slow(*_):
                    raise TimeoutError("batch took over 5 minutes")
                signal.signal(signal.SIGALRM, too_slow)
                signal.alarm(300)                                # a silent hang becomes a retry
                out = collect_batch(batch)
                signal.alarm(0)
                break
            except Exception as e:
                signal.alarm(0)
                print(f"  batch at {start} failed ({type(e).__name__}); retry {attempt + 1} in 30s", flush=True)
                time.sleep(30)
        else:
            raise SystemExit("NDIF kept failing; rerun the script later to resume")
        for per, answer in out:
            states.append(torch.stack(per))
            answers.append(tok.decode([int(answer)]).strip())
        torch.save({"states": states, "answers": answers}, PARTIAL)
        print(f"collected {start + len(batch)} of {len(puzzles)}", flush=True)
    torch.save({"puzzles": puzzles, "visits": visits, "addresses": [addresses[v] for v in visits],
                "states": torch.stack(states), "answers": answers}, STATES)


# ---- phase 2: probes on the Mac ----
data = torch.load(STATES)
puzzles, X = data["puzzles"], data["states"].float()            # X: [puzzles, visits, hidden]
idx = {n: i for i, n in enumerate(NAMES)}
solved = torch.tensor([a.lower() == p["path"][-1].lower() for p, a in zip(puzzles, data["answers"])])
print(f"\nInkling solved {solved.float().mean():.0%} of these puzzles (2-hop {solved[:N_PER_HOPS].float().mean():.0%}, 3-hop {solved[N_PER_HOPS:].float().mean():.0%})")

targets = {
    "start": torch.tensor([idx[p["path"][0]] for p in puzzles]),
    "hop 1": torch.tensor([idx[p["path"][1]] for p in puzzles]),
    "hop 2": torch.tensor([idx[p["path"][2]] for p in puzzles]),
    "CONTROL": torch.tensor([idx[p["control"]] for p in puzzles]),
}
g = torch.Generator().manual_seed(0)
order = torch.randperm(len(puzzles), generator=g)
train, test = order[: int(0.75 * len(order))], order[int(0.75 * len(order)):]


def probe(feats, labels):
    mu, sd = feats[train].mean(0), feats[train].std(0) + 1e-4
    f = (feats - mu) / sd
    w = torch.zeros(f.shape[1], len(NAMES), requires_grad=True)
    b = torch.zeros(len(NAMES), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2, weight_decay=1e-2)
    for _ in range(300):
        loss = F.cross_entropy(f[train] @ w + b, labels[train])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return ((f[test] @ w + b).argmax(-1) == labels[test]).float().mean().item()


print("probe accuracy on held-out puzzles (chance = 6%). CONTROL = a name in the prompt that is NOT on the path")
print("visit (layer, part)          " + "  ".join(f"{t:>7}" for t in targets))
for k, (v, (layer, run)) in enumerate(zip(data["visits"], data["addresses"])):
    part = "prelude" if v < 6 else ("coda" if v >= 42 else f"loop run {run + 1}")
    accs = [probe(X[:, k], y) for y in targets.values()]
    print(f"{v:5d} (layer {layer:2d}, {part:10s})  " + "  ".join(f"{a:7.0%}" for a in accs), flush=True)
