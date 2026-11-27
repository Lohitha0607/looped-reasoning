# Stronger hidden-step reader. Ideas: (1) read SEVERAL positions, not only the last token; (3) easier puzzles, check solved ones.
# Phase 1 (NDIF, resumable): 2-hop fictional puzzles (4-person chain + 3-person distractor). Save the thought at 12 layer visits
#   at 4 positions: the start name in the question, the "?", the end-of-question marker, and the last token.
# Phase 2 (Mac): per (visit, position), a linear probe "who is the hidden middle person?" vs the off-path CONTROL name.
import json, os, random, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lenses.py lives next to this file
import torch
import torch.nn.functional as F

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "pos_states.pt")
NAMES = ["Anna", "Tom", "Ben", "Sara", "Emma", "Jack", "Leo", "Sam", "Paul", "Kate", "Dan", "Eva", "Hugo", "Rosa", "Adam", "Carl"]
WRAP = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_text|>"
N = int(os.environ.get("N_PUZZLES", 800))
POS_NAMES = ["start name", "question ?", "end of question", "last token"]


def make_puzzle(rng):
    people = rng.sample(NAMES, 7)
    chain, other = people[:4], people[4:]
    facts = [f"{a}'s friend is {b}." for a, b in zip(chain, chain[1:])] + [f"{a}'s friend is {b}." for a, b in zip(other, other[1:])]
    rng.shuffle(facts)
    s = rng.randint(0, 1)
    q = " ".join(facts) + f" Who is the friend of the friend of {chain[s]}? Answer in one word."
    return {"q": q, "path": chain[s:s + 3], "control": rng.choice(other)}


rng = random.Random(21)
puzzles = [make_puzzle(rng) for _ in range(N)]

if not os.path.exists(OUT) or len(torch.load(OUT)["states"]) < N:
    import nnsight
    from nnsight import TransformersModel
    from transformers import AutoTokenizer
    import lenses

    MODEL_ID = "thinkingmachines/Inkling-2-Mini"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    nnsight.register(lenses)
    model = TransformersModel(MODEL_ID)
    cfg = model.config.text_config
    addresses = [lenses.visit_address(cfg, v) for v in range(48)]
    wanted = {(5, 0)} | {(l, r) for l in (9, 12, 15) for r in (0, 1, 2)} | {(19, 0), (21, 0)}
    VISITS = [v for v, a in enumerate(addresses) if a in wanted]

    def encode(p):
        text = WRAP.format(q=p["q"])
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        tok_at = lambda ch: next(i for i, (a, b) in enumerate(offs) if a <= ch < b)
        qstart = text.index("Who is the friend")
        name_ch = text.index(p["path"][0], qstart)
        qmark_ch = text.index("?", qstart)
        end_ch = text.index("<|end_message|>", qmark_ch)
        return torch.tensor([enc["input_ids"]]), torch.tensor([tok_at(name_ch), tok_at(qmark_ch), tok_at(end_ch), len(offs) - 1])

    def collect(batch):
        out = []
        with model.session(remote=True):
            for ids, pos in batch:
                with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                    per = []
                    for v in VISITS:
                        layer, run = addresses[v]
                        for _ in tracer.iter[run]:
                            per.append(lenses.layers(model)[layer].input[0, pos].to(torch.float16).cpu())   # [4, 2304]
                    answer = model.output.logits[0, -1].argmax().cpu()
                    out.append((per, answer))
            nnsight.save(out)
        return out

    def too_slow(*_):
        raise TimeoutError("batch took over 5 minutes")

    signal.signal(signal.SIGALRM, too_slow)
    encoded = [encode(p) for p in puzzles]
    data = torch.load(OUT) if os.path.exists(OUT) else {"states": [], "answers": [], "visits": VISITS, "addresses": [addresses[v] for v in VISITS]}
    for start in range(len(data["states"]), N, 5):
        for attempt in range(5):
            try:
                signal.alarm(900)
                got = collect(encoded[start:start + 5])
                signal.alarm(0)
                break
            except Exception as e:
                signal.alarm(0)
                print(f"  batch at {start} failed ({type(e).__name__}); retry {attempt + 1}", flush=True)
                time.sleep(30)
        else:
            raise SystemExit("NDIF kept failing; rerun later to resume")
        for per, answer in got:
            data["states"].append(torch.stack(per))             # [visits, 4 positions, 2304]
            data["answers"].append(tok.decode([int(answer)]).strip())
        torch.save(data, OUT)
        print(f"collected {len(data['states'])} of {N}", flush=True)

# ---- phase 2: probes ----
data = torch.load(OUT)
X = torch.stack(data["states"]).float()                          # [N, visits, 4, 2304]
idx = {n: i for i, n in enumerate(NAMES)}
solved = torch.tensor([a.lower() == p["path"][-1].lower() for p, a in zip(puzzles, data["answers"])])
hop1 = torch.tensor([idx[p["path"][1]] for p in puzzles])
ctrl = torch.tensor([idx[p["control"]] for p in puzzles])
print(f"\nInkling solved {solved.float().mean():.0%} of {N} two-hop puzzles")


def probe(f, y, rows, seeds=3):
    acc = 0.0
    for s in range(seeds):
        o = rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(s))]
        tr, te = o[: int(0.75 * len(o))], o[int(0.75 * len(o)):]
        mu, sd = f[tr].mean(0), f[tr].std(0) + 1e-4
        g = (f - mu) / sd
        w = torch.zeros(g.shape[1], 16, requires_grad=True); b = torch.zeros(16, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=1e-2, weight_decay=1e-2)
        for _ in range(200):
            loss = F.cross_entropy(g[tr] @ w + b, y[tr]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            acc += ((g[te] @ w + b).argmax(-1) == y[te]).float().mean().item() / seeds
    return acc


rows_all = torch.arange(N)
print("hidden middle person (hop 1) vs CONTROL, linear probe on all puzzles, chance 6%")
print("visit (layer, part)          " + "  ".join(f"{p:>18}" for p in POS_NAMES))
for k, (v, (layer, run)) in enumerate(zip(data["visits"], data["addresses"])):
    part = "prelude" if v < 6 else ("coda" if v >= 42 else f"loop run {run + 1}")
    cells = []
    for j in range(4):
        f = X[:, k, j]
        cells.append(f"{probe(f, hop1, rows_all):5.0%} / {probe(f, ctrl, rows_all):4.0%}")
    print(f"  visit {v:2d} (layer {layer:2d}, {part:10s})  " + "  ".join(f"{c:>18}" for c in cells), flush=True)
