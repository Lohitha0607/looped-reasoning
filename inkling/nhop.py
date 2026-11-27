# Exploration on the REAL Inkling 2 Mini (via NDIF): fictional N-hop puzzles.
# A: at which layer visit (which loop run) does each hop's name show up in the logit lens?
# B: how much does the thought change from loop run 1 -> 2 -> 3 (cosine similarity at the same layer)?
# Also: does the model answer correctly? (its real next token after the answer starts)
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lenses.py lives next to this file
import nnsight, torch
from nnsight import TransformersModel
from transformers import AutoTokenizer
import lenses

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
NAMES = ["Anna", "Tom", "Ben", "Sara", "Emma", "Jack", "Leo", "Sam", "Paul", "Kate", "Dan", "Eva", "Hugo", "Rosa", "Adam", "Carl"]
PER_HOPS = int(os.environ.get("PER_HOPS", 20))
CHAIN = int(os.environ.get("CHAIN", 7))                      # people in the real chain (must be > hops, so the start is random)
OTHER = int(os.environ.get("OTHER", 7))                      # people in the distractor chain
MAX_HOPS = int(os.environ.get("MAX_HOPS", 4))
OUTLIER = 2027                                               # Goodfire's giant coordinate; it flips sign in the last loop
WRAP = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_text|>"


def make_puzzle(hops, rng):
    people = rng.sample(NAMES, CHAIN + OTHER)
    chain, other = people[:CHAIN], people[CHAIN:]            # chains longer than the hops: every hop count starts at a random point
    facts = [f"{a}'s friend is {b}." for a, b in zip(chain, chain[1:])] + [f"{a}'s friend is {b}." for a, b in zip(other, other[1:])]
    rng.shuffle(facts)
    s = rng.randint(0, CHAIN - 1 - hops)
    question = "Who is " + "the friend of " * hops + f"{chain[s]}? Answer in one word."
    return {"prompt": " ".join(facts) + " " + question, "hops": hops, "chain": chain[s:s + hops + 1]}


rng = random.Random(0)
puzzles = [make_puzzle(h, rng) for h in range(1, MAX_HOPS + 1) for _ in range(PER_HOPS)]
tok = AutoTokenizer.from_pretrained(MODEL_ID)
nnsight.register(lenses)
model = TransformersModel(MODEL_ID)
cfg = model.config.text_config
addresses = [lenses.visit_address(cfg, v) for v in range(48)]

results = []
for start in range(0, len(puzzles), 20):
    batch = puzzles[start:start + 20]
    out = []
    with model.session(remote=True):
        for p in batch:
            ids = torch.tensor([tok(WRAP.format(q=p["prompt"]), add_special_tokens=False)["input_ids"]])
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                tops, states = [], []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, -1]
                        tops.append(lenses.logit_lens(model, h).float().topk(10).indices.cpu())
                        states.append(h.float().cpu())
                answer = model.output.logits[0, -1].argmax().cpu()
                out.append((tops, states, answer))
        nnsight.save(out)
    results += out
    print(f"read {start + len(batch)} of {len(puzzles)} puzzles", flush=True)

words = lambda ids: [tok.decode([i]).strip().lower() for i in ids.tolist()]
correct = [tok.decode([int(r[2])]).strip().lower() == p["chain"][-1].lower() for p, r in zip(puzzles, results)]
print("\n=== accuracy (the model's own next token) ===")
for h in range(1, MAX_HOPS + 1):
    rows = [(p, r) for p, r in zip(puzzles, results) if p["hops"] == h]
    acc = sum(tok.decode([int(r[2])]).strip().lower() == p["chain"][-1].lower() for p, r in rows) / len(rows)
    print(f"  {h} hops: {acc:.0%}")

print("\n=== A: % of puzzles where the name at hop j is in the lens top-10, per visit (only visits with any hit) ===")
for h in range(2, MAX_HOPS + 1):
    rows = [(p, r) for p, r, ok in zip(puzzles, results, correct) if p["hops"] == h and ok]
    if not rows:
        continue
    print(f"  {h}-hop puzzles the model SOLVED ({len(rows)}):")
    for v, (layer, run) in enumerate(addresses):
        hits = [sum(p["chain"][j].lower() in words(r[0][v]) for p, r in rows) / len(rows) for j in range(1, h + 1)]
        if max(hits) > 0:
            where = "prelude" if v < 6 else ("coda" if v >= 42 else f"loop run {run + 1}")
            print(f"    visit {v:2d} (layer {layer:2d}, {where:10s}) " + "  ".join(f"hop{j + 1}:{x:4.0%}" for j, x in enumerate(hits)))

print("\n=== B: cosine similarity of the thought at the same looped layer: run1 vs run2, run2 vs run3 ===")
for layer in range(cfg.loop_layer_index_start, cfg.loop_layer_index_end):
    v = [i for i, a in enumerate(addresses) if a[0] == layer]
    def cos(a, b, drop):
        if drop:
            a, b = a.clone(), b.clone(); a[OUTLIER] = 0; b[OUTLIER] = 0
        return torch.cosine_similarity(a, b, dim=0)
    group = lambda want: [r for r, ok in zip(results, correct) if ok == want]
    c = [torch.stack([cos(r[1][v[i]], r[1][v[i + 1]], True) for r in group(want)]).mean() for want in (True, False) for i in (0, 1)]
    print(f"  layer {layer:2d} (without coord {OUTLIER}): SOLVED run1->run2 {c[0]:.3f} run2->run3 {c[1]:.3f}  |  FAILED run1->run2 {c[2]:.3f} run2->run3 {c[3]:.3f}")

json.dump([{**p, "answer": tok.decode([int(r[2])]), "tops": [t.tolist() for t in r[0]]} for p, r in zip(puzzles, results)],
          open(os.path.join(os.path.dirname(__file__), "nhop_results.json"), "w"))
