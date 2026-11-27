# C: can Inkling's loop runs be skipped? In the skipped run(s), every looped layer (6-17) passes its input straight through.
# Compare answer accuracy: all 3 runs vs skip run 3 vs skip runs 2+3, on fictional N-hop puzzles and the practice questions.
import json, os, random, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lenses.py lives next to this file
import nnsight, torch
from nnsight import TransformersModel
from transformers import AutoTokenizer
import lenses

HERE = os.path.dirname(__file__)
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
NAMES = ["Anna", "Tom", "Ben", "Sara", "Emma", "Jack", "Leo", "Sam", "Paul", "Kate", "Dan", "Eva", "Hugo", "Rosa", "Adam", "Carl"]
WRAP = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_text|>"
CONDITIONS = {"all 3 runs": [], "skip run 3": [2], "skip runs 2+3": [1, 2]}


def make_puzzle(hops, rng):
    people = rng.sample(NAMES, 8)
    chain, other = people[:5], people[5:]
    facts = [f"{a}'s friend is {b}." for a, b in zip(chain, chain[1:])] + [f"{a}'s friend is {b}." for a, b in zip(other, other[1:])]
    rng.shuffle(facts)
    s = rng.randint(0, 4 - hops)
    return {"kind": f"{hops}-hop", "text": WRAP.format(q=" ".join(facts) + " Who is " + "the friend of " * hops + f"{chain[s]}? Answer in one word."),
            "answer": chain[s + hops]}


rng = random.Random(11)
items = [make_puzzle(h, rng) for h in (1, 2) for _ in range(25)]
for line in open(os.path.join(HERE, "..", ".leaderboard/data/practice/private/questions.jsonl")):
    q = json.loads(line)
    items.append({"kind": "practice", "text": q["model_input"] + "<|content_text|>", "answer": q["intermediate"]})

tok = AutoTokenizer.from_pretrained(MODEL_ID)
nnsight.register(lenses)
model = TransformersModel(MODEL_ID)
cfg = model.config.text_config
LOOPED = range(cfg.loop_layer_index_start, cfg.loop_layer_index_end)


def run_batch(batch, skip_runs):
    out = []
    with model.session(remote=True):
        for it in batch:
            ids = torch.tensor([tok(it["text"], add_special_tokens=False)["input_ids"]])
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                for run in skip_runs:
                    for _ in tracer.iter[run]:
                        for layer in LOOPED:
                            mod = lenses.layers(model)[layer]
                            x = mod.input
                            if isinstance(mod.output, tuple):
                                mod.output = (x,) + tuple(mod.output[1:])
                            else:
                                mod.output = x                        # this layer does nothing in this run
                out.append(model.output.logits[0, -1].argmax().cpu())
        nnsight.save(out)
    return out


def correct(token_id, answer):
    said = tok.decode([int(token_id)]).strip().lower()
    return len(said) >= 2 and (said == answer.lower() or answer.lower().startswith(said))


def too_slow(*_):
    raise TimeoutError("batch took over 5 minutes")


signal.signal(signal.SIGALRM, too_slow)
CACHE = os.path.join(HERE, "skip_results.json")
done = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
for name, skip in CONDITIONS.items():
    preds = done.get(name, [])
    for start in range(len(preds), len(items), 20):
        for attempt in range(5):
            try:
                signal.alarm(300)
                got = run_batch(items[start:start + 20], skip)
                signal.alarm(0)
                break
            except Exception as e:
                signal.alarm(0)
                print(f"  {name}: batch at {start} failed ({type(e).__name__}: {str(e)[:120]}); retry {attempt + 1}", flush=True)
                time.sleep(30)
        else:
            raise SystemExit("NDIF kept failing; rerun later to resume")
        preds += [int(t) for t in got]
        done[name] = preds
        json.dump(done, open(CACHE, "w"))
        print(f"{name}: {len(preds)} of {len(items)}", flush=True)

print("\n=== accuracy ===")
kinds = ["1-hop", "2-hop", "practice"]
print("condition        " + "  ".join(f"{k:>9}" for k in kinds))
for name in CONDITIONS:
    accs = [sum(correct(p, it["answer"]) for p, it in zip(done[name], items) if it["kind"] == k) / sum(it["kind"] == k for it in items) for k in kinds]
    print(f"{name:15s}  " + "  ".join(f"{a:9.0%}" for a in accs))
print("\nexamples (practice):")
for i, it in enumerate(items):
    if it["kind"] == "practice":
        print(f"  {it['answer']:10s} | " + " | ".join(f"{n}: {tok.decode([done[n][i]]).strip()!r}" for n in CONDITIONS))
