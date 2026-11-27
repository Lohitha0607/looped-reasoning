# Exploration (not a submission): logit lens at ALL 48 layer visits on the practice questions,
# plain vs with Goodfire's outlier coordinate d2027 zeroed. Prints, per visit, how many questions show the answer in the top 10.
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lenses.py lives next to this file
import nnsight, torch
from nnsight import TransformersModel
from transformers import AutoTokenizer
import lenses

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
qs = [json.loads(l) for l in open(os.path.join(os.path.dirname(__file__), "..", ".leaderboard/data/practice/private/questions.jsonl"))]
tok = AutoTokenizer.from_pretrained(MODEL_ID)
nnsight.register(lenses)
model = TransformersModel(MODEL_ID)
cfg = model.config.text_config
VISITS = list(range(48))
addresses = [lenses.visit_address(cfg, v) for v in VISITS]
OUTLIER = 2027

results = []
with model.session(remote=True):
    for q in qs:
        ids = torch.tensor([tok(q["model_input"], add_special_tokens=False)["input_ids"]])
        with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
            per = []
            for layer, run in addresses:
                for _ in tracer.iter[run]:
                    h = lenses.layers(model)[layer].input[0, q["read_position"]]
                    plain = lenses.logit_lens(model, h).float().topk(10).indices.cpu()
                    h2 = h.clone(); h2[OUTLIER] = 0
                    noout = lenses.logit_lens(model, h2).float().topk(10).indices.cpu()
                    per.append((plain, noout))
        results.append(per)
    nnsight.save(results)

def hit(ids, answer):
    words = [tok.decode([i]).strip().lower() for i in ids.tolist()]
    return answer.lower() in words

print("visit layer run | plain hits | outlier-zeroed hits   (out of", len(qs), "questions)")
for v, (layer, run) in zip(VISITS, addresses):
    p = sum(hit(results[i][v][0], q["intermediate"]) for i, q in enumerate(qs))
    n = sum(hit(results[i][v][1], q["intermediate"]) for i, q in enumerate(qs))
    print(f"{v:5d} {layer:5d} {run:3d} | {p:10d} | {n:10d}  {'#' * p}")
json.dump([[[a.tolist(), b.tolist()] for a, b in per] for per in results], open(os.path.join(os.path.dirname(__file__), "sweep_results.json"), "w"))
