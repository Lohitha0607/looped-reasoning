# Full lens, step 1: collect training data for a TUNED LENS on Inkling.
# For each passage, at ~30 positions, save (a) the thought at selected layer visits and (b) the FINAL thought
# (the input of the final norm, right before the output table). Step 2 trains a translator per visit: middle -> final.
# Saves after every batch and resumes after crashes.
import json, os, random, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # lenses.py lives next to this file
import nnsight, torch
from nnsight import TransformersModel
from transformers import AutoTokenizer
import lenses

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "tuned_data.pt")
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
POSITIONS = 30
WRAP = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{q}<|end_message|><|message_model|><|content_text|>"
NAMES = ["Anna", "Tom", "Ben", "Sara", "Emma", "Jack", "Leo", "Sam", "Paul", "Kate", "Dan", "Eva", "Hugo", "Rosa", "Adam", "Carl"]

# ---- the passages: plain stories + chat-wrapped questions (the challenge's format) ----
rng = random.Random(5)
text = open(os.path.expanduser("~/Desktop/tiny-loop-lm/data/stories.txt"), encoding="utf-8").read()
stories = [s.strip() for s in text.split("<|endoftext|>") if 300 < len(s.strip()) < 1200]
passages = rng.sample(stories, 70)
QUESTIONS = ["What sport does {} play?", "In which country is {}?", "Which instrument is {} famous for playing?", "What is the capital of {}?"]
FILL = ["Serena Williams", "Lionel Messi", "the Eiffel Tower", "Machu Picchu", "Yo-Yo Ma", "Jimi Hendrix", "Japan", "Kenya", "Brazil", "Canada"]
for _ in range(30):
    passages.append(WRAP.format(q=rng.choice(QUESTIONS).format(rng.choice(FILL)) + " Answer in one word."))
for _ in range(20):
    a, b = rng.randint(2, 20), rng.randint(1, 9)
    passages.append(WRAP.format(q=rng.choice([f"What is {a} + {b}?", f"What is {a} - {b}?", "What is the day after Monday?",
                                              "What is the month before May?"]) + " Answer in one word."))
for _ in range(30):
    people = rng.sample(NAMES, 6)
    facts = " ".join(f"{x}'s friend is {y}." for x, y in zip(people, people[1:]))
    passages.append(WRAP.format(q=facts + f" Who is the friend of {people[0]}? Answer in one word."))

tok = AutoTokenizer.from_pretrained(MODEL_ID)
nnsight.register(lenses)
model = TransformersModel(MODEL_ID)
cfg = model.config.text_config
addresses = [lenses.visit_address(cfg, v) for v in range(48)]
wanted = {(5, 0)} | {(l, r) for l in (9, 12, 15) for r in (0, 1, 2)} | {(19, 0), (21, 0)}
VISITS = [v for v, a in enumerate(addresses) if a in wanted]


def collect(batch):
    out = []
    with model.session(remote=True):
        for ids, pos in batch:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per = []
                for v in VISITS:
                    layer, run = addresses[v]
                    for _ in tracer.iter[run]:
                        per.append(lenses.layers(model)[layer].input[0, pos].to(torch.float16).cpu())
                final = model.model.language_model.norm.input[0, pos].to(torch.float16).cpu()
                out.append((per, final))
        nnsight.save(out)
    return out


def too_slow(*_):
    raise TimeoutError("batch took over 5 minutes")


items = []
for p in passages:
    ids = tok(p, add_special_tokens=False)["input_ids"][:400]
    pos = sorted(set(rng.sample(range(5, len(ids)), min(POSITIONS - 1, len(ids) - 5)) + [len(ids) - 1]))
    items.append((torch.tensor([ids]), torch.tensor(pos)))

signal.signal(signal.SIGALRM, too_slow)
data = torch.load(OUT) if os.path.exists(OUT) else {"mid": [], "final": [], "visits": VISITS, "addresses": [addresses[v] for v in VISITS]}
for start in range(len(data["mid"]), len(items), 10):
    for attempt in range(5):
        try:
            signal.alarm(300)
            got = collect(items[start:start + 10])
            signal.alarm(0)
            break
        except Exception as e:
            signal.alarm(0)
            print(f"  batch at {start} failed ({type(e).__name__}); retry {attempt + 1}", flush=True)
            time.sleep(30)
    else:
        raise SystemExit("NDIF kept failing; rerun later to resume")
    for per, final in got:
        data["mid"].append(torch.stack(per))        # [visits, positions, 2304]
        data["final"].append(final)                 # [positions, 2304]
    torch.save(data, OUT)
    print(f"collected {len(data['mid'])} of {len(items)} passages", flush=True)
print("done:", sum(f.shape[0] for f in data["final"]), "training examples per visit")
