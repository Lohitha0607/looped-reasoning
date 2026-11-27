# Full lens, step 2: train a TUNED LENS for Inkling on the Mac, then test it.
# Per layer visit: translator(h) = A @ h + b, starting at A = identity, b = 0 (= exactly the logit lens).
# Trained so that Inkling's own head (final norm + output table) on the translated thought matches the head on the FINAL thought (KL).
# Test 1: held-out passages - how close to the model's real prediction? (logit lens vs tuned lens)
# Test 2: the 600 N-hop puzzles - is the hidden hop-1 name in the top 10? (logit lens vs tuned lens, vs a control name)
import os, random
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

HERE = os.path.dirname(__file__)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
head = load_file(os.path.join(HERE, "weights/inkling_head.safetensors"))
U = head["unembed"].float().to(dev)                       # [201024, 2304] the output table
w = head["norm"].float().to(dev)                          # [2304] final norm weights
GEMMA_STYLE = w.abs().mean() < 0.5                        # norm weights stored as (1 + w)?
CAP, EPS = 30.0, 1e-6
print(f"device {dev} | norm weight mean {w.mean():.3f} -> {'(1+w)' if GEMMA_STYLE else 'w'} scaling")


def head_logits(h):
    """Inkling's own head: RMSNorm, then the output table, then the soft cap."""
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    h = h * ((1 + w) if GEMMA_STYLE else w)
    return torch.tanh((h @ U.T) / CAP) * CAP


data = torch.load(os.path.join(HERE, "tuned_data.pt"))
visits, addresses = data["visits"], data["addresses"]
n = len(data["mid"])
order = list(range(n)); random.Random(0).shuffle(order)
train_p, test_p = order[: int(0.8 * n)], order[int(0.8 * n):]
cat = lambda ps, k: torch.cat([data["mid"][p][k] for p in ps]).float()
final_tr = torch.cat([data["final"][p] for p in train_p]).float()
final_te = torch.cat([data["final"][p] for p in test_p]).float()
print(f"{n} passages: {len(final_tr)} training / {len(final_te)} test positions per visit")


@torch.no_grad()
def targets(final):
    return torch.cat([F.log_softmax(head_logits(final[i:i + 256].to(dev)), -1).cpu() for i in range(0, len(final), 256)])


def kl_and_top1(A, b, mid, tgt_logp):
    kls, agree = [], []
    with torch.no_grad():
        for i in range(0, len(mid), 256):
            logp = F.log_softmax(head_logits(mid[i:i + 256].to(dev) @ A.T + b), -1)
            t = tgt_logp[i:i + 256].to(dev)
            kls.append(F.kl_div(logp, t, log_target=True, reduction="none").sum(-1).cpu())
            agree.append((logp.argmax(-1) == t.argmax(-1)).cpu())
    return torch.cat(kls).mean().item(), torch.cat(agree).float().mean().item()


tgt_tr, tgt_te = targets(final_tr), targets(final_te)
I = torch.eye(2304, device=dev)
translators = {}
print("\nTEST 1 (held-out passages): KL to the model's real prediction (lower = better) | top-1 agreement")
for k, (v, (layer, run)) in enumerate(zip(visits, addresses)):
    mid_tr, mid_te = cat(train_p, k), cat(test_p, k)
    A = torch.eye(2304, device=dev, requires_grad=True)
    b = torch.zeros(2304, device=dev, requires_grad=True)
    before = kl_and_top1(I, torch.zeros(2304, device=dev), mid_te, tgt_te)
    opt = torch.optim.Adam([A, b], lr=1e-4)
    for epoch in range(4):
        perm = torch.randperm(len(mid_tr))
        for i in range(0, len(mid_tr), 128):
            idx = perm[i:i + 128]
            logp = F.log_softmax(head_logits(mid_tr[idx].to(dev) @ A.T + b), -1)
            loss = F.kl_div(logp, tgt_tr[idx].to(dev), log_target=True, reduction="batchmean") + 1e-3 * (A - I).pow(2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    after = kl_and_top1(A.detach(), b.detach(), mid_te, tgt_te)
    part = "prelude" if v < 6 else ("coda" if v >= 42 else f"loop run {run + 1}")
    print(f"  visit {v:2d} (layer {layer:2d}, {part:10s}) logit lens KL {before[0]:6.2f} top1 {before[1]:4.0%}  ->  tuned lens KL {after[0]:6.2f} top1 {after[1]:4.0%}", flush=True)
    translators[f"A_{v}"], translators[f"b_{v}"] = A.detach().cpu().half(), b.detach().cpu().half()
save_file(translators, os.path.join(HERE, "weights/tuned_lens.safetensors"))

# ---- TEST 2: hidden hops on the 600 saved N-hop puzzles ----
hop = torch.load(os.path.join(HERE, "hop_states.pt"))
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
words = lambda ids: [tok.decode([i]).strip().lower() for i in ids]
print("\nTEST 2 (600 N-hop puzzles): % with the name in the lens's top 10 | logit lens -> tuned lens")
print("  (hop 1 = hidden middle person, CONTROL = a name in the prompt that is NOT on the path)")
for v, (layer, run) in zip(visits, addresses):
    if v not in hop["visits"]:
        continue
    X = hop["states"][:, hop["visits"].index(v)].float().to(dev)
    A, b = translators[f"A_{v}"].float().to(dev), translators[f"b_{v}"].float().to(dev)
    res = {}
    for name, (AA, bb) in {"logit": (I, torch.zeros(2304, device=dev)), "tuned": (A, b)}.items():
        with torch.no_grad():
            top = torch.cat([head_logits(X[i:i + 64] @ AA.T + bb).topk(10).indices.cpu() for i in range(0, len(X), 64)])
        hits = lambda key: sum(p[key][1 if key == "path" else 0].lower() in words(t.tolist()) if key == "path" else p["control"].lower() in words(t.tolist())
                               for p, t in zip(hop["puzzles"], top)) / len(top)
        res[name] = (hits("path"), hits("control"))
    part = "prelude" if v < 6 else ("coda" if v >= 42 else f"loop run {run + 1}")
    print(f"  visit {v:2d} (layer {layer:2d}, {part:10s}) hop1 {res['logit'][0]:4.0%} -> {res['tuned'][0]:4.0%}   control {res['logit'][1]:4.0%} -> {res['tuned'][1]:4.0%}", flush=True)
