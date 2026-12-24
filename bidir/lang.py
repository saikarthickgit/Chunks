"""E12: does a one-exchange model stall on the most common value on paragraph-length text with a pretrained encoder?

Paragraph A opens with the question "Emma lives in <mask>.", answered with RoBERTa's own word predictor (16 cities);
B opens with the empty template "<mask> lives in <mask>.". Messages are slots of 4 bits (class Slots). Each paragraph holds n facts "Emma lives in Rome." shuffled among real
sentences (UD GUM); no person is in both. Both are exactly LEN = 200 RoBERTa tokens (about 150 words). n = 4, 8 or 16
people per paragraph out of 32; cities drawn with replacement from 16. Half the training questions are about a person in A
(like k = 1 in the pointer task), half about a person in B (crossing). Scores are for crossing questions unless named "local". RoBERTa-base (12 layers, fine-tuned) reads A and B apart; only sign bits cross.
  once    128 bits each way after layer 8.                         B must send its facts before knowing the question.
  rounds  64 bits after layer 4 and 64 after layer 8 (same total). A can send the name, B the city.
  teach   once + a loss that reads every person's city off B's message; the loss is removed for good at dev >= 90%.
  full    no cut: A and B in one 400-token input.
A sender that sends only its most common city scores E[max count]/n (`python -m bidir.lang theory`).
mode = share of answers that are a most common city of B; sens = share of answers that change when the question asks
about another person in B with a different city.

    python -m bidir.lang one <arm> <n> <seed> <steps>
"""
import json, random, re, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .channel import Quant
from .data import ROOT

LEN, V, MASK = 200, 16, 4      # MASK: position of <mask> in every A
NAMES = ("Mary John David Sarah Peter Emma Paul Laura James Anna Mark Kate Tom Lucy Adam Jane "
         "Eric Alice Henry Rose George Helen Frank Julia Simon Grace Oscar Linda Robert Susan Kevin Karen").split()
CITIES = "Paris London Rome Berlin Madrid Tokyo Moscow Chicago Boston Dallas Vienna Dublin Sydney Toronto Seattle Miami".split()
ARMS = {"once": [(8, 128)], "rounds": [(4, 64), (8, 64)], "teach": [(8, 128)], "full": []}
OUT = ROOT / "results" / "lang"


class Text:
    def __init__(self, split):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("roberta-base", local_files_only=True)
        ids = lambda s: tok(" " + s, add_special_tokens=False).input_ids
        ban = set(NAMES + CITIES)
        files = ["train"] if split == "train" else ["dev", "test"]
        raw = [l.split("=", 1)[1].strip() for f in files for l in open(ROOT / "data" / f"en_gum-ud-{f}.conllu")
               if l.startswith("# text =")]
        self.fill = [ids(s) for s in raw if 6 <= len(s.split()) <= 25 and not ban & set(re.findall(r"\w+", s))]
        self.q = [ids(f"{a} lives in<mask>.") for a in NAMES]
        self.blank = [tok.mask_token_id] + self.q[0][1:]
        self.fact = [[ids(f"{a} lives in {c}.") for c in CITIES] for a in NAMES]
        self.city = [ids(c)[0] for c in CITIES]
        self.bos, self.eos = tok.bos_token_id, tok.eos_token_id

    def pad(self, units, room, rng):
        """Real sentences until `room` tokens are used; the last one is cut to fit."""
        while room > 0:
            s = rng.choice(self.fill)[:room]
            units.append(s)
            room -= len(s)
        return units

    def example(self, n, rng, cross=None):
        who = rng.sample(range(len(NAMES)), 2 * n)                    # first n in B, last n in A
        city = [rng.randrange(V) for _ in who]
        facts = [self.fact[a][c] for a, c in zip(who, city)]
        cross = rng.random() < 0.5 if cross is None else cross
        lo = 0 if cross else n
        ask = lo + rng.randrange(n)
        other = [i for i in range(lo, lo + n) if city[i] != city[ask]]
        q2 = who[rng.choice(other)] if other else who[ask]

        def body(f, room):
            u = self.pad(f, room - sum(map(len, f)), rng)
            rng.shuffle(u)
            return [t for x in u for t in x]
        b = [self.bos] + self.blank + body(facts[:n], LEN - 2 - len(self.blank)) + [self.eos]
        qlen = max(len(self.q[who[ask]]), len(self.q[q2]))
        rest = body(facts[n:], LEN - 2 - qlen)
        a = lambda w: [self.bos] + self.q[w] + rest + [self.eos]
        table = [-100] * len(NAMES)
        for w, c in zip(who[:n], city):
            table[w] = c
        return a(who[ask]), b, city[ask], table, a(q2), bool(other)

    def batch(self, bs, n, rng, cross=None):
        A, B, y, t, A2, ok = zip(*(self.example(n, rng, cross) for _ in range(bs)))
        return [torch.tensor(np.array(x)).cuda(non_blocking=True) for x in (A, B, y, t, A2, ok)]


class Slots(nn.Module):
    """b bits as b / 4 slots of 4 sign bits: each slot attends over the sender's tokens with its own learned query; the
    receiver gets each slot as one extra token."""

    def __init__(self, H, b, D=128):
        super().__init__()
        self.S = b // 4
        self.norm = nn.BatchNorm1d(H, affine=False)                   # ~99% of RoBERTa's state is the same for every text
        self.q = nn.Parameter(torch.randn(self.S, D))
        self.k, self.v, self.bits = nn.Linear(H, D), nn.Linear(H, D), Quant(D, 4, 1)
        self.up, self.name = nn.Linear(4, H), nn.Parameter(torch.randn(self.S, H) * 0.05)

    def send(self, h):
        x = self.norm(h.float().flatten(0, 1)).view_as(h)
        w = (self.q @ self.k(x).transpose(1, 2) / self.q.size(-1) ** 0.5).softmax(-1)
        return self.bits(w @ self.v(x))                               # (batch, S, 4), each entry +-1

    def read(self, m):
        return self.up(m) + self.name


class Net(nn.Module):
    def __init__(self, arm, city):
        super().__init__()
        from transformers import AutoModelForMaskedLM
        lm = AutoModelForMaskedLM.from_pretrained("roberta-base", local_files_only=True)
        enc, self.lm = lm.roberta, lm.lm_head
        self.arm, self.emb, self.layers = arm, enc.embeddings, enc.encoder.layer
        H = enc.config.hidden_size
        self.chan = nn.ModuleList(Slots(H, b) for _, b in ARMS[arm])
        self.at = {l: i for i, (l, _) in enumerate(ARMS[arm])}
        self.register_buffer("city", torch.tensor(city))
        if arm == "teach":
            self.tab = nn.Linear(128, len(NAMES) * V)

    def new(self):
        """Parameters that do not come from RoBERTa."""
        return [*self.chan.parameters(), *(self.tab.parameters() if self.arm == "teach" else [])]

    def forward(self, A, B):
        bs = len(A)
        h = self.emb(input_ids=torch.cat([A, B], 1 if self.arm == "full" else 0))
        for i, layer in enumerate(self.layers, 1):
            h = layer(h)[0]
            if i in self.at:
                c = self.chan[self.at[i]]
                m = c.send(h)
                self.msg = m[bs:].flatten(1)                          # B's message
                h = torch.cat([h, c.read(m.roll(bs, 0)).to(h.dtype)], 1)   # the other paragraph's slots as extra tokens
        return self.lm(h[:bs, MASK].float())[:, self.city]


amp = lambda: torch.autocast("cuda", torch.bfloat16)


@torch.no_grad()
def evaluate(model, text, n, seed, size):
    model.eval()
    rng, R = random.Random(777_000 + seed), []
    for _ in range(size // 25):
        A, B, y, t, A2, ok = text.batch(25, n, rng, True)
        with amp():
            p, p2 = model(A, B).argmax(-1), model(A2, B).argmax(-1)
        cnt = Fn.one_hot(t.clamp(min=0), V).mul((t >= 0)[..., None]).sum(1)
        top = cnt.gather(1, p[:, None])[:, 0] == cnt.max(1).values
        R.append(torch.stack([(p == y).float(), top.float(), ((p != p2) & ok).float(), ok.float()]).cpu())
    loc = []
    for _ in range(size // 50):
        A, B, y, *_ = text.batch(25, n, rng, False)
        with amp():
            loc.append((model(A, B).argmax(-1) == y).float().mean().item())
    model.train()
    r = torch.cat(R, 1).mean(1).tolist()
    return dict(acc=r[0], mode=r[1], sens=r[2] / r[3], local=float(np.mean(loc)))


def one(arm, n, seed, steps, bs=16, lr=1e-5, head_lr=1e-3, every=500, out=OUT):
    path = out / f"{arm}_n{n}" / f"seed{seed}_{steps}.json"
    if path.exists():
        return
    torch.cuda.set_per_process_memory_fraction(5.5e9 / torch.cuda.get_device_properties(0).total_memory)   # shared GPU
    torch.manual_seed(seed)
    rng, train, test = random.Random(seed), Text("train"), Text("test")
    model = Net(arm, train.city).cuda().train()
    new = model.new()
    ids = set(map(id, new))
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in ids], lr=lr),
                             *([dict(params=new, lr=head_lr)] if new else [])],
                            weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500))
    tab, off, hist, t0 = arm == "teach", None, [], time.time()
    for step in range(1, steps + 1):
        A, B, y, t, _, _ = train.batch(bs, n, rng)
        with amp():
            o = model(A, B)
        loss = Fn.cross_entropy(o, y)
        if tab:
            loss = loss + 2 * Fn.cross_entropy(model.tab(model.msg).view(-1, V), t.view(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0:
            r = evaluate(model, train, n, seed + 50, 500)            # dev: fresh examples, training sentences
            hist.append(dict(step=step, tab=tab, loss=float(loss), **r))
            print(step, {k: round(100 * v, 1) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)
            if tab and r["acc"] >= 0.9:
                tab, off = False, step
    r = evaluate(model, test, n, seed, 2000)                          # test: unseen filler sentences
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(arm=arm, n=n, seed=seed, steps=steps, bs=bs, lr=lr, test=r, tab_off=off,
                                    history=hist, seconds=time.time() - t0)))
    print(f"RESULT {arm} n{n} s{seed} {steps} steps {time.time() - t0:.0f}s | acc {100 * r['acc']:.1f} "
          f"mode {100 * r['mode']:.1f} sens {100 * r['sens']:.1f} local {100 * r['local']:.1f} | off {off}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "theory":
        g = np.random.default_rng(0)
        for n in (2, 4, 8, 16):
            x = g.integers(0, V, (200_000, n))
            print(n, round(100 * (x[..., None] == np.arange(V)).sum(1).max(-1).mean() / n, 2))
    else:
        torch.set_num_threads(2)
        one(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
