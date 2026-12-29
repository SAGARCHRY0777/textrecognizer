"""Our merge_strings vs docTR's on the auditor's 5000 noisy chains, plus unequal i/j pairs."""
import random
from doctr.models.recognition.utils import merge_strings as ref
from ocr_engine.recognizer import merge_strings as ours

rng = random.Random(1)
alpha = "abcdefghijklmnopqrstuvwxyz0123456789./-@"
def noisy(s):
    s = list(s)
    if s and rng.random() < 0.3: s[0] = rng.choice("ilI1")
    if s and rng.random() < 0.3: s[-1] = rng.choice("ilI1")
    if s and rng.random() < 0.2:
        i = rng.randrange(len(s)); op = rng.choice("dis")
        if op == "d": del s[i]
        elif op == "i": s.insert(i, rng.choice("abcdefgh"))
        else: s[i] = rng.choice("abcdefgh")
    return "".join(s)
diff = tot = 0; ex = []
for _ in range(5000):
    word = "".join(rng.choice(alpha) for _ in range(rng.randint(14, 40)))
    n = rng.randint(8, 12); step = n // 2
    starts = list(range(0, len(word) - n + 1, step))
    if starts[-1] + n < len(word): starts.append(len(word) - n)
    if len(starts) < 2: continue
    reads = [noisy(word[s:s+n]) for s in starts]
    ratios = [(s0 + n - s1) / n for s0, s1 in zip(starts, starts[1:])]
    c = d = reads[0]
    for t, r in zip(reads[1:], ratios):
        c, d = ours(c, t, r), ref(d, t, r)
    tot += 1
    if c != d:
        diff += 1
        if len(ex) < 5: ex.append((reads, ratios, c, d))
print(f"chains differing from docTR: {diff}/{tot}")
for e in ex: print(e)
pd = 0
for _ in range(20000):
    a = "".join(rng.choice("abcde") for _ in range(rng.randint(0, 12)))
    b = "".join(rng.choice("abcde") for _ in range(rng.randint(0, 12)))
    r = rng.random()
    pd += ours(a, b, r) != ref(a, b, r)
print(f"random pairs (small alphabet, many ties) differing: {pd}/20000")
