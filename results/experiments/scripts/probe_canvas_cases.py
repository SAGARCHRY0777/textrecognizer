from collections import Counter
import cv2
import numpy as np
WORDS = ['Invoice', 'Total', 'Amount', 'Date', 'Bank', 'Account', 'Payment', 'Customer', 'Address', 'Number', 'Quantity', 'Price', '2026', 'INR', '1250.00', 'GST']

def page(h, w, fs, thick=1, bg=(255, 255, 255), fg=(20, 20, 20), seed=0, border=None, gap=None):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), bg, np.uint8)
    if border is not None:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), border, 12)
    gt = []
    (_, th), _ = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
    step = gap or int(th * 2.2) + 2
    for y in range(20 + th, h - 15, step):
        x = 20
        while True:
            wd = str(rng.choice(WORDS))
            (tw, _), _ = cv2.getTextSize(wd, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
            if x + tw > w - 20:
                break
            cv2.putText(img, wd, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, fg, thick, cv2.LINE_AA)
            gt.append(wd)
            x += tw + int(th * 1.2) + 4
    return img, gt



def recall(words, gt):
    got = Counter(w.word.lower() for w in words)
    want = Counter(g.lower() for g in gt)
    return sum((got & want).values()) / max(1, sum(want.values()))



def degrade(t, q=35, blur=0.0):
    img, gt = t
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return img, gt



def banner(h, w, fs, text="Invoice Total Amount Date Bank 2026 Payment Customer", bg=255, fg=0):
    img = np.full((h, w, 3), bg, np.uint8)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    cv2.putText(img, text, (10, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (fg,) * 3, 1, cv2.LINE_AA)
    return img, text.split()


def small_cases():
    return [
        ("thumb 400x300 fs0.22", page(300, 400, 0.22)),
        ("thumb 400x300 fs0.25 jpeg50", degrade(page(300, 400, 0.25), 50)),
        ("banner 14x420 fs0.3", banner(14, 420, 0.3)),
        ("banner 12x330 fs0.25", banner(12, 330, 0.25)),
        ("800x600 fs0.33 jpeg35 blur0.6", degrade(page(600, 800, 0.33), 35, 0.6)),
        ("snippet 300x120 fs0.4", page(120, 300, 0.4)),
    ]
