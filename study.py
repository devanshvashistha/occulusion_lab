"""Reconstruction of the synthetic occlusion experiment."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from functools import lru_cache
import cv2
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

cv2.setNumThreads(1)
FAMILIES = ("Ring", "Blur", "Checker")
BUDGETS = {10: 6, 25: 16, 40: 26}
Y, X = np.indices((64, 64))
R = np.hypot(Y - 32, X - 32)
PATCH = Y // 8 * 8 + X // 8
SINGLE = np.eye(64, dtype=bool)
LABELS = np.repeat([0, 1], 150)
HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
BINS = np.floor(np.fft.ifftshift(R) * 16 / (R.max() + .001)).astype(int).ravel()
COUNTS = np.bincount(BINS)


def drawings():
    rng = np.random.default_rng(42)

    def face():
        cx, cy = rng.integers(-2, 3, 2)
        x, y = X - cx, Y - cy
        radius = np.hypot((x - 32) * 1.1, y - 32)
        glow = np.clip(1 - (radius / 31) ** 2, 0, 1) ** .6
        rgb = [.065, .13, .19] + glow[..., None] * [.61, .72, .61]
        eyes = ((abs(x - 32) - 10) / 3) ** 2 + ((y - 26) / 4) ** 2 <= 1
        mouth = (abs(x - 32) < 11) & (abs(y - 45 + .037 * (x - 32)**2) < 1.6)
        rgb[eyes | mouth] *= .16
        return rgb * rng.uniform(.84, 1.1) + rng.normal(0, .034, rgb.shape)

    real = [face() for _ in range(150)]
    board = ((X // 2 + Y // 2) % 2) * 2 - 1
    datasets = []
    for family in FAMILIES:
        altered = []
        for _ in range(150):
            a = face()
            if family == "Ring":
                a += .30 * (abs(R - 22) <= 1.25)[..., None]
            elif family == "Blur":
                a = .72 * a + .28 * cv2.GaussianBlur(a, (0, 0), 2.2) + [.03, 0, -.03]
            else:
                a[10:54, 10:54] += .35 * board[10:54, 10:54, None]
            altered.append(a)
        datasets.append(np.rint(np.clip(real + altered, 0, 1) * 255).astype('uint8'))
    return datasets


def features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    power = np.log1p(abs(np.fft.fft2(gray)) ** 2)
    spectrum = np.bincount(BINS, power.ravel()) / COUNTS
    pixels = image.reshape(-1, 3)
    return np.concatenate((HOG.compute(gray).ravel(), spectrum,
                           pixels.mean(0), pixels.std(0)))


DATA = drawings()


@lru_cache(None)
def descriptors(family):
    return np.stack([features(a) for a in DATA[family]])


@lru_cache(None)
def split(seed):
    # Align shared unaltered images so no training example leaks across families.
    return train_test_split(np.arange(300), stratify=LABELS, test_size=90, random_state=seed)


@lru_cache(None)
def train(source, seed):
    indices, _ = split(seed)
    x = descriptors(source)[indices]
    scaler = StandardScaler().fit(x)
    # sklearn 1.10 uses alpha = 1 / C for the same L2 penalty.
    clf = LogisticRegression(alpha=10, max_iter=1000).fit(scaler.transform(x), LABELS[indices])
    w = clf.coef_.ravel() / scaler.scale_
    return w, clf.intercept_[0] - scaler.mean_ @ w


def masks(a, fill, erased):
    color = np.rint(a.reshape(-1, 3).mean(0)).astype('uint8') if fill == 'mean' else 0
    return np.where(erased[:, PATCH, None], color, a)


def batch(images):
    return np.stack([features(x) for x in images])


def explain(source, target, seed, index, budget, fill):
    a = DATA[target][index]
    w, bias = train(source, seed)
    logit = features(a) @ w + bias
    sign = 1 if logit >= 0 else -1
    p = expit(abs(logit))
    # Subtract complementary probabilities to retain distinctions near one.
    scores = expit(-sign * (batch(masks(a, fill, SINGLE)) @ w + bias)) - expit(-abs(logit))
    order = np.argsort(-scores, kind='stable')
    rng = np.random.default_rng([seed, target, index])
    ranks = np.stack([order] + [rng.permutation(64) for _ in range(5)])
    selected = np.argsort(ranks) < BUDGETS[budget]
    variants = masks(a, fill, np.vstack((~selected, selected)))
    keep, erase = np.split(expit(sign * (batch(variants) @ w + bias)), 2)
    f = (keep - erase) / 2
    return dict(index=int(index), actual=int(LABELS[index]), predicted=int(sign > 0),
                confidence=float(p), keep=float(keep[0]), erase=float(erase[0]),
                comp=float(p - erase[0]), suff=float(p - keep[0]),
                faith=float(f[0]), random=float(f[1:].mean()),
                scores=scores.tolist(), selected=order[:BUDGETS[budget]].tolist()), (a, variants[0], variants[6])


def shift(base, test):
    drop = base['faith'] - test['faith']
    loss = base['accuracy'] - test['accuracy']
    return dict(cgfd=drop, delta=loss,
                fadi=drop / max(base['faith'], .05) - loss / max(base['accuracy'] - .5, .05))
