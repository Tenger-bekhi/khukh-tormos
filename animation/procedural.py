"""Storyboard-ийн үзэгдлүүдийг кодоор зурах (AI зураг ашиглахгүй).

Үзэгдэл бүр make_*(W, H) -> render(t, fx=()) функц буцаана; float32 BGR [0..1].
Хөдөлгөөнгүй давхаргуудыг нэг удаа зурж будгийн хэв маягт оруулаад,
кадр бүрт параллакс, нар, туяа, дүрс, бөөмсөөр хөдөлгөөн нэмнэ.
"""
import math

import cv2
import numpy as np


# ----------------------------------------------------------------- utils
def rgb(h):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return np.array([b, g, r], np.float32)


def vgrad(W, H, stops):
    """stops: [(y_frac, '#hex'), ...] -> босоо градиент."""
    ys = np.linspace(0, 1, H)
    cols = np.stack([np.interp(ys, [s[0] for s in stops], [rgb(s[1])[c] for s in stops]) for c in range(3)], -1)
    return np.repeat(cols[:, None, :], W, axis=1).astype(np.float32)


def noise1d(n, seed, octaves=((6, 1.0), (14, 0.45), (40, 0.18), (110, 0.07))):
    r = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    out = np.zeros(n)
    for k, a in octaves:
        pts = r.uniform(-1, 1, k + 1)
        out += a * np.interp(x, np.linspace(0, 1, k + 1), pts)
    return out


def noise2d(W, H, seed, scale=64):
    r = np.random.default_rng(seed)
    out = np.zeros((H, W), np.float32)
    amp = 1.0
    s = scale
    while s >= 2:
        small = r.standard_normal((H // s + 2, W // s + 2)).astype(np.float32)
        out += amp * cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        amp *= 0.5
        s //= 2
    return out / 2.0


def ridge_mask(W, H, base, amp, seed, sharp=False):
    n = noise1d(W, seed)
    if sharp:
        n = np.sign(n) * np.abs(n) ** 0.7
    top = (base - amp * n) * H
    ys = np.arange(H)[:, None]
    m = np.clip((ys - top[None, :]) / 2.0, 0, 1).astype(np.float32)
    return m, top


def over(dst, col, mask):
    """col: (3,) эсвэл (H,W,3), mask: (H,W)."""
    m = mask[..., None] if mask.ndim == 2 else mask
    return dst * (1 - m) + col * m


def glow(W, H, cx, cy, r):
    ys, xs = np.ogrid[0:H, 0:W]
    d2 = ((xs - cx) ** 2 + (ys - cy) ** 2) / float(r * r)
    return np.exp(-d2).astype(np.float32)


def disc(W, H, cx, cy, r, soft=1.5):
    ys, xs = np.ogrid[0:H, 0:W]
    d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    return np.clip((r - d) / soft + 0.5, 0, 1).astype(np.float32)


class Rays:
    def __init__(self, W, H):
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xs, self.ys, self.W, self.H = xs, ys, W, H

    def __call__(self, cx, cy, t, n=18, spread=1.0, speed=0.08):
        ang = np.arctan2(self.ys - cy, self.xs - cx)
        d = np.sqrt((self.xs - cx) ** 2 + (self.ys - cy) ** 2) / self.H
        r = (0.5 + 0.5 * np.cos(ang * n + t * speed * 3)) ** 5 * (0.55 + 0.45 * np.cos(ang * 7 - t * speed * 2))
        inner = np.clip((d * self.H - self.W * 0.09) / (self.W * 0.08), 0, 1)
        return (r * inner * np.exp(-d * 1.4 / spread)).astype(np.float32)


def painterly(img, strength=1.0, seed=0):
    """Тосон будгийн мэдрэмж: ирмэг хадгалсан зөөлрүүлэлт + бийрийн ширхэг."""
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    st = cv2.edgePreservingFilter(u8, flags=cv2.RECURS_FILTER, sigma_s=30, sigma_r=0.25).astype(np.float32) / 255
    H, W = img.shape[:2]
    r = np.random.default_rng(seed)
    # чиглэлтэй бийрийн зураас
    streak = r.standard_normal((H, W)).astype(np.float32)
    streak = cv2.GaussianBlur(streak, (0, 0), sigmaX=6, sigmaY=1.2)
    streak2 = cv2.GaussianBlur(r.standard_normal((H, W)).astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=5)
    tex = 1 + 0.09 * strength * (streak * 2.2 + streak2 * 1.4)
    return np.clip(st * tex[..., None], 0, 1)


def canvas_texture(W, H, seed=42):
    n = noise2d(W, H, seed, 4)
    return (1 + 0.03 * n)[..., None].astype(np.float32)


def lerp(a, b, u):
    return a + (b - a) * u


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------- figures
def limb(img, p0, ang, length, width, col):
    """ang: градус, 0 = доош, 90 = урагш (баруун тийш)."""
    a = math.radians(ang)
    p1 = (p0[0] + math.sin(a) * length, p0[1] + math.cos(a) * length)
    cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, int(width), cv2.LINE_AA)
    cv2.circle(img, (int(p1[0]), int(p1[1])), int(width / 2), col, -1, cv2.LINE_AA)
    return p1


def stick_figure(mask, x, y, sc, pose, col=1.0):
    """Хүний дүрс (хажуу/урдаас). pose: torso, neck, ua_l, fa_l, ua_r, fa_r, th_l, sh_l, th_r, sh_r (градус)."""
    hip = (x, y)
    # хөл
    for s in ("l", "r"):
        k = limb(mask, hip, pose["th_" + s], 95 * sc, 30 * sc, col)
        limb(mask, k, pose["sh_" + s], 95 * sc, 24 * sc, col)
    # их бие (0=дээш)
    ta = math.radians(pose["torso"])
    sh = (hip[0] + math.sin(ta) * 130 * sc, hip[1] - math.cos(ta) * 130 * sc)
    cv2.line(mask, (int(hip[0]), int(hip[1])), (int(sh[0]), int(sh[1])), col, int(46 * sc), cv2.LINE_AA)
    na = math.radians(pose.get("neck", pose["torso"]))
    head = (sh[0] + math.sin(na) * 42 * sc, sh[1] - math.cos(na) * 42 * sc)
    cv2.circle(mask, (int(head[0]), int(head[1])), int(27 * sc), col, -1, cv2.LINE_AA)
    # гар
    for s in ("l", "r"):
        e = limb(mask, sh, pose["ua_" + s], 70 * sc, 20 * sc, col)
        limb(mask, e, pose["fa_" + s], 66 * sc, 16 * sc, col)
    return head


def pose_lerp(a, b, u):
    return {k: lerp(a[k], b[k], u) for k in a}


def pose_seq(seq, t):
    """seq: [(t, pose), ...] -> smoothstep завсар."""
    if t <= seq[0][0]:
        return seq[0][1]
    for (t0, p0), (t1, p1) in zip(seq, seq[1:]):
        if t <= t1:
            return pose_lerp(p0, p1, smooth((t - t0) / (t1 - t0)))
    return seq[-1][1]


def deel_figure(img, x, y, sc, robe, sash, hat="#d9a36b", sway=0.0, back=True, raise_arms=0.0):
    """Ардаас харсан дээлтэй хүн (хувцас өнгөтэй, будгийн хэв маяг)."""
    H, W = img.shape[:2]
    lay = np.zeros((H, W, 3), np.float32)
    m = np.zeros((H, W), np.float32)
    top = y - 250 * sc
    dx = sway * 6 * sc
    body = np.array([[x - 48 * sc + dx, top + 40 * sc], [x + 48 * sc + dx, top + 40 * sc],
                     [x + 78 * sc, y], [x - 78 * sc, y]], np.int32)
    cv2.fillPoly(m, [body], 1.0, cv2.LINE_AA)
    lay[:] = rgb(robe)
    img[:] = over(img, lay, m)
    # бүс
    ms = np.zeros((H, W), np.float32)
    cv2.rectangle(ms, (int(x - 62 * sc + dx * 0.6), int(top + 120 * sc)), (int(x + 62 * sc + dx * 0.6), int(top + 142 * sc)), 1.0, -1)
    ms *= m
    img[:] = over(img, rgb(sash), ms)
    # гар
    ma = np.zeros((H, W), np.float32)
    for s in (-1, 1):
        shp = (x + s * 44 * sc + dx, top + 52 * sc)
        ang = s * (20 + 150 * raise_arms)
        e = limb(ma, shp, ang, 80 * sc, 30 * sc, 1.0)
        limb(ma, e, s * (10 + 165 * raise_arms), 70 * sc, 26 * sc, 1.0)
    img[:] = over(img, rgb(robe) * 0.9, ma)
    # гутал
    mb = np.zeros((H, W), np.float32)
    for s in (-1, 1):
        cv2.ellipse(mb, (int(x + s * 34 * sc), int(y + 6 * sc)), (int(26 * sc), int(14 * sc)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    img[:] = over(img, rgb("#3b2a22"), mb)
    # үслэг малгай
    mh = np.zeros((H, W), np.float32)
    cv2.circle(mh, (int(x + dx * 1.2), int(top + 5 * sc)), int(52 * sc), 1.0, -1, cv2.LINE_AA)
    mh = cv2.GaussianBlur(mh, (0, 0), 2.5 * sc)
    img[:] = over(img, rgb(hat), mh)
    # сүүдэр ба тойм гэрэл
    return img


# ----------------------------------------------------------------- scenes
def make_sunrise(W, H):
    rays = Rays(W, H)
    sky_a = vgrad(W, H, [(0, "#1c2748"), (0.35, "#4a5a8a"), (0.55, "#d98a5a"), (0.62, "#f4c27a"), (1, "#f4c27a")])
    sky_b = vgrad(W, H, [(0, "#4e79b8"), (0.35, "#8fb2d8"), (0.55, "#f2cf9a"), (0.62, "#fde6b0"), (1, "#fde6b0")])
    layers = []
    for base, amp, seed, col, snow in ((0.50, 0.10, 11, "#8a94b8", True), (0.58, 0.08, 12, "#5b6690", True),
                                       (0.70, 0.05, 13, "#e8eef6", False)):
        m, top = ridge_mask(W, H, base, amp, seed, sharp=False)
        c = np.zeros((H, W, 3), np.float32) + rgb(col)
        if snow:
            ys = np.arange(H)[:, None]
            cap = np.clip(1 - (ys - top[None, :]) / (0.05 * H), 0, 1) ** 1.5
            shade = noise2d(W, H, seed, 32) * 0.5 + 0.5
            c = c * (1 - cap[..., None]) + rgb("#f3f1f5") * cap[..., None] * (0.85 + 0.15 * shade[..., None])
        else:
            c = c * (0.92 + 0.08 * (noise2d(W, H, seed, 16)[..., None]))
        layers.append((painterly(c, 0.8, seed), m))
    mist = np.clip(noise2d(W, H, 77, 128) * 0.5 + 0.5, 0, 1)
    birds = np.random.default_rng(3).uniform(0, 1, (6, 3))

    def render(t, fx=()):
        u = smooth(t / 9.0)
        f = sky_a * (1 - u) + sky_b * u
        sy = H * (0.56 - 0.16 * u)
        sx = W * 0.5
        f = f + glow(W, H, sx, sy, W * 0.55)[..., None] * (0.35 + 0.25 * u) * rgb("#ffd79a")
        f = over(f, rgb("#fff6dc"), disc(W, H, sx, sy, W * 0.07))
        for i, (lay, m) in enumerate(layers):
            shift = int((i + 1) * 6 * t)
            f = over(f, np.roll(lay, -shift, 1), np.roll(m, -shift, 1))
            if i == 1:
                f = f + (1 - f) * (mist[..., None] * 0.25 * (0.6 + 0.4 * math.sin(t * 0.4)))
        r = rays(sx, sy, t)[..., None]
        f = f + r * (0.18 + 0.22 * u) * rgb("#ffe2a8")
        # шувууд
        bl = np.zeros((H, W), np.float32)
        for bx, by, ph in birds:
            x = (bx * W + t * 60) % W
            y = by * H * 0.3 + 0.1 * H + math.sin(t + ph * 6) * 10
            wv = 10 * math.sin(t * 9 + ph * 6)
            pts = np.array([[x - 18, y - wv], [x, y], [x + 18, y - wv]], np.int32)
            cv2.polylines(bl, [pts], False, 1.0, 3, cv2.LINE_AA)
        f = over(f, rgb("#2a2a3a"), bl * 0.8)
        return f

    return render


def make_orbit(W, H):
    r = np.random.default_rng(5)
    bg = vgrad(W, H, [(0, "#04060f"), (0.5, "#0b1230"), (1, "#05070f")])
    stars = np.zeros((H, W), np.float32)
    for _ in range(900):
        cv2.circle(stars, (int(r.uniform(0, W)), int(r.uniform(0, H))), int(r.choice([1, 1, 1, 2])), float(r.uniform(0.3, 1)), -1)
    stars = cv2.GaussianBlur(stars, (0, 0), 0.7)
    neb = np.clip(noise2d(W, H, 8, 256) * 0.5 + 0.5, 0, 1) ** 2
    bg = bg + neb[..., None] * rgb("#3a2a6a") * 0.35
    earth_tex = np.clip(noise2d(256, 256, 9, 32) * 0.5 + 0.5, 0, 1)
    cx, cy = W * 0.5, H * 0.42

    def render(t, fx=()):
        f = bg + stars[..., None] * (0.7 + 0.3 * math.sin(t * 2))
        f = f + glow(W, H, cx, cy, W * 0.42)[..., None] * 0.55 * rgb("#ffb347")
        f = f + glow(W, H, cx, cy, W * 0.2)[..., None] * 0.8 * rgb("#ffe08a")
        f = over(f, rgb("#fff4d0"), disc(W, H, cx, cy, W * 0.11, 3))
        # тойрог зам
        orb = np.zeros((H, W), np.float32)
        a, b = W * 0.42, H * 0.12
        cv2.ellipse(orb, (int(cx), int(cy)), (int(a), int(b)), -12, 0, 360, 0.35, 2, cv2.LINE_AA)
        f = f + orb[..., None] * rgb("#9fb8ff")
        ang = t * 0.75 + 0.4
        ex = cx + a * math.cos(ang) * math.cos(math.radians(-12)) - b * math.sin(ang) * math.sin(math.radians(-12))
        ey = cy + a * math.cos(ang) * math.sin(math.radians(-12)) + b * math.sin(ang) * math.cos(math.radians(-12))
        behind = math.sin(ang) < -0.2 and abs(ex - cx) < W * 0.11
        er = W * 0.05 * (1 + 0.25 * math.sin(ang))
        if not behind:
            tex = cv2.resize(np.roll(earth_tex, int(t * 30), 1), (int(er * 2) + 2, int(er * 2) + 2))
            land = (tex > 0.55).astype(np.float32)
            col = rgb("#2f6fd1")[None, None] * (1 - land[..., None]) + rgb("#4f9a4a")[None, None] * land[..., None]
            ed = np.zeros((H, W, 3), np.float32)
            x0, y0 = int(ex - er), int(ey - er)
            h, w = col.shape[:2]
            ys0, xs0 = max(0, y0), max(0, x0)
            ys1, xs1 = min(H, y0 + h), min(W, x0 + w)
            ed[ys0:ys1, xs0:xs1] = col[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
            m = disc(W, H, ex, ey, er, 1.5)
            # нар руу харсан тал гэрэлтэй
            ys, xs = np.ogrid[0:H, 0:W]
            lx, ly = cx - ex, cy - ey
            ln = math.hypot(lx, ly) + 1e-6
            lit = np.clip(((xs - ex) * lx + (ys - ey) * ly) / (ln * er) * 0.9 + 0.35, 0.08, 1)
            f = over(f, ed * lit[..., None], m)
            f = f + glow(W, H, ex, ey, er * 1.4)[..., None] * 0.15 * rgb("#7fb2ff")
        return f

    return render


def make_india(W, H):
    rays = Rays(W, H)
    sky = vgrad(W, H, [(0, "#f1a65c"), (0.45, "#f8cf86"), (0.6, "#fde7b5"), (1, "#f8cf86")])
    layers = []
    for base, amp, seed, col in ((0.56, 0.08, 21, "#a9a47a"), (0.64, 0.07, 22, "#7e8a56"), (0.74, 0.06, 23, "#566b3a")):
        m, _ = ridge_mask(W, H, base, amp, seed)
        c = np.zeros((H, W, 3), np.float32) + rgb(col)
        c = c * (0.9 + 0.1 * noise2d(W, H, seed, 16)[..., None])
        layers.append((painterly(c, 0.9, seed), m))
    # хадан тавцан
    rock = np.zeros((H, W), np.float32)
    pts = np.array([[0, H * 0.80], [W * 0.18, H * 0.775], [W * 0.75, H * 0.78], [W, H * 0.80], [W, H], [0, H]], np.int32)
    cv2.fillPoly(rock, [pts], 1.0, cv2.LINE_AA)
    rock_c = painterly(np.zeros((H, W, 3), np.float32) + rgb("#6a4a34") * (0.85 + 0.15 * noise2d(W, H, 24, 8)[..., None]), 1.2, 24)
    mist = np.clip(noise2d(W, H, 25, 128) * 0.5 + 0.5, 0, 1)
    Pn = dict(torso=0, neck=0, ua_l=25, fa_l=150, ua_r=-25, fa_r=-150, th_l=4, sh_l=4, th_r=-4, sh_r=-4)
    Pu = dict(torso=-12, neck=-25, ua_l=170, fa_l=175, ua_r=-170, fa_r=-175, th_l=3, sh_l=3, th_r=-3, sh_r=-3)
    Pf = dict(torso=105, neck=150, ua_l=10, fa_l=5, ua_r=-10, fa_r=-5, th_l=4, sh_l=4, th_r=-4, sh_r=-4)
    seq = [(0, Pn), (1.4, Pn), (2.6, Pu), (3.6, Pu), (4.8, Pf), (5.8, Pf), (6.8, Pu), (7.6, Pn), (8.5, Pn)]
    cx, cy = W * 0.5, H * 0.48

    def render(t, fx=()):
        f = sky.copy()
        f = f + glow(W, H, cx, cy, W * 0.6)[..., None] * 0.35 * rgb("#ffcf7a")
        f = over(f, rgb("#fff1cf"), disc(W, H, cx, cy, W * 0.16, 2))
        for i, (lay, m) in enumerate(layers):
            s = int((i + 1) * 4 * t)
            f = over(f, np.roll(lay, -s, 1), np.roll(m, -s, 1))
        f = f + (1 - f) * mist[..., None] * 0.18
        f = over(f, rock_c, rock)
        fig = np.zeros((H, W), np.float32)
        p = pose_seq(seq, t % 8.5)
        sc = W / 1080 * 1.5
        stick_figure(fig, W * 0.5, H * 0.78 - 185 * sc, sc, p)
        fig = cv2.GaussianBlur(fig, (0, 0), 1.2)
        # ард нартай тул хар дүрс, ирмэгтээ алтан гэрэлтэй
        rim = np.clip(fig - cv2.erode(fig, np.ones((7, 7), np.uint8)), 0, 1)
        f = over(f, rgb("#2b1a14"), fig)
        f = f + rim[..., None] * rgb("#ffd79a") * 0.8
        f = f + rays(cx, cy, t)[..., None] * 0.28 * rgb("#ffe0a0")
        return f

    return render


def make_china(W, H):
    sky = vgrad(W, H, [(0, "#cfd8cf"), (0.5, "#eef0e4"), (1, "#c9d3c2")])
    layers = []
    r = np.random.default_rng(31)
    for li, (col, yb, n, hmin, hmax) in enumerate(((
            "#b5c2b2", 0.62, 7, 0.18, 0.30), ("#8ea08c", 0.72, 6, 0.22, 0.34), ("#5e745e", 0.86, 4, 0.25, 0.38))):
        m = np.zeros((H, W), np.float32)
        for _ in range(n):
            x = r.uniform(-0.05, 1.05) * W
            w = r.uniform(0.10, 0.2) * W
            h = r.uniform(hmin, hmax) * H
            top = yb * H - h
            pts = np.array([[x - w / 2, yb * H + 40], [x - w * 0.42, top + w * 0.25], [x - w * 0.2, top],
                            [x + w * 0.2, top + w * 0.05], [x + w * 0.42, top + w * 0.3], [x + w / 2, yb * H + 40]], np.int32)
            cv2.fillPoly(m, [pts], 1.0, cv2.LINE_AA)
        m[int(yb * H):] = 1.0
        m = cv2.GaussianBlur(m, (0, 0), 3)
        c = np.zeros((H, W, 3), np.float32) + rgb(col)
        c = c * (0.85 + 0.15 * noise2d(W, H, 30 + li, 16)[..., None])
        layers.append((painterly(c, 1.0, 30 + li), m))
    # нарс мод (ойрын хадан дээр)
    pine = np.zeros((H, W), np.float32)
    for px, s in ((W * 0.12, 1.0), (W * 0.86, 0.8)):
        base = H * 0.88
        cv2.line(pine, (int(px), int(base)), (int(px + 20 * s), int(base - 300 * s)), 1.0, int(14 * s), cv2.LINE_AA)
        for k in range(5):
            yy = base - 120 * s - k * 45 * s
            cv2.ellipse(pine, (int(px + 20 * s + (k % 2) * 30 * s), int(yy)), (int(110 * s - k * 12 * s), int(22 * s)), -8, 0, 360, 1.0, -1, cv2.LINE_AA)
    # Инь-Ян
    R = int(W * 0.27)
    yy_img = np.zeros((2 * R + 4, 2 * R + 4), np.float32)
    c0 = R + 2
    cv2.circle(yy_img, (c0, c0), R, 1.0, -1, cv2.LINE_AA)
    blk = np.zeros_like(yy_img)
    cv2.ellipse(blk, (c0, c0), (R, R), 0, 90, 270, 1.0, -1, cv2.LINE_AA)
    cv2.circle(blk, (c0, c0 - R // 2), R // 2, 0.0, -1, cv2.LINE_AA)
    cv2.circle(blk, (c0, c0 + R // 2), R // 2, 1.0, -1, cv2.LINE_AA)
    cv2.circle(blk, (c0, c0 - R // 2), R // 7, 1.0, -1, cv2.LINE_AA)
    cv2.circle(blk, (c0, c0 + R // 2), R // 7, 0.0, -1, cv2.LINE_AA)
    blk *= yy_img
    mist = [np.clip(noise2d(W, H, 35 + i, 128) * 0.6 + 0.4, 0, 1) for i in range(2)]
    ledge = np.zeros((H, W), np.float32)
    ly = H * 0.60 + 185 * W / 1080 * 1.1
    cv2.fillPoly(ledge, [np.array([[W * 0.22, ly + 10], [W * 0.32, ly - 8], [W * 0.68, ly - 6], [W * 0.8, ly + 14],
                                   [W * 0.7, H * 0.78], [W * 0.56, H], [W * 0.44, H], [W * 0.3, H * 0.78]], np.int32)], 1.0, cv2.LINE_AA)
    ledge_c = painterly(np.zeros((H, W, 3), np.float32) + rgb("#4c5a4a") * (0.8 + 0.2 * noise2d(W, H, 38, 8)[..., None]), 1.2, 38)
    P1 = dict(torso=0, neck=0, ua_l=60, fa_l=100, ua_r=-60, fa_r=-100, th_l=14, sh_l=8, th_r=-14, sh_r=-8)
    P2 = dict(torso=0, neck=-5, ua_l=120, fa_l=150, ua_r=-120, fa_r=-150, th_l=18, sh_l=4, th_r=-18, sh_r=-4)
    P3 = dict(torso=0, neck=0, ua_l=35, fa_l=80, ua_r=-35, fa_r=-80, th_l=14, sh_l=8, th_r=-14, sh_r=-8)
    seq = [(0, P3), (2, P1), (4, P2), (6, P1), (8, P3), (9, P3)]

    def render(t, fx=()):
        f = sky.copy()
        f = f + glow(W, H, W * 0.72, H * 0.16, W * 0.5)[..., None] * 0.25 * rgb("#fff2c8")
        f = over(f, rgb("#fffaf0"), disc(W, H, W * 0.72, H * 0.16, W * 0.06, 3))
        # Инь-Ян тэнгэрт, мананд уусан эргэлдэнэ
        M = cv2.getRotationMatrix2D((c0, c0), -t * 12, 1.0)
        wm = cv2.warpAffine(yy_img, M, yy_img.shape[::-1])
        wb = cv2.warpAffine(blk, M, blk.shape[::-1])
        y0, x0 = int(H * 0.28 - c0), int(W * 0.5 - c0)
        full_m = np.zeros((H, W), np.float32)
        full_b = np.zeros((H, W), np.float32)
        full_m[y0:y0 + wm.shape[0], x0:x0 + wm.shape[1]] = wm
        full_b[y0:y0 + wb.shape[0], x0:x0 + wb.shape[1]] = wb
        a = 0.28 + 0.06 * math.sin(t)
        f = f * (1 - full_m[..., None] * a) + full_m[..., None] * a * (
            rgb("#fbfbf6") * (1 - full_b[..., None]) + rgb("#5b6b66") * full_b[..., None])
        for i, (lay, m) in enumerate(layers):
            s = int((i + 1) * 3 * t)
            f = over(f, np.roll(lay, -s, 1), np.roll(m, -s, 1))
            if i < 2:
                ms = np.roll(mist[i], int(t * 25 * (i + 1)), 1)
                f = f + (rgb("#f4f6f0") - f) * (ms[..., None] * (0.35 - i * 0.1))
        f = over(f, rgb("#2f3d30"), cv2.GaussianBlur(pine, (0, 0), 1.2))
        sc = W / 1080 * 1.1
        hip_y = H * 0.60
        feet = hip_y + 185 * sc
        f = over(f, ledge_c, ledge)
        fig = np.zeros((H, W), np.float32)
        p = pose_seq(seq, t % 9)
        stick_figure(fig, W * 0.5, hip_y, sc, p)
        fig = cv2.GaussianBlur(fig, (0, 0), 1.0)
        f = over(f, rgb("#f3f1ea"), fig)
        f = over(f, rgb("#27344a"), fig * np.clip((np.arange(H)[:, None] - (hip_y - 8)) / 16, 0, 1) *
                 (np.arange(H)[:, None] < hip_y + 12))
        return f

    return render


def make_japan(W, H):
    sky = vgrad(W, H, [(0, "#6d6fa8"), (0.3, "#d99ab0"), (0.5, "#f7c99a"), (0.56, "#fde3b8"), (1, "#fde3b8")])
    sea_top = int(H * 0.56)
    sea = vgrad(W, H, [(0, "#3e4f7a"), (0.56, "#cf9e96"), (0.7, "#6a6e92"), (1, "#2d3658")])
    clouds = np.clip(noise2d(W, H, 41, 128) * 0.7 + 0.3, 0, 1) ** 2
    clouds[sea_top - 60:] = 0
    # Торий
    tor = np.zeros((H, W), np.float32)
    cx = W * 0.5
    base = H * 0.80
    top = H * 0.50
    for s in (-1, 1):
        px = cx + s * W * 0.2
        pts = np.array([[px - 22, base], [px + 22, base], [px + 16, top], [px - 16, top]], np.int32)
        cv2.fillPoly(tor, [pts], 1.0, cv2.LINE_AA)
    cv2.rectangle(tor, (int(cx - W * 0.27), int(top + 50)), (int(cx + W * 0.27), int(top + 78)), 1.0, -1)
    curve = np.array([[cx - W * 0.36, top - 40], [cx - W * 0.2, top - 10], [cx, top - 4], [cx + W * 0.2, top - 10],
                      [cx + W * 0.36, top - 40], [cx + W * 0.33, top - 2], [cx, top + 26], [cx - W * 0.33, top - 2]], np.int32)
    cv2.fillPoly(tor, [curve], 1.0, cv2.LINE_AA)
    cv2.rectangle(tor, (int(cx - 14), int(top + 20)), (int(cx + 14), int(top + 60)), 1.0, -1)
    tor = cv2.GaussianBlur(tor, (0, 0), 1.0)
    tor_c = painterly(np.zeros((H, W, 3), np.float32) + rgb("#c23b22") * (0.85 + 0.15 * noise2d(W, H, 42, 8)[..., None]), 1.2, 42)
    # Аматэрасү — гэрлийн дүрс
    am = np.zeros((H, W), np.float32)
    ax, ay = W * 0.5, H * 0.22
    cv2.ellipse(am, (int(ax), int(ay)), (int(W * 0.05), int(W * 0.065)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    robe = np.array([[ax - W * 0.06, ay + W * 0.08], [ax + W * 0.06, ay + W * 0.08], [ax + W * 0.28, ay + H * 0.24],
                     [ax - W * 0.28, ay + H * 0.24]], np.int32)
    cv2.fillPoly(am, [robe], 0.8, cv2.LINE_AA)
    for s in (-1, 1):
        pts = np.array([[ax + s * W * 0.05, ay + W * 0.1], [ax + s * W * 0.42, ay + H * 0.02],
                        [ax + s * W * 0.45, ay + H * 0.05], [ax + s * W * 0.08, ay + W * 0.18]], np.int32)
        cv2.fillPoly(am, [pts], 0.6, cv2.LINE_AA)
    am = cv2.GaussianBlur(am, (0, 0), 14)
    halo = glow(W, H, ax, ay, W * 0.16)

    def render(t, fx=()):
        f = sky.copy()
        f = f + (1 - f) * clouds[..., None] * 0.35
        u = smooth(t / 7.0)
        sy = sea_top + W * 0.06 - u * W * 0.2
        sx = W * 0.5
        f = f + glow(W, H, sx, sy, W * 0.5)[..., None] * 0.4 * rgb("#ffd6a0")
        f = over(f, rgb("#fff3d6"), disc(W, H, sx, sy, W * 0.1, 2))
        aa = 0.35 * smooth((t - 1) / 3)
        f = f + (am[..., None] * aa + halo[..., None] * aa * 0.6) * rgb("#fff0d0")
        # тэнгис
        ys, xs = np.mgrid[sea_top:H, 0:W].astype(np.float32)
        wav = np.sin(xs * 0.03 + t * 2 + ys * 0.1) * np.sin(ys * 0.35 - t * 1.5)
        sea_part = sea[sea_top:].copy()
        col = np.exp(-((xs - sx) / (W * 0.08 + (ys - sea_top) * 0.25)) ** 2)
        glint = np.clip(col * (0.5 + 0.5 * wav), 0, 1) ** 2
        sea_part = sea_part + glint[..., None] * rgb("#fff0c8") * 0.8
        sea_part = sea_part * (0.95 + 0.05 * wav[..., None])
        f[sea_top:] = sea_part
        # торийн тусгал
        refl = np.flipud(tor[int(2 * base - H):int(base)]) if int(2 * base - H) >= 0 else None
        if refl is not None:
            rh = refl.shape[0]
            off = (np.sin(np.arange(rh) * 0.25 + t * 3) * 6).astype(np.int32)
            rr = np.zeros_like(refl)
            for i in range(0, rh, 2):
                rr[i:i + 2] = np.roll(refl[i:i + 2], off[i], 1)
            tgt = f[int(base):int(base) + rh]
            f[int(base):int(base) + rh] = over(tgt, rgb("#7a2a22"), rr[:tgt.shape[0]] * 0.45)
        f = over(f, tor_c, tor)
        return f

    return render


def make_egypt(W, H):
    rays = Rays(W, H)
    sky = vgrad(W, H, [(0, "#d98a3c"), (0.4, "#f3c27a"), (0.55, "#fbe0a8"), (1, "#e8b26a")])
    f0 = sky.copy()
    # элсэн манхан
    for base, amp, seed, col in ((0.66, 0.02, 51, "#e0aa62"), (0.74, 0.03, 52, "#c98f4d"), (0.86, 0.03, 53, "#b77b3e")):
        m, _ = ridge_mask(W, H, base, amp, seed)
        f0 = over(f0, rgb(col) * (0.92 + 0.08 * noise2d(W, H, seed, 16)[..., None]), m)
    # пирамидууд (гэрэл/сүүдэр талтай)
    for px, py, pw, ph in ((W * 0.62, H * 0.70, W * 0.34, H * 0.2), (W * 0.32, H * 0.71, W * 0.24, H * 0.14),
                           (W * 0.85, H * 0.69, W * 0.14, H * 0.08)):
        apex = (px, py - ph)
        left = np.array([[px - pw, py], apex, [px + pw * 0.15, py]], np.int32)
        right = np.array([[px + pw * 0.15, py], apex, [px + pw, py]], np.int32)
        ml = np.zeros((H, W), np.float32)
        mr = np.zeros((H, W), np.float32)
        cv2.fillPoly(ml, [left], 1.0, cv2.LINE_AA)
        cv2.fillPoly(mr, [right], 1.0, cv2.LINE_AA)
        f0 = over(f0, rgb("#f2c57c"), ml)
        f0 = over(f0, rgb("#a8733f"), mr)
    # далдуу мод
    pm = np.zeros((H, W), np.float32)
    for px, s in ((W * 0.1, 1.0), (W * 0.2, 0.75)):
        by = H * 0.78
        tx, ty = px + 30 * s, by - 330 * s
        cv2.line(pm, (int(px), int(by)), (int(tx), int(ty)), 1.0, int(16 * s), cv2.LINE_AA)
        for a in range(-150, 181, 40):
            ar = math.radians(a)
            ex, ey = tx + math.cos(ar) * 140 * s, ty + math.sin(ar) * 60 * s + 50 * s
            cv2.line(pm, (int(tx), int(ty)), (int(ex), int(ey)), 1.0, int(10 * s), cv2.LINE_AA)
    f0 = over(f0, rgb("#3b3a1f"), cv2.GaussianBlur(pm, (0, 0), 1.2))
    f0 = painterly(f0, 1.0, 50)
    # сүмийн багана (хоёр талд)
    col_m = np.zeros((H, W), np.float32)
    for x0, x1 in ((0, W * 0.12), (W * 0.88, W)):
        cv2.rectangle(col_m, (int(x0), 0), (int(x1), H), 1.0, -1)
    cv2.rectangle(col_m, (0, 0), (W, int(H * 0.05)), 1.0, -1)
    col_c = np.zeros((H, W, 3), np.float32) + rgb("#8a5a30") * (0.8 + 0.2 * noise2d(W, H, 54, 8)[..., None])
    glyph = np.zeros((H, W), np.float32)
    for x in (W * 0.06, W * 0.94):
        for k in range(6):
            y = H * 0.2 + k * H * 0.11
            if k % 2 == 0:  # анх
                cv2.ellipse(glyph, (int(x), int(y)), (14, 20), 0, 0, 360, 1.0, 4, cv2.LINE_AA)
                cv2.line(glyph, (int(x), int(y + 20)), (int(x), int(y + 70)), 1.0, 5)
                cv2.line(glyph, (int(x - 24), int(y + 30)), (int(x + 24), int(y + 30)), 1.0, 5)
            else:  # нар
                cv2.circle(glyph, (int(x), int(y + 30)), 18, 1.0, 4, cv2.LINE_AA)
                cv2.circle(glyph, (int(x), int(y + 30)), 4, 1.0, -1)
    col_c = over(col_c, rgb("#4a2e18"), glyph)
    col_c = painterly(col_c, 1.2, 55)
    dust = np.random.default_rng(56).uniform(0, 1, (120, 3))

    def render(t, fx=()):
        f = f0.copy()
        sx, sy = W * 0.5, H * 0.2
        f = f + glow(W, H, sx, sy, W * 0.6)[..., None] * 0.35 * rgb("#ffcf7a")
        # Ра — далавчтай нарны цагираг
        ra = np.zeros((H, W), np.float32)
        for s in (-1, 1):
            for k in range(5):
                pts = np.array([[sx + s * W * 0.08, sy - 10 + k * 14], [sx + s * (W * 0.32 - k * 30), sy - 40 + k * 20 + 6 * math.sin(t * 1.5)],
                                [sx + s * (W * 0.3 - k * 30), sy - 24 + k * 20 + 6 * math.sin(t * 1.5)], [sx + s * W * 0.08, sy + 8 + k * 14]], np.int32)
                cv2.fillPoly(ra, [pts], 1.0, cv2.LINE_AA)
        f = over(f, rgb("#c77a2c"), cv2.GaussianBlur(ra, (0, 0), 1.2) * 0.9)
        f = over(f, rgb("#fff0c0"), disc(W, H, sx, sy, W * 0.085, 2))
        f = over(f, rgb("#e0512a"), np.clip(disc(W, H, sx, sy, W * 0.095, 2) - disc(W, H, sx, sy, W * 0.085, 2), 0, 1))
        # сүм рүү тусах туяа
        rr = rays(sx, sy, t, n=10, spread=1.4)[..., None]
        f = f + rr * 0.35 * rgb("#ffe4a8")
        f = over(f, col_c, col_m)
        dl = np.zeros((H, W), np.float32)
        for dx, dy, ph in dust:
            x = (dx * W + math.sin(t * 0.5 + ph * 6) * 30) % W
            y = (dy * H - t * 20 * (0.5 + ph)) % H
            cv2.circle(dl, (int(x), int(y)), 2, 0.6 + 0.4 * math.sin(t * 3 + ph * 9), -1, cv2.LINE_AA)
        f = f + cv2.GaussianBlur(dl, (0, 0), 1.0)[..., None] * rays(sx, sy, t, n=10, spread=1.4)[..., None] * 1.5 * rgb("#fff0c0")
        return f

    return render


def make_steppe(W, H):
    rays = Rays(W, H)
    sky = vgrad(W, H, [(0, "#5a86c4"), (0.4, "#a9c4e2"), (0.56, "#f8dcaa"), (0.62, "#fdf0d0"), (1, "#eef2f8")])
    f0 = sky.copy()
    for base, amp, seed, col in ((0.55, 0.07, 61, "#8e9cc4"), (0.6, 0.05, 62, "#b4bfd8")):
        m, top = ridge_mask(W, H, base, amp, seed, sharp=True)
        ys = np.arange(H)[:, None]
        cap = np.clip(1 - (ys - top[None, :]) / (0.04 * H), 0, 1)
        c = rgb(col) * (1 - cap[..., None]) + rgb("#f6f4f6") * cap[..., None]
        f0 = over(f0, c, m)
    snow_m, _ = ridge_mask(W, H, 0.66, 0.012, 63)
    f0 = over(f0, rgb("#eef1f7") * (0.93 + 0.07 * noise2d(W, H, 64, 16)[..., None]), snow_m)
    # гэр
    gx, gy = W * 0.8, H * 0.665
    gm = np.zeros((H, W), np.float32)
    cv2.rectangle(gm, (int(gx - 70), int(gy - 60)), (int(gx + 70), int(gy)), 1.0, -1)
    cv2.fillPoly(gm, [np.array([[gx - 80, gy - 58], [gx, gy - 110], [gx + 80, gy - 58]], np.int32)], 1.0, cv2.LINE_AA)
    f0 = over(f0, rgb("#f4efe6"), gm)
    dm = np.zeros((H, W), np.float32)
    cv2.rectangle(dm, (int(gx - 14), int(gy - 40)), (int(gx + 14), int(gy)), 1.0, -1)
    f0 = over(f0, rgb("#c2552e"), dm)
    f0 = painterly(f0, 1.0, 60)
    snow = np.random.default_rng(65).uniform(0, 1, (140, 3))

    def render(t, fx=()):
        f = f0.copy()
        sx, sy = W * 0.5, H * (0.5 - 0.02 * t / 8)
        f = f + glow(W, H, sx, sy, W * 0.5)[..., None] * 0.35 * rgb("#ffd89a")
        f = over(f, rgb("#fff6dc"), disc(W, H, sx, sy, W * 0.06, 2))
        f = f + rays(sx, sy, t)[..., None] * 0.3 * rgb("#ffe2a8")
        sc = W / 1080 * 1.25
        for i, (x, robe, sash, s2) in enumerate(((W * 0.27, "#3f64a8", "#e0a53a", 1.0), (W * 0.5, "#8a7f86", "#e0a53a", 0.78),
                                                  (W * 0.73, "#7a3a3e", "#e0a53a", 1.0))):
            deel_figure(f, x, H * 0.9, sc * s2, robe, sash, sway=math.sin(t * 1.2 + i), raise_arms=0.0)
        sl = np.zeros((H, W), np.float32)
        for x0, y0, z in snow:
            x = (x0 * W + t * 90 * (0.5 + z)) % W
            y = (y0 * H + t * 60 * (0.5 + z)) % H
            cv2.circle(sl, (int(x), int(y)), int(1 + 3 * z), 0.8, -1, cv2.LINE_AA)
        f = f + (1 - f) * cv2.GaussianBlur(sl, (0, 0), 1.2)[..., None]
        return f

    return render


def make_offering(W, H):
    rays = Rays(W, H)
    sky = vgrad(W, H, [(0, "#4f7fc0"), (0.45, "#b6cce6"), (0.6, "#fbe6bd"), (1, "#eef2f8")])
    f0 = sky.copy()
    m, top = ridge_mask(W, H, 0.64, 0.05, 71, sharp=True)
    ys = np.arange(H)[:, None]
    cap = np.clip(1 - (ys - top[None, :]) / (0.04 * H), 0, 1)
    f0 = over(f0, rgb("#a3b0cf") * (1 - cap[..., None]) + rgb("#f4f3f6") * cap[..., None], m)
    sm, _ = ridge_mask(W, H, 0.74, 0.01, 72)
    f0 = over(f0, rgb("#edf1f7"), sm)
    f0 = painterly(f0, 0.9, 70)
    r = np.random.default_rng(73)
    grains = r.uniform(0, 1, (160, 4))
    drops = r.uniform(0, 1, (60, 3))

    def render(t, fx=()):
        f = f0.copy()
        sx, sy = W * 0.5, H * 0.26
        f = f + glow(W, H, sx, sy, W * 0.55)[..., None] * 0.4 * rgb("#ffd89a")
        f = over(f, rgb("#fff6dc"), disc(W, H, sx, sy, W * 0.07, 2))
        f = f + rays(sx, sy, t)[..., None] * 0.35 * rgb("#ffe2a8")
        lift = smooth(t / 3.0)
        by = H * (0.78 - 0.14 * lift)
        bx = W * 0.5
        # ханцуй, гар
        arm = np.zeros((H, W), np.float32)
        hand = np.zeros((H, W), np.float32)
        for s in (-1, 1):
            p0 = (bx + s * W * 0.42, H * 1.05)
            p1 = (bx + s * W * 0.13, by + 40)
            cv2.line(arm, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 1.0, int(W * 0.16), cv2.LINE_AA)
            cv2.ellipse(hand, (int(bx + s * W * 0.1), int(by + 30)), (int(W * 0.06), int(W * 0.04)), s * 30, 0, 360, 1.0, -1, cv2.LINE_AA)
        arm = cv2.GaussianBlur(arm, (0, 0), 1.5)
        f = over(f, rgb("#2f4f8f") * (0.9 + 0.1 * noise2d(W, H, 74, 8)[..., None]), arm)
        # хадаг
        kh = np.zeros((H, W), np.float32)
        for s in (-1, 1):
            xs_ = bx + s * W * 0.12
            pts = [(xs_ + math.sin(k * 0.4 + t * 2) * 12, by + 40 + k * 22) for k in range(14)]
            for a, b in zip(pts, pts[1:]):
                cv2.line(kh, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1.0, 42, cv2.LINE_AA)
        f = over(f, rgb("#5aa7e0"), cv2.GaussianBlur(kh, (0, 0), 1.2) * 0.9)
        f = over(f, rgb("#e7b48e"), cv2.GaussianBlur(hand, (0, 0), 1.2))
        # аяга
        bowl = np.zeros((H, W), np.float32)
        cv2.ellipse(bowl, (int(bx), int(by)), (int(W * 0.15), int(W * 0.1)), 0, 0, 180, 1.0, -1, cv2.LINE_AA)
        cv2.ellipse(bowl, (int(bx), int(by)), (int(W * 0.15), int(W * 0.03)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        f = over(f, rgb("#f4f1ec"), bowl)
        rim = np.zeros((H, W), np.float32)
        cv2.ellipse(rim, (int(bx), int(by)), (int(W * 0.15), int(W * 0.03)), 0, 0, 360, 1.0, 5, cv2.LINE_AA)
        f = over(f, rgb("#3f7fc8"), rim * 0.7)
        milk = np.zeros((H, W), np.float32)
        cv2.ellipse(milk, (int(bx), int(by)), (int(W * 0.13), int(W * 0.022)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        f = over(f, rgb("#fffdf6"), milk)
        # сүүн цацал (3 сек-ээс хойш)
        dl = np.zeros((H, W), np.float32)
        if t > 3.2:
            for dx, dz, ph in drops:
                u = ((t - 3.2) * 0.6 + ph) % 1.0
                x = bx + (dx - 0.5) * W * 0.5 * u
                y = by - u * H * 0.35 + (u ** 2) * H * 0.2
                cv2.circle(dl, (int(x), int(y)), int(3 + 4 * dz), (1 - u), -1, cv2.LINE_AA)
        f = over(f, rgb("#ffffff"), cv2.GaussianBlur(dl, (0, 0), 1.2))
        # арвай будаа салхинд
        gl = np.zeros((H, W), np.float32)
        for gx, gy, gz, ph in grains:
            x = (gx * W + t * 220 * (0.4 + gz)) % W
            y = (gy * H + math.sin(t * 2 + ph * 6) * 30 + t * 30) % H
            a = t * 3 + ph * 6
            cv2.ellipse(gl, (int(x), int(y)), (int(5 + 4 * gz), int(2 + gz)), math.degrees(a), 0, 360, 1.0, -1, cv2.LINE_AA)
        f = over(f, rgb("#b07a2e"), gl * 0.95)
        return f

    return render


def make_snowbath(W, H):
    base = vgrad(W, H, [(0, "#dfe7f3"), (1, "#f4f7fb")])
    sh = noise2d(W, H, 81, 128)
    f0 = base * (0.94 + 0.06 * sh[..., None])
    f0 = f0 - np.clip(-sh, 0, 1)[..., None] * 0.08 * rgb("#7f9cd0")
    # цасанд хэвтсэн хүн (дээрээс)
    cx, cy = W * 0.5, H * 0.56
    body = np.zeros((H, W), np.float32)
    cv2.ellipse(body, (int(cx), int(cy + 120)), (int(W * 0.17), int(H * 0.2)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    for s in (-1, 1):
        cv2.ellipse(body, (int(cx + s * W * 0.2), int(cy - 20)), (int(W * 0.15), int(W * 0.05)), s * 30, 0, 360, 1.0, -1, cv2.LINE_AA)
    shadow = cv2.GaussianBlur(np.roll(body, 14, 0), (0, 0), 14)
    f0 = f0 * (1 - shadow[..., None] * 0.25)
    f0 = over(f0, rgb("#3f64a8") * (0.9 + 0.1 * noise2d(W, H, 82, 8)[..., None]), body)
    sash = np.zeros((H, W), np.float32)
    cv2.rectangle(sash, (int(cx - W * 0.17), int(cy + 90)), (int(cx + W * 0.17), int(cy + 120)), 1.0, -1)
    f0 = over(f0, rgb("#e0a53a"), sash * body)
    hat = cv2.GaussianBlur(disc(W, H, cx, cy - H * 0.11, W * 0.14), (0, 0), 3)
    f0 = over(f0, rgb("#d9a36b"), hat)
    face = disc(W, H, cx, cy - H * 0.105, W * 0.075)
    f0 = over(f0, rgb("#efc3a0"), face)
    f0 = over(f0, rgb("#e89a8a"), (glow(W, H, cx - W * 0.04, cy - H * 0.095, 18) + glow(W, H, cx + W * 0.04, cy - H * 0.095, 18)) * 0.6)
    eyes = np.zeros((H, W), np.float32)
    for s in (-1, 1):
        cv2.ellipse(eyes, (int(cx + s * W * 0.03), int(cy - H * 0.122)), (int(W * 0.014), int(W * 0.006)), 0, 0, 180, 1.0, max(2, int(W / 360)), cv2.LINE_AA)
    f0 = over(f0, rgb("#3a2418"), eyes)
    f0 = painterly(f0, 0.8, 80)
    r = np.random.default_rng(83)
    sp = r.uniform(0, 1, (220, 3))

    def render(t, fx=()):
        f = f0.copy()
        # нарны гэрэл нүүрэн дээр
        f = f + glow(W, H, W * 0.85, -H * 0.05, W * 0.9)[..., None] * 0.35 * rgb("#ffe3b0")
        breath = 0.5 + 0.5 * math.sin(t * 1.6)
        f = f + glow(W, H, cx, cy + 60, W * 0.12)[..., None] * 0.04 * breath
        gl = np.zeros((H, W), np.float32)
        for x0, y0, ph in sp:
            a = max(0.0, math.sin(t * (2 + 3 * ph) + ph * 20)) ** 10
            x, y = int(x0 * W), int(y0 * H)
            L = int(6 + 16 * ph)
            cv2.line(gl, (x - L, y), (x + L, y), a, 1, cv2.LINE_AA)
            cv2.line(gl, (x, y - L), (x, y + L), a, 1, cv2.LINE_AA)
            cv2.circle(gl, (x, y), 2, a, -1, cv2.LINE_AA)
        f = f + cv2.GaussianBlur(gl, (0, 0), 1.0)[..., None]
        return f

    return render


def make_bow(W, H, n_bows=3, dur=4.0):
    """Нарны зүг гурвантаа мөргөх (хажуугаас)."""
    rays = Rays(W, H)
    sky = vgrad(W, H, [(0, "#6f8fc8"), (0.45, "#c9d6ea"), (0.6, "#fde6b8"), (1, "#eef2f8")])
    f0 = sky.copy()
    m, top = ridge_mask(W, H, 0.6, 0.06, 91, sharp=True)
    ys = np.arange(H)[:, None]
    cap = np.clip(1 - (ys - top[None, :]) / (0.04 * H), 0, 1)
    f0 = over(f0, rgb("#a0acd0") * (1 - cap[..., None]) + rgb("#f4f3f6") * cap[..., None], m)
    sm, _ = ridge_mask(W, H, 0.78, 0.01, 92)
    f0 = over(f0, rgb("#eef1f7"), sm)
    f0 = painterly(f0, 0.9, 90)
    sx, sy = W * 0.18, H * 0.44

    def render(t, fx=()):
        f = f0.copy()
        f = f + glow(W, H, sx, sy, W * 0.6)[..., None] * 0.45 * rgb("#ffd89a")
        f = over(f, rgb("#fff6dc"), disc(W, H, sx, sy, W * 0.07, 2))
        f = f + rays(sx, sy, t)[..., None] * 0.35 * rgb("#ffe2a8")
        per = dur / n_bows
        u = (t % per) / per
        bend = math.sin(math.pi * min(u / 0.8, 1.0)) * 62 if t < dur else 0
        x, y = W * 0.6, H * 0.78
        sc = W / 1080 * 1.5
        lay = np.zeros((H, W), np.float32)
        # дээлийн хормой
        skirt = np.array([[x - 40 * sc, y - 150 * sc], [x + 40 * sc, y - 150 * sc], [x + 70 * sc, y + 90 * sc], [x - 70 * sc, y + 90 * sc]], np.int32)
        cv2.fillPoly(lay, [skirt], 1.0, cv2.LINE_AA)
        ta = math.radians(-bend)  # зүүн тийш (нар руу) бөхийх
        hip = (x, y - 140 * sc)
        sh = (hip[0] + math.sin(ta) * 170 * sc, hip[1] - math.cos(ta) * 170 * sc)
        cv2.line(lay, (int(hip[0]), int(hip[1])), (int(sh[0]), int(sh[1])), 1.0, int(80 * sc), cv2.LINE_AA)
        f = over(f, rgb("#7a3a3e") * (0.9 + 0.1 * noise2d(W, H, 93, 8)[..., None]), cv2.GaussianBlur(lay, (0, 0), 1.2))
        # бүс
        bl = np.zeros((H, W), np.float32)
        cv2.line(bl, (int(x - 42 * sc), int(y - 135 * sc)), (int(x + 42 * sc), int(y - 135 * sc)), 1.0, int(20 * sc))
        f = over(f, rgb("#e0a53a"), bl)
        # гар — алгаа хавсарсан
        ar = np.zeros((H, W), np.float32)
        ha = math.radians(-bend - 70)
        hand = (sh[0] + math.sin(ha) * 95 * sc, sh[1] - math.cos(ha) * 95 * sc)
        cv2.line(ar, (int(sh[0]), int(sh[1] + 10 * sc)), (int(hand[0]), int(hand[1])), 1.0, int(34 * sc), cv2.LINE_AA)
        f = over(f, rgb("#6b3034"), ar)
        f = over(f, rgb("#e7b48e"), disc(W, H, hand[0], hand[1], 16 * sc))
        head = (sh[0] + math.sin(ta) * 50 * sc, sh[1] - math.cos(ta) * 50 * sc)
        f = over(f, rgb("#efc3a0"), disc(W, H, head[0], head[1], 30 * sc))
        hat = cv2.GaussianBlur(disc(W, H, head[0] + math.sin(ta) * 18 * sc + 8 * sc, head[1] - math.cos(ta) * 18 * sc, 44 * sc), (0, 0), 2)
        f = over(f, rgb("#d9a36b"), hat * np.clip(1 - disc(W, H, head[0] - 20 * sc * math.cos(ta), head[1] + 5 * sc, 26 * sc), 0, 1))
        # гутал
        bt = np.zeros((H, W), np.float32)
        cv2.ellipse(bt, (int(x - 30 * sc), int(y + 92 * sc)), (int(44 * sc), int(16 * sc)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        f = over(f, rgb("#3b2a22"), bt)
        # ирмэгийн гэрэл
        return f

    return render


def make_toono(W, H):
    """Монгол гэрийн тооно, нарны гэрэл тусах — төгсгөлийн дэлгэц."""
    S = int(max(W, H) * 1.5)
    img = np.zeros((S, S, 3), np.float32) + rgb("#d8b48a")
    c = S // 2
    felt = noise2d(S, S, 101, 32)
    img = img * (0.9 + 0.1 * felt[..., None])
    # унь (радиал)
    for k in range(64):
        a = 2 * math.pi * k / 64
        x1, y1 = c + math.cos(a) * S * 0.7, c + math.sin(a) * S * 0.7
        m = np.zeros((S, S), np.float32)
        cv2.line(m, (c, c), (int(x1), int(y1)), 1.0, 16, cv2.LINE_AA)
        img = over(img, rgb("#c4502a"), m)
    # тооны цагираг
    R = int(S * 0.13)
    ring = np.zeros((S, S), np.float32)
    cv2.circle(ring, (c, c), R + 28, 1.0, -1, cv2.LINE_AA)
    img = over(img, rgb("#b5441f"), ring)
    hole = np.zeros((S, S), np.float32)
    cv2.circle(hole, (c, c), R, 1.0, -1, cv2.LINE_AA)
    img = over(img, rgb("#fffaf0"), hole)
    # тооны хэлхээс (хөндлөн ба нуман)
    bars = np.zeros((S, S), np.float32)
    cv2.line(bars, (c - R, c), (c + R, c), 1.0, 14, cv2.LINE_AA)
    cv2.line(bars, (c, c - R), (c, c + R), 1.0, 14, cv2.LINE_AA)
    for s in (-1, 1):
        cv2.ellipse(bars, (c + s * R, c), (R, R), 0, 90 + (s < 0) * 180, 270 + (s < 0) * 180, 1.0, 10, cv2.LINE_AA)
        cv2.ellipse(bars, (c, c + s * R), (R, R), 0, (s > 0) * 180, 180 + (s > 0) * 180, 1.0, 10, cv2.LINE_AA)
    bars *= hole
    img = over(img, rgb("#b5441f"), bars)
    img = painterly(img, 1.0, 100)

    def render(t, fx=()):
        M = cv2.getRotationMatrix2D((c, c), t * 4, 1.0 + 0.04 * t)
        M[0, 2] += W / 2 - c
        M[1, 2] += H * 0.4 - c
        f = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        f = f + glow(W, H, W / 2, H * 0.4, W * 0.35)[..., None] * (0.6 + 0.1 * math.sin(t * 2)) * rgb("#fff0c8")
        ang = np.arctan2(np.arange(H)[:, None] - H * 0.4, np.arange(W)[None, :] - W / 2)
        rr = (0.5 + 0.5 * np.cos(ang * 16 + t * 0.5)) ** 6
        f = f + (rr * glow(W, H, W / 2, H * 0.4, W * 0.9))[..., None] * 0.25 * rgb("#ffe2a8")
        return f

    return render
