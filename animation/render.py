#!/usr/bin/env python3
"""Гурван зураг + «Нарны угаалга» ярианаас босоо (1080x1920) хөдөлгөөнт reel бичлэг үүсгэнэ.

Ажиллуулах:  python3 animation/render.py            -> animation/out/narny-ugaalga-reel.mp4
             python3 animation/render.py --preview  -> хурдан, бага чанартай хувилбар

Шаардлага: python3, numpy, opencv-python-headless, scipy, ffmpeg.

Зургуудыг илүү бодитой болгох алхмууд (enhance):
  * Lanczos-оор 2 дахин томруулж, нарийн хэсгийг тодруулах (detail / clarity)
  * Кино маягийн өнгө засвар (tone curve, дулаан-хүйтэн split toning)
  * Гүний бүдэгрэл, гэрлийн туяа, виньетка, хальсны ширхэг (film grain)
Хөдөлгөөн:
  * Камерын шилжилт (pan / tilt / push-in), салхинд хийсэх цас (3 давхар гүнтэй)
  * Хүүхдийн малгайн үс салхинд хөдлөх, хүйтэнд гарах амьсгалын уур
  * Тэнгэр дэх өвөг дээдсийн сүнс долгион мэт хөдлөх, гэрэлтэх
  * Галын дөл анивчих, оч дээш нисэх, цайны уур суунаглах
"""
import argparse
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "out")

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ----------------------------------------------------------------- helpers
def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def interp_keys(keys, t):
    """keys: [(t, cx, cy, s), ...] -> smoothstep-оор завсрын утга."""
    if t <= keys[0][0]:
        return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            u = smooth((t - a[0]) / (b[0] - a[0]))
            return tuple(a[i] + (b[i] - a[i]) * u for i in range(1, 4))
    return keys[-1][1:]


def enhance(path, scale=2.0):
    """Зургийг томруулж, бодит мэдрэмжтэй болгох."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    f = img.astype(np.float32) / 255.0
    # шуугиан багасгаж (будгийн мөр хадгалагдана), дараа нь нарийн ширхэг тодруулах
    den = cv2.bilateralFilter(f, 7, 0.06, 5)
    f = 0.55 * f + 0.45 * den
    blur_l = cv2.GaussianBlur(f, (0, 0), 18)
    f = f + 0.35 * (f - blur_l)                # local contrast / clarity
    blur_s = cv2.GaussianBlur(f, (0, 0), 1.6)
    f = f + 0.55 * (f - blur_s)                # fine detail
    f = np.clip(f, 0, 1)
    # filmic S-curve
    f = f * f * (3 - 2 * f) * 0.35 + f * 0.65
    # саарал хэсгийг гүнзгийрүүлж, өнгийг бага зэрэг баяжуулах
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.08, 0, 1)
    f = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.clip(f, 0, 1).astype(np.float32)


def split_tone(f, shadow=(1.04, 1.0, 0.94), high=(0.95, 0.99, 1.05)):
    """BGR: сүүдэрт хүйтэн цэнхэр, гэрэлд дулаан шар."""
    lum = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[..., None]
    sh = np.array(shadow, np.float32)
    hi = np.array(high, np.float32)
    return f * (sh * (1 - lum) + hi * lum)


class Camera:
    def __init__(self, W, H, src_shape):
        self.W, self.H = W, H
        self.sh, self.sw = src_shape[:2]
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        self.ox, self.oy = xs, ys

    def set(self, cx, cy, s):
        # зургийн хүрээнээс гарахгүй байлгах
        hw, hh = self.W / (2 * s), self.H / (2 * s)
        cx = min(max(cx, hw), self.sw - hw)
        cy = min(max(cy, hh), self.sh - hh)
        self.cx, self.cy, self.s = cx, cy, s
        self.mx = (self.ox - self.W / 2) / s + cx
        self.my = (self.oy - self.H / 2) / s + cy

    def to_out(self, x, y):
        return ((x - self.cx) * self.s + self.W / 2, (y - self.cy) * self.s + self.H / 2)

    def sample(self, img, dx=None, dy=None):
        mx, my = self.mx, self.my
        if dx is not None:
            mx = mx + dx
            my = my + dy
        return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Particles:
    """Цас / оч / уур — энгийн бөөмсийн систем."""

    def __init__(self, n, seed, W, H):
        r = np.random.default_rng(seed)
        self.x = r.uniform(0, W, n)
        self.y = r.uniform(0, H, n)
        self.z = r.uniform(0, 1, n)  # гүн: 0 хол, 1 ойр
        self.ph = r.uniform(0, 2 * math.pi, n)
        self.W, self.H = W, H


def draw_snow(layer, P, t, wind, fall, size, alpha, streak=0.0):
    W, H = P.W, P.H
    x = (P.x + wind * t * (0.4 + P.z) + 14 * np.sin(t * 0.9 + P.ph)) % (W + 80) - 40
    y = (P.y + fall * t * (0.5 + P.z) + 6 * np.cos(t * 1.3 + P.ph)) % (H + 80) - 40
    for xi, yi, zi in zip(x, y, P.z):
        r = size * (0.5 + zi)
        a = alpha * (0.45 + 0.55 * zi)
        if streak > 0:
            x2 = xi - streak * (0.4 + zi)
            cv2.line(layer, (int(xi), int(yi)), (int(x2), int(yi - streak * 0.15)), a, max(1, int(r)), cv2.LINE_AA)
        else:
            cv2.circle(layer, (int(xi), int(yi)), max(1, int(r)), a, -1, cv2.LINE_AA)


def soft_blob(layer, x, y, r, a):
    if r < 1 or a <= 0:
        return
    cv2.circle(layer, (int(x), int(y)), int(r), a, -1, cv2.LINE_AA)


def add_text(frame, lines, alpha, y0, size=58):
    """Cyrillic бичвэрийг PIL-ээр зурах (сүүдэртэй)."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter

    if alpha <= 0:
        return frame
    H, W = frame.shape[:2]
    font = ImageFont.truetype(FONT, size)
    txt = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(txt)
    y = y0
    for ln in lines:
        w = d.textlength(ln, font=font)
        d.text(((W - w) / 2, y), ln, fill=255, font=font)
        y += int(size * 1.32)
    m = np.asarray(txt, np.float32)[..., None] / 255.0
    shadow = np.asarray(txt.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(14)), np.float32)[..., None] / 255.0
    frame = frame * (1 - 0.8 * alpha * np.clip(shadow * 1.8, 0, 1))
    frame = frame * (1 - alpha * m) + alpha * m * np.array([0.97, 0.99, 1.0], np.float32)
    return frame


def finish(frame, t, rng, W, H, vignette, grain=0.035):
    frame = frame * vignette
    g = rng.standard_normal((H // 2, W // 2)).astype(np.float32)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    frame = frame + grain * g * (0.35 + 0.65 * (1 - frame))
    return np.clip(frame, 0, 1)


# ----------------------------------------------------------------- scenes
def make_scene1(W, H, scale):
    src = enhance(os.path.join(HERE, "src", "scene1.jpg"), scale)
    k = scale / 2.0  # координатыг 2x зурагт тохируулсан
    z = (W / 1080.0) / k
    src = split_tone(src, (1.05, 1.0, 0.93), (0.96, 0.99, 1.04))
    # босоо кадрт багтаахын тулд дээд, доод талыг бүдэг үргэлжлэлээр сунгах
    pad = int(560 * k)
    ext = cv2.copyMakeBorder(src, pad, pad, 0, 0, cv2.BORDER_REPLICATE)
    ext_b = cv2.GaussianBlur(ext, (0, 0), 45 * k)
    m = np.zeros(ext.shape[:2], np.float32)
    m[pad:-pad] = 1
    m = cv2.GaussianBlur(m, (0, 0), 60 * k)[..., None]
    ys = np.arange(ext.shape[0], dtype=np.float32)[:, None, None]
    shade = 1 - 0.35 * np.clip((ys - (ext.shape[0] - pad)) / pad, 0, 1)
    src = (ext * m + ext_b * (1 - m)) * shade
    cam = Camera(W, H, src.shape)
    # малгайн үсний маск (улбар шар өнгө)
    hsv = cv2.cvtColor((src * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    hat = cv2.inRange(hsv, (3, 50, 120), (28, 255, 255)).astype(np.float32) / 255.0
    hat = cv2.GaussianBlur(hat, (0, 0), 6 * k)
    snow_far = Particles(160, 1, W, H)
    snow_near = Particles(38, 2, W, H)
    keys = [(0, 1150 * k, 1250 * k + pad, 0.58 * z), (7.0, 1090 * k, 1300 * k + pad, 0.92 * z)]
    mouth = (930 * k, 1560 * k + pad)

    eyes = [(885 * k, 1335 * k + pad), (1285 * k, 1300 * k + pad)]
    glint = Particles(90, 6, W, H)

    def render(t, keys_in=None, fx=()):
        kk = keys if keys_in is None else [(a, x * k, y * k + pad, sc * z) for a, x, y, sc in keys_in]
        cx, cy, s = interp_keys(kk, t)
        cam.set(cx, cy, s)
        # үс салхинд: зүүнээс баруун тийш долгион
        sx, sy = cam.mx, cam.my
        hm = cam.sample(hat)
        wave = np.sin(sy * (0.018 / k) + t * 3.1) + 0.5 * np.sin(sx * (0.031 / k) - t * 4.7)
        dx = -(3.2 * k) * hm * wave
        dy = (1.6 * k) * hm * np.cos(sx * (0.022 / k) + t * 2.3)
        frame = cam.sample(src, dx, dy)
        # амьсгалын уур — 2.6 сек тутам
        vap = np.zeros((H, W), np.float32)
        for i in range(4):
            t0 = i * 2.6 + 0.4
            u = t - t0
            if 0 <= u < 2.4:
                bx, by = cam.to_out(*mouth)
                for j in range(7):
                    uu = u - j * 0.05
                    if uu < 0:
                        continue
                    px = bx - uu * 120 * s * k - j * 9
                    py = by - uu * 55 * s * k + math.sin(uu * 3 + j) * 10
                    r = (22 + uu * 70 + j * 6) * s * k
                    a = 0.16 * math.sin(math.pi * min(uu / 2.4, 1)) * (1 - j / 9)
                    soft_blob(vap, px, py, r, a)
        vap = cv2.GaussianBlur(vap, (0, 0), 26)[..., None]
        frame = frame + (np.array([0.96, 0.95, 0.93], np.float32) - frame) * vap
        # цас: алсынх нарийн зураас, ойрынх том бүдэг
        lay = np.zeros((H, W), np.float32)
        draw_snow(lay, snow_far, t, 520, 120, 2.2, 0.85, streak=18)
        lay = cv2.GaussianBlur(lay, (0, 0), 1.0)
        near = np.zeros((H, W), np.float32)
        draw_snow(near, snow_near, t, 900, 180, 7.5, 0.55, streak=40)
        near = cv2.GaussianBlur(near, (0, 0), 5)
        snow = np.clip(lay + near, 0, 1)[..., None]
        frame = frame + (np.array([1.0, 0.99, 0.97], np.float32) - frame) * snow
        if "tears" in fx:   # нулимс
            tl = np.zeros((H, W), np.float32)
            for ei, (ex, ey) in enumerate(eyes):
                for j in range(3):
                    u = ((t * 0.45 + j / 3.0 + ei * 0.17) % 1.0)
                    px, py = cam.to_out(ex + (ei * 2 - 1) * 20 * k + math.sin(u * 4) * 6 * k, ey + 30 * k + u * 230 * k)
                    soft_blob(tl, px, py, 7 * s * k + 2, 0.55 * math.sin(math.pi * u))
                px0, py0 = cam.to_out(ex, ey + 20 * k)
                px1, py1 = cam.to_out(ex + (ei * 2 - 1) * 20 * k, ey + 200 * k)
                cv2.line(tl, (int(px0), int(py0)), (int(px1), int(py1)), 0.18, max(2, int(6 * s * k)), cv2.LINE_AA)
            tl = cv2.GaussianBlur(tl, (0, 0), 1.6)[..., None]
            frame = frame + tl * np.array([0.55, 0.55, 0.5], np.float32)
        if "glint" in fx:   # цасны гялбаа
            gl = np.zeros((H, W), np.float32)
            for i in range(len(glint.x)):
                a = max(0.0, math.sin(t * (2 + 3 * glint.z[i]) + glint.ph[i])) ** 8
                x, y = int(glint.x[i]), int(glint.y[i])
                L = int(10 + 18 * glint.z[i])
                cv2.line(gl, (x - L, y), (x + L, y), a, 1, cv2.LINE_AA)
                cv2.line(gl, (x, y - L), (x, y + L), a, 1, cv2.LINE_AA)
                cv2.circle(gl, (x, y), 2, a, -1, cv2.LINE_AA)
            gl = cv2.GaussianBlur(gl, (0, 0), 1.2)[..., None]
            frame = frame + gl * 0.9
        return frame

    return render


def make_scene2(W, H, scale):
    src = enhance(os.path.join(HERE, "src", "scene2.jpg"), scale)
    k = scale / 2.0
    z = (W / 1080.0) / k
    src = split_tone(src, (1.05, 1.0, 0.94), (0.93, 0.99, 1.06))
    cam = Camera(W, H, src.shape)
    sh, sw = src.shape[:2]
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    # тэнгэрийн маск (уулын оройноос дээш)
    sky = np.clip((1120 * k - yy) / (160 * k), 0, 1)
    # цайвар (сүнс, үүл) хэсгийн маск
    lum = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    bright = np.clip((lum - 0.62) / 0.25, 0, 1) * sky
    bright = cv2.GaussianBlur(bright, (0, 0), 4 * k)
    fire = (1090 * k, 2385 * k)
    fire_glow = np.exp(-(((xx - fire[0]) / (330 * k)) ** 2 + ((yy - fire[1]) / (240 * k)) ** 2))
    fire_core = np.exp(-(((xx - fire[0]) / (70 * k)) ** 2 + ((yy - fire[1] + 30 * k) / (60 * k)) ** 2))
    heat = np.exp(-(((xx - fire[0]) / (90 * k)) ** 2 + ((yy - fire[1] + 200 * k) / (200 * k)) ** 2))
    del yy, xx
    snow_far = Particles(220, 3, W, H)
    snow_near = Particles(30, 4, W, H)
    sparks = Particles(40, 5, W, H)
    keys = [
        (0.0, 880 * k, 900 * k, 1.02 * z),     # өвгөн сүнс
        (4.2, 1650 * k, 900 * k, 1.02 * z),    # нум сумтай баатар
        (8.4, 1380 * k, 1560 * k, 0.88 * z),   # аав, хүүхэд
        (13.0, 1400 * k, 1640 * k, 0.98 * z),
    ]
    rng = np.random.default_rng(9)
    flick_ph = rng.uniform(0, 6.28, 5)

    def flicker(t):
        return 0.72 + 0.28 * np.mean([math.sin(t * f + p) for f, p in zip([7.3, 11.1, 17.9, 5.2, 23.0], flick_ph)])

    def render(t, keys_in=None, fx=()):
        kk = keys if keys_in is None else [(a, x * k, y * k, sc * z) for a, x, y, sc in keys_in]
        cx, cy, s = interp_keys(kk, t)
        cam.set(cx, cy, s)
        sx, sy = cam.mx, cam.my
        skym = np.clip((1120 * k - sy) / (160 * k), 0, 1)
        dx = skym * (7 * k) * np.sin(sy * (0.006 / k) + t * 1.1)
        dy = skym * (4 * k) * np.sin(sx * (0.005 / k) + t * 0.8)
        hm = cam.sample(heat)
        dx = dx + hm * (2.5 * k) * np.sin(sy * (0.09 / k) + t * 14)
        frame = cam.sample(src, dx, dy)
        # сүнснүүд гэрэлтэх
        b = cam.sample(bright)[..., None]
        glow = cv2.GaussianBlur(b, (0, 0), 18)
        if glow.ndim == 2:
            glow = glow[..., None]
        pulse = 0.5 + 0.5 * math.sin(t * 1.4)
        frame = frame + glow * (0.10 + 0.08 * pulse) * np.array([1.0, 0.97, 0.9], np.float32)
        # гал
        fl = flicker(t)
        g = cam.sample(fire_glow)[..., None]
        c = cam.sample(fire_core)[..., None]
        frame = frame + g * 0.20 * fl * np.array([0.25, 0.55, 1.0], np.float32)
        frame = frame + c * 0.45 * fl * np.array([0.35, 0.75, 1.0], np.float32)
        # оч
        spx, spy = cam.to_out(fire[0], fire[1] - 40 * k)
        sp = np.zeros((H, W), np.float32)
        for i in range(len(sparks.x)):
            life = 1.8 + sparks.z[i]
            u = ((t + sparks.ph[i]) % life) / life
            px = spx + (sparks.x[i] / W - 0.5) * 80 * s + math.sin(u * 7 + sparks.ph[i]) * 25 * s + u * 40 * s
            py = spy - u * 520 * s * (0.6 + sparks.z[i])
            a = (1 - u) * (0.6 + 0.4 * math.sin(t * 20 + i))
            soft_blob(sp, px, py, 2.4 * s * k + 1, a)
        spg = cv2.GaussianBlur(sp, (0, 0), 1.5)[..., None]
        frame = frame + spg * np.array([0.35, 0.7, 1.0], np.float32)
        # цайны уур
        st = np.zeros((H, W), np.float32)
        kx, ky = cam.to_out(1140 * k, 2240 * k)
        smoke = "incense" in fx
        for i in range(30 if smoke else 14):
            u = ((t * 0.32 + i / (30.0 if smoke else 14.0)) % 1.0)
            px = kx + math.sin(u * 5 + i) * 40 * s + u * 60 * s
            py = ky - u * (1400 if smoke else 900) * s
            r = (25 + u * (160 if smoke else 90)) * s
            a = (0.16 if smoke else 0.10) * math.sin(math.pi * u)
            soft_blob(st, px, py, r, a)
        st = cv2.GaussianBlur(st, (0, 0), 22)[..., None]
        frame = frame + (np.array([0.93, 0.93, 0.92], np.float32) - frame) * st
        # цас
        lay = np.zeros((H, W), np.float32)
        draw_snow(lay, snow_far, t, 60, 150, 2.6, 0.8)
        lay = cv2.GaussianBlur(lay, (0, 0), 1.0)
        near = np.zeros((H, W), np.float32)
        draw_snow(near, snow_near, t, 90, 240, 9, 0.45)
        near = cv2.GaussianBlur(near, (0, 0), 6)
        snow = np.clip(lay + near, 0, 1)[..., None]
        frame = frame + (np.array([1.0, 0.99, 0.98], np.float32) - frame) * snow
        return frame

    return render


def make_scene3(W, H, scale):
    """Эмээ гэр дотор хүүхдийг арц хүжээр ариулж буй нь."""
    src = enhance(os.path.join(HERE, "src", "scene3.jpg"), scale)
    k = scale / 2.0
    z = (W / 1080.0) / k
    src = split_tone(src, (1.02, 1.0, 0.97), (0.92, 0.98, 1.06))
    cam = Camera(W, H, src.shape)
    sh, sw = src.shape[:2]
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    # зурсан утааны хэсэг (долгионтуулна)
    smoke_m = np.exp(-(((xx - 1880 * k) / (420 * k)) ** 2 + ((yy - 820 * k) / (700 * k)) ** 2))
    stove = (1380 * k, 1760 * k)
    glow = np.exp(-(((xx - stove[0]) / (520 * k)) ** 2 + ((yy - stove[1]) / (420 * k)) ** 2))
    core = np.exp(-(((xx - stove[0]) / (110 * k)) ** 2 + ((yy - stove[1]) / (70 * k)) ** 2))
    del yy, xx
    ladle = (1560 * k, 1540 * k)
    kettle = (1230 * k, 1150 * k)
    motes = Particles(70, 21, W, H)
    keys = [(0, 1240 * k, 1300 * k, 0.95 * z), (8, 1300 * k, 1300 * k, 1.15 * z)]
    rng = np.random.default_rng(5)
    ph = rng.uniform(0, 6.28, 4)

    def render(t, keys_in=None, fx=()):
        kk = keys if keys_in is None else [(a, x * k, y * k, sc * z) for a, x, y, sc in keys_in]
        cx, cy, s = interp_keys(kk, t)
        cam.set(cx, cy, s)
        sx, sy = cam.mx, cam.my
        m = cam.sample(smoke_m)
        dx = m * (14 * k) * np.sin(sy * (0.008 / k) - t * 1.3)
        dy = m * (6 * k) * np.sin(sx * (0.01 / k) + t * 0.9)
        frame = cam.sample(src, dx, dy)
        fl = 0.75 + 0.25 * np.mean([math.sin(t * f + p) for f, p in zip([6.1, 9.7, 15.3, 21.9], ph)])
        frame = frame + cam.sample(glow)[..., None] * 0.13 * fl * np.array([0.3, 0.6, 1.0], np.float32)
        frame = frame + cam.sample(core)[..., None] * 0.45 * fl * np.array([0.35, 0.75, 1.0], np.float32)
        # хүжний утаа шанаганаас, цайны уур данхнаас
        st = np.zeros((H, W), np.float32)
        for (ox, oy), n, hgt, spread, amp in ((ladle, 26, 1500, 150, 0.15), (kettle, 10, 700, 70, 0.08)):
            bx, by = cam.to_out(ox, oy)
            for i in range(n):
                u = ((t * 0.22 + i / n) % 1.0)
                px = bx + math.sin(u * 6 + i * 0.7 + t * 0.6) * 55 * s * (0.3 + u) + u * 180 * s
                py = by - u * hgt * s
                r = (14 + u * spread) * s
                soft_blob(st, px, py, r, amp * math.sin(math.pi * u) ** 0.8)
        st = cv2.GaussianBlur(st, (0, 0), 14)[..., None]
        frame = frame + (np.array([0.95, 0.94, 0.93], np.float32) - frame) * st
        # гэрлийн тоос
        lay = np.zeros((H, W), np.float32)
        for i in range(len(motes.x)):
            x = (motes.x[i] + 18 * math.sin(t * 0.3 + motes.ph[i]) + t * 6) % W
            y = (motes.y[i] - t * (8 + 14 * motes.z[i])) % H
            a = 0.25 + 0.25 * math.sin(t * 1.7 + motes.ph[i])
            cv2.circle(lay, (int(x), int(y)), 1 + int(2 * motes.z[i]), a, -1, cv2.LINE_AA)
        lay = cv2.GaussianBlur(lay, (0, 0), 1.3)[..., None]
        frame = frame + lay * np.array([0.6, 0.8, 1.0], np.float32) * 0.6
        return frame

    return render


def make_end(W, H):
    logo = cv2.imread(os.path.join(ROOT, "img", "logo-white.png"), cv2.IMREAD_UNCHANGED)
    return logo


# ----------------------------------------------------------------- audio
def make_audio(path, dur, t_fire, sr=44100):
    r = np.random.default_rng(7)
    n = int(dur * sr)
    t = np.arange(n) / sr
    # салхи: brown noise + удаан хэлбэлзэл
    brown = np.cumsum(r.standard_normal(n)).astype(np.float64)
    brown -= np.convolve(brown, np.ones(4000) / 4000, mode="same")
    brown /= np.abs(brown).max() + 1e-9
    gust = 0.55 + 0.45 * np.sin(2 * math.pi * 0.11 * t) * np.sin(2 * math.pi * 0.047 * t + 1)
    wind_level = np.interp(t, [0, 1.0, t_fire, t_fire + 2, dur], [0, 1.0, 1.0, 0.45, 0.35])
    wind = brown * gust * wind_level * 0.5
    # галын шажигнах чимээ
    crack = np.zeros(n)
    fire_on = t > t_fire
    idx = np.where(fire_on & (r.random(n) < 0.0009))[0]
    for i in idx:
        L = r.integers(80, 600)
        seg = r.standard_normal(L) * np.exp(-np.arange(L) / (L / 5)) * r.uniform(0.1, 0.6)
        crack[i:i + L] += seg[: n - i]
    hiss = r.standard_normal(n) * 0.02 * fire_on
    hiss = np.convolve(hiss, np.ones(6) / 6, mode="same")
    # намуухан дуу (drone): D ба A
    env = np.interp(t, [0, 3, dur - 3, dur], [0, 1, 1, 0])
    drone = 0.06 * env * (np.sin(2 * math.pi * 73.4 * t) + 0.6 * np.sin(2 * math.pi * 110 * t)
                          + 0.3 * np.sin(2 * math.pi * 146.8 * t + np.sin(t * 0.7)))
    mix = wind + crack * 0.6 + hiss + drone
    mix *= np.interp(t, [0, 0.8, dur - 1.5, dur], [0, 1, 1, 0])
    mix = mix / (np.abs(mix).max() + 1e-9) * 0.85
    st = np.stack([mix, np.roll(mix, 220)], axis=1)
    wavfile.write(path, sr, (st * 32767).astype(np.int16))


# ----------------------------------------------------------------- timeline
# Эх бичлэгийн («Нарны угаалга») ярианы хадмал: (эхлэх, дуусах, мөрүүд)
CAPTIONS = [
    (0.0, 2.0, ["Дэлхийн эртний", "соёл иргэншлүүд"]),
    (2.0, 4.0, ["болон бидний өвөг", "дээдэс нарны гэрлийг"]),
    (4.0, 6.0, ["амьдралын энерги, ариусал,"]),
    (6.0, 8.6, ["дотоод хүчний эх сурвалж", "хэмээн үзэж иржээ."]),
    (9.0, 10.0, ["Энэтхэгт нарны гэрлийг"]),
    (10.0, 12.0, ["амьдралын анхдагч", "эрч хүч болох"]),
    (12.0, 14.0, ["Пранагийн бэлгэдэл гэж үзэж,"]),
    (14.0, 15.0, ["Сурья Намаскар дасгалаар"]),
    (15.0, 16.8, ["дотоод галаа бадраадаг."]),
    (17.0, 19.0, ["Хятадын Даосизмд нар бол"]),
    (19.0, 21.0, ["Ян буюу дулаан, бүтээгч", "энергийн илэрхийлэл."]),
    (21.0, 23.0, ["Нарны гэрэлд", "амьсгалын дасгал хийж,"]),
    (23.0, 25.8, ["Инь-Янгийн тэнцвэрийг", "хадгалахыг зорьдог."]),
    (26.0, 28.0, ["Японд нарны", "бурхан Аматэрасүг"]),
    (28.0, 30.0, ["ариун нандин хүч", "хэмээн дээдэлж,"]),
    (30.0, 31.0, ["нарны гэрлийг ариусал,"]),
    (31.0, 33.0, ["шинэ эхлэлийн", "бэлгэдэл болгодог."]),
    (33.3, 36.0, ["Эртний Египетэд", "нарны бурхан Ра нь"]),
    (36.0, 37.0, ["амьдрал, бүтээл,"]),
    (37.0, 38.8, ["гэрэл гэгээний эх", "сурвалж байжээ."]),
    (39.0, 41.0, ["Харин бидний өвөг", "дээдэс ч нар, цас, салхи,"]),
    (41.0, 43.5, ["газар дэлхийн хүчээр", "өөрийгөө ариусгаж,"]),
    (43.5, 46.2, ["хийморь сүлдээ сэргээх", "зан үйл хийдэг байжээ."]),
    (47.0, 49.0, ["Эхлээд газрын эзэн савдагт"]),
    (49.0, 51.0, ["арвай будааны дээж өргөж,"]),
    (51.0, 53.0, ["нарны зүг сүүнийхээ", "дээжийг өргөн"]),
    (53.0, 55.5, ["байгаль дэлхийдээ талархдаг."]),
    (56.0, 58.0, ["Дараа нь байгалийн", "цэвэр эрчмийг"]),
    (58.0, 60.0, ["өөртөө хураан, нарны", "илч, цасны гялбаагаар"]),
    (60.0, 62.0, ["муу бүхнийг", "ариусгадаг гэж үздэг."]),
    (62.0, 64.0, ["Наранд мөргөж", "энерги авч байх үед"]),
    (64.0, 67.0, ["уйлж дуулж уйлмаар", "санагдвал чөлөөтэй уйлна."]),
    (67.0, 69.0, ["Уур төрвөл", "амьсгалаар гаргана."]),
    (69.0, 70.0, ["Сэтгэл хөдлөлийн тархи,"]),
    (70.0, 73.0, ["дааврын тархины", "түгжээ гацаа тайлагдаж"]),
    (73.0, 75.0, ["мэдрэлийн тогтолцоо", "сэргэж байгаа нь тэр аж."]),
    (75.0, 78.0, ["Зан үйлээ дуусгаад нарны", "зүг гурвантаа мөргөж,"]),
    (78.0, 80.0, ["гэртээ хариад өөрийгөө", "болон гэр орноо"]),
    (80.0, 82.0, ["арц ганга хомоолоор", "уугиулан ариулна."]),
    (82.0, 84.0, ["Дараагийн гурван", "хоног сэтгэлээ"]),
    (84.0, 86.8, ["ариун тунгалаг", "байлгахыг зөвлөдөг ажээ."]),
]
END_TITLE = "☀ НАРНЫ УГААЛГА"
END_SUB = "Өв соёлоо саная"

# Үзэгдлүүд: (эхлэх, дуусах, зураг, камерын түлхүүрүүд [(t, cx, cy, s)], эффектүүд)
# Координатууд 2x томруулсан зургийн пикселээр, s — 1080 өргөнтэй гаралтын масштаб.
SEGMENTS = [
    # 01 HOOK — уулсын цаанаас нар мандах, дараа нь нарыг тойрох дэлхий
    (0.0, 5.6, "sunrise", None, ()),
    (5.6, 9.0, "orbit", None, ()),
    # 02 Энэтхэг — Сурья Намаскар
    (9.0, 17.0, "india", None, ()),
    # 03 Хятад — манант уул, Цигун, Инь-Ян
    (17.0, 26.0, "china", None, ()),
    # 04 Япон — далайн мандлаас нар, торий хаалга, Аматэрасү
    (26.0, 33.3, "japan", None, ()),
    # 05 Эртний Египет — пирамид, Ра, сүмд тусах туяа
    (33.3, 39.0, "egypt", None, ()),
    # 06 Монголын уламжлал — цаст тал, дээлтэй хүмүүс; хийморь сүлд
    (39.0, 43.5, "steppe", None, ()),
    (43.5, 47.0, 1, [(0, 1150, 1250, 0.6), (3.5, 1100, 1300, 0.75)], ()),
    # 07 Өргөл — савдагт будаа (гал голомт), нарны зүг сүүн дээж
    (47.0, 51.0, 2, [(0, 1200, 1900, 1.15), (4, 1150, 1850, 1.05)], ("sun",)),
    (51.0, 56.0, "offering", None, ()),
    # 08 Нарны угаалга — цасанд хэвтэж, цасны гялбаа
    (56.0, 62.0, "snowbath", None, ()),
    # 09 Мөргөл ба сэтгэл хөдлөл
    (62.0, 64.3, "bow1", None, ()),
    (64.3, 69.0, 1, [(0, 1090, 1300, 0.85), (4.7, 1080, 1330, 1.15)], ("tears",)),
    (69.0, 75.0, 1, [(0, 1080, 1320, 1.15), (6, 1100, 1280, 0.7)], ("nerve",)),
    # Гурвантаа мөргөөд гэртээ харих
    (75.0, 79.0, "bow3", None, ()),
    # Гэртээ арц ганга хомоолоор ариулах, сэтгэлээ тунгалаг байлгах
    (79.0, 83.2, 3, [(0, 1380, 1350, 0.9), (4.2, 1420, 1350, 1.0)], ()),
    (83.2, 87.2, 3, [(0, 1650, 1450, 1.3), (4.0, 1720, 1400, 1.5)], ()),
]
TOTAL = 90.0
XF = 0.8


def sun_overlay(W, H):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ox, oy = W * 0.78, -H * 0.08
    ang = np.arctan2(yy - oy, xx - ox)
    dist = np.sqrt((xx - ox) ** 2 + (yy - oy) ** 2) / H
    fall = np.exp(-dist * 1.6)
    return ang, fall


def nerve_overlay(W, H, t, seed=3):
    """Мэдрэлийн утаснуудыг гэрэлтүүлэх (аянга мэт салаалсан шугам)."""
    r = np.random.default_rng(seed)
    lay = np.zeros((H, W), np.float32)
    for b in range(7):
        x, y = W * 0.5, H * 0.28
        ang = r.uniform(-math.pi, 0)
        grow = min(1.0, max(0.0, (t - b * 0.25) / 2.5))
        steps = int(40 * grow)
        for _ in range(steps):
            ang += r.uniform(-0.5, 0.5)
            nx, ny = x + math.cos(ang) * 14, y + math.sin(ang) * 14 + 4
            cv2.line(lay, (int(x), int(y)), (int(nx), int(ny)), 0.9, 2, cv2.LINE_AA)
            x, y = nx, ny
    glow = cv2.GaussianBlur(lay, (0, 0), 7)
    return np.clip(lay * 0.8 + glow * 1.6, 0, 1)[..., None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="бага нягтаршилтай хурдан хувилбар")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "narny-ugaalga-reel.mp4"))
    ap.add_argument("--stills", action="store_true", help="сайжруулсан зургуудыг хадгалах")
    ap.add_argument("--audio", default=os.path.join(HERE, "src", "narration.m4a"),
                    help="ярианы дуу (байхгүй бол кодоор үүсгэсэн дуу ашиглана)")
    args = ap.parse_args()

    W, H, FPS = (540, 960, 24) if args.preview else (1080, 1920, 30)
    scale = 1.0 if args.preview else 2.0
    fs = W / 1080.0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    if args.stills:
        for name in ("scene1", "scene2", "scene3"):
            f = enhance(os.path.join(HERE, "src", name + ".jpg"), 2.0)
            cv2.imwrite(os.path.join(OUT_DIR, name + "-enhanced.jpg"), (f * 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 93])

    scenes = {1: make_scene1(W, H, scale), 2: make_scene2(W, H, scale), 3: make_scene3(W, H, scale)}
    import procedural as PR
    for nm in ("sunrise", "orbit", "india", "china", "japan", "egypt", "steppe", "offering", "snowbath", "toono"):
        scenes[nm] = getattr(PR, "make_" + nm)(W, H)
    scenes["bow1"] = PR.make_bow(W, H, n_bows=1, dur=2.3)
    scenes["bow3"] = PR.make_bow(W, H, n_bows=3, dur=4.0)
    tex = PR.canvas_texture(W, H)
    logo = make_end(W, H)
    lw = int(W * 0.16)
    logo = cv2.resize(logo, (lw, int(logo.shape[0] * lw / logo.shape[1])), interpolation=cv2.INTER_AREA)
    la = logo[..., 3:4].astype(np.float32) / 255.0
    lc = logo[..., :3].astype(np.float32) / 255.0

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.72)) ** 2)
    vignette = np.clip(1.08 - 0.55 * d ** 2.2, 0, 1)[..., None].astype(np.float32)
    del yy, xx
    ang, fall = sun_overlay(W, H)
    grain_rng = np.random.default_rng(11)

    def seg_frame(seg, t):
        a, b, sid, keys, fx = seg
        lt = t - a
        if isinstance(sid, str):
            f = scenes[sid](lt, fx) * tex
        else:
            f = scenes[sid](lt, keys, fx)
        if "sun" in fx:
            rays = (0.5 + 0.5 * np.cos(ang * 22 + lt * 0.25)) ** 6 * (0.5 + 0.5 * np.cos(ang * 9 - lt * 0.17))
            sun = (fall * (0.10 + 0.22 * rays))[..., None]
            f = f + sun * np.array([0.55, 0.82, 1.0], np.float32)
        if "nerve" in fx:
            nv = nerve_overlay(W, H, lt)
            f = f + nv * np.array([0.45, 0.85, 1.0], np.float32) * 0.8
        return f

    audio_in = []
    if os.path.exists(args.audio):
        audio_in = ["-i", args.audio]
    else:
        wav = os.path.splitext(args.out)[0] + ".wav"
        make_audio(wav, TOTAL, 39.0)
        audio_in = ["-i", wav]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", *audio_in, "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "slow", "-crf", "26" if args.preview else "25",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", "-t", str(TOTAL), args.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    nframes = int(TOTAL * FPS)
    t_end = SEGMENTS[-1][1]
    last = None
    for fi in range(nframes):
        t = fi / FPS
        if t < t_end:
            cur = [sg for sg in SEGMENTS if sg[0] <= t < sg[1]][0]
            frame = seg_frame(cur, t)
            idx = SEGMENTS.index(cur)
            if idx > 0 and t - cur[0] < XF:           # өмнөх үзэгдлээс уусан шилжих
                prev = SEGMENTS[idx - 1]
                a = smooth((t - cur[0]) / XF)
                frame = seg_frame(prev, t) * (1 - a) + frame * a
                if prev[2] != cur[2]:
                    frame = frame + (1 - frame) * math.sin(math.pi * a) * 0.25
            last = frame
        else:
            u = t - t_end
            frame = scenes["toono"](u)
            frame = frame * (1 - 0.35 * smooth((u - 0.6) / 0.8))
            if u < XF:
                frame = last * (1 - smooth(u / XF)) + frame * smooth(u / XF)
            frame = add_text(frame, [END_TITLE], smooth((u - 0.5) / 0.6), int(H * 0.66), int(80 * fs))
            frame = add_text(frame, [END_SUB], smooth((u - 0.9) / 0.6), int(H * 0.66 + 120 * fs), int(62 * fs))
            la_ = la * smooth((u - 1.2) / 0.6)
            y0 = int(H * 0.82)
            x0 = (W - lw) // 2
            h = logo.shape[0]
            roi = frame[y0:y0 + h, x0:x0 + lw]
            frame[y0:y0 + h, x0:x0 + lw] = roi * (1 - la_[:roi.shape[0]]) + lc[:roi.shape[0]] * la_[:roi.shape[0]]
        for (a0, a1, lines) in CAPTIONS:
            if a0 <= t <= a1:
                al = smooth((t - a0) / 0.25) * smooth((a1 - t) / 0.25)
                frame = add_text(frame, lines, al, int(H * 0.70), int(56 * fs))
        frame = finish(frame, t, grain_rng, W, H, vignette, 0.015)
        ff.stdin.write((frame * 255 + 0.5).astype(np.uint8).tobytes())
        if fi % 60 == 0:
            print(f"frame {fi}/{nframes}", file=sys.stderr, flush=True)
    ff.stdin.close()
    ff.wait()
    print("done:", args.out)


if __name__ == "__main__":
    main()
