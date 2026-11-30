# -*- coding: utf-8 -*-
"""
Alphabet au Nez
---------------
Dessine A-Z puis 0-9 avec le bout de ton nez (webcam + MediaPipe).

  - Le nez dessine en permanence.
  - Pouce vers le haut (main gauche ou droite, maintenu ~1 s) : valide la lettre.
  - Pouce vers le bas : efface la lettre en cours
    (si la toile est deja vide : revient a la lettre precedente).
  - A la fin : les deux mains levees, doigts colles (maintenu ~1,5 s)
    -> export PNG (N_A.png ...) + police OTF (N_Font.otf).

Clavier (secours) : Espace = valider, Retour arriere = effacer,
Entree = validation finale, C = recentrer le nez, F = plein ecran, Echap = quitter.

Lancement : python alphabet_nez.py
Test export sans camera : python alphabet_nez.py --test-export <dossier>
"""
import math
import os
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen

# ----------------------------------------------------------------- reglages
BASE_DIR = r"C:\Users\laumm\OneDrive\Bureau\ALL\Downloads\touch-designer-project\8. Alphabet-Nez"
DIR_IMAGES = os.path.join(BASE_DIR, "Sortie_Images")
DIR_FONT = os.path.join(BASE_DIR, "Sortie_Font")

CHARS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
DIGIT_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]

CAMERA_INDEX = 0
GAIN = 3.0             # amplification du mouvement du nez vers la toile
SMOOTHING = 0.45       # 0..1 : plus haut = plus reactif, plus bas = plus lisse
MIN_STEP = 3.0         # distance mini entre deux points (unites toile, toile = 1000)
STROKE_WIDTH = 50      # epaisseur du trait (unites toile) pour PNG + police
HOLD_CONFIRM = 0.8     # secondes de pouce maintenu
HOLD_FINAL = 1.5       # secondes des deux mains maintenues
COOLDOWN = 1.5         # pause sans dessin apres validation / effacement
TRIM_ON_GESTURE = 0.4  # secondes de trace retirees quand un geste commence
FINGERS_TOGETHER = 0.38  # ecart max entre bouts de doigts (rapport a la paume)
# Zone centrale de l'image (fractions largeur/hauteur : gauche, droite, haut, bas).
# Le bout du pouce dans cette zone leve le pinceau : le curseur bouge sans ecrire.
# Les gestes pouce haut / pouce bas ne comptent qu'en dehors de cette zone.
PEN_UP_ZONE = (0.30, 0.70, 0.15, 0.85)
PNG_SIZE = 1024
CAP_LINE = 100         # repere haut des majuscules dans la toile (0..1000)
BASE_LINE = 800        # ligne de base dans la toile (0..1000)

WIN = "Alphabet au Nez"
DISPLAY_W, DISPLAY_H = 1280, 720
PROC_W, PROC_H = 960, 540

FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"


def glyph_name(c):
    return DIGIT_NAMES[int(c)] if c.isdigit() else c


# ----------------------------------------------------------------- gestes
def _d(a, b):
    return float(np.hypot(*(a - b)))


def _palm(h):
    return _d(h[0], h[9]) + 1e-6


def _four_folded(h):
    return all(_d(h[m + 3], h[0]) < _d(h[m + 1], h[0]) for m in (5, 9, 13, 17))


def thumb_up(h):
    if not _four_folded(h):
        return False
    top = min(h[i][1] for i in (5, 9, 13, 17))
    return h[4][1] < h[3][1] < h[2][1] and (top - h[4][1]) > 0.35 * _palm(h)


def thumb_down(h):
    if not _four_folded(h):
        return False
    bottom = max(h[i][1] for i in (5, 9, 13, 17))
    return h[4][1] > h[3][1] > h[2][1] and (h[4][1] - bottom) > 0.35 * _palm(h)


def hand_up_fingers_together(h):
    for m in (5, 9, 13, 17):  # chaque doigt tendu vers le haut
        if not (h[m + 3][1] < h[m + 1][1] < h[m][1]):
            return False
    if h[0][1] < h[9][1]:
        return False
    gaps = [_d(h[8], h[12]), _d(h[12], h[16]), _d(h[16], h[20])]
    return max(gaps) / _palm(h) < FINGERS_TOGETHER


def pen_up_zone_px():
    l, r, t, b = PEN_UP_ZONE
    return int(l * DISPLAY_W), int(r * DISPLAY_W), int(t * DISPLAY_H), int(b * DISPLAY_H)


def thumb_in_center(h):
    """Vrai si le bout du pouce de cette main est dans la zone centrale."""
    x1, x2, y1, y2 = pen_up_zone_px()
    tx, ty = h[4]
    return x1 <= tx <= x2 and y1 <= ty <= y2


def pen_lift_requested(hands):
    return any(thumb_in_center(h) for h in hands)


def detect_gesture(hands, center_lifts_pen=False):
    if len(hands) >= 2 and all(hand_up_fingers_together(h) for h in hands[:2]):
        return "final"
    for h in hands:
        if center_lifts_pen and thumb_in_center(h):  # pouce au centre = pinceau leve
            continue
        if thumb_up(h):
            return "up"
        if thumb_down(h):
            return "down"
    return None


# ----------------------------------------------------------------- export
def next_index(folder, pattern):
    os.makedirs(folder, exist_ok=True)
    best = 0
    for f in os.listdir(folder):
        m = re.match(pattern, f, re.IGNORECASE)
        if m:
            best = max(best, int(m.group(1)))
    return best + 1


def render_mask(strokes, size, width_units=STROKE_WIDTH):
    mask = np.zeros((size, size), np.uint8)
    s = size / 1000.0
    th = max(1, int(round(width_units * s)))
    for st in strokes:
        pts = np.array([[p[0] * s, p[1] * s] for p in st], np.float32)
        if len(pts) == 1:
            cv2.circle(mask, (int(pts[0][0]), int(pts[0][1])), max(1, th // 2), 255, -1, cv2.LINE_AA)
        else:
            cv2.polylines(mask, [np.round(pts * 16).astype(np.int32)], False, 255, th, cv2.LINE_AA, shift=4)
    return mask


def save_png(path, strokes):
    mask = render_mask(strokes, PNG_SIZE)
    img = np.zeros((PNG_SIZE, PNG_SIZE, 4), np.uint8)  # trait noir, fond transparent
    img[..., 3] = mask
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError("Encodage PNG impossible")
    buf.tofile(path)


def glyph_outline(strokes):
    r = STROKE_WIDTH / 2.0
    geoms = []
    for st in strokes:
        pts = [(p[0], BASE_LINE - p[1]) for p in st]  # y vers le haut, ligne de base = 0
        if len(pts) == 1:
            geoms.append(Point(pts[0]).buffer(r, quad_segs=8))
        else:
            geoms.append(LineString(pts).buffer(r, quad_segs=8))
    if not geoms:
        return []
    u = unary_union(geoms).simplify(1.0, preserve_topology=True)
    if isinstance(u, Polygon):
        return [u]
    if isinstance(u, MultiPolygon):
        return list(u.geoms)
    return [g for g in getattr(u, "geoms", []) if isinstance(g, Polygon)]


def build_charstring(strokes, lsb=60):
    polys = [p for p in glyph_outline(strokes) if not p.is_empty]
    if not polys:
        pen = T2CharStringPen(500, None)
        return pen.getCharString(), 500, 0
    minx = min(p.bounds[0] for p in polys)
    maxx = max(p.bounds[2] for p in polys)
    dx = lsb - minx
    adv = int(round(maxx - minx + 2 * lsb))
    pen = T2CharStringPen(adv, None)
    xmin = None
    for poly in polys:
        poly = orient(poly, 1.0)  # contour exterieur anti-horaire (convention CFF)
        for ring in [poly.exterior] + list(poly.interiors):
            pts = []
            for x, y in list(ring.coords)[:-1]:
                p = (int(round(x + dx)), int(round(y)))
                if not pts or p != pts[-1]:
                    pts.append(p)
            if len(pts) > 1 and pts[0] == pts[-1]:
                pts.pop()
            if len(pts) < 3:
                continue
            pen.moveTo(pts[0])
            for p in pts[1:]:
                pen.lineTo(p)
            pen.closePath()
            mx = min(p[0] for p in pts)
            xmin = mx if xmin is None else min(xmin, mx)
    return pen.getCharString(), adv, (xmin or 0)


def save_otf(path, glyphs, n):
    order = [".notdef", "space"] + [glyph_name(c) for c in CHARS]
    charstrings, metrics = {}, {}

    pen = T2CharStringPen(500, None)
    for a, b in (((50, 0), (450, 700)), ((100, 50), (400, 650))):
        pts = [a, (a[0], b[1]), b, (b[0], a[1])] if a == (100, 50) else [a, (b[0], a[1]), b, (a[0], b[1])]
        pen.moveTo(pts[0])
        for p in pts[1:]:
            pen.lineTo(p)
        pen.closePath()
    charstrings[".notdef"] = pen.getCharString()
    metrics[".notdef"] = (500, 50)

    charstrings["space"] = T2CharStringPen(350, None).getCharString()
    metrics["space"] = (350, 0)

    cmap = {32: "space"}
    for c in CHARS:
        g = glyph_name(c)
        cs, adv, xmin = build_charstring(glyphs.get(c, []))
        charstrings[g] = cs
        metrics[g] = (adv, xmin)
        cmap[ord(c)] = g
        if c.isalpha():
            cmap[ord(c.lower())] = g  # minuscules = memes formes

    family = "Alphabet Nez %d" % n
    ps = "AlphabetNez%d-Regular" % n
    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupCFF(ps, {"FullName": family + " Regular"}, charstrings, {})
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=900, descent=-300)
    fb.setupNameTable({"familyName": family, "styleName": "Regular",
                       "uniqueFontIdentifier": ps, "fullName": family + " Regular",
                       "psName": ps, "version": "Version 1.0"})
    fb.setupOS2(sTypoAscender=900, sTypoDescender=-300, sTypoLineGap=0,
                usWinAscent=1000, usWinDescent=300, sCapHeight=BASE_LINE - CAP_LINE,
                sxHeight=450, achVendID="NONE")
    fb.setupPost()
    fb.save(path)


def export_all(glyphs, img_dir=DIR_IMAGES, font_dir=DIR_FONT):
    n_img = next_index(img_dir, r"^(\d+)_[A-Z0-9]\.png$")
    for c in CHARS:
        save_png(os.path.join(img_dir, "%d_%s.png" % (n_img, c)), glyphs.get(c, []))
    n_font = next_index(font_dir, r"^(\d+)_Font\.otf$")
    font_path = os.path.join(font_dir, "%d_Font.otf" % n_font)
    save_otf(font_path, glyphs, n_font)
    return n_img, n_font, font_path


# ----------------------------------------------------------------- texte (accents)
_font_cache = {}


def _pil_font(size, bold):
    key = (size, bold)
    if key not in _font_cache:
        try:
            _font_cache[key] = ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
        except OSError:
            _font_cache[key] = ImageFont.load_default()
    return _font_cache[key]


def draw_texts(img, texts):
    if not texts:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for t in texts:
        text, xy, size, color = t[:4]
        anchor = t[4] if len(t) > 4 else "la"
        bold = t[5] if len(t) > 5 else False
        d.text(xy, text, font=_pil_font(size, bold), fill=color, anchor=anchor)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ----------------------------------------------------------------- application
class App:
    def __init__(self):
        self.state = "start"
        self.idx = 0
        self.glyphs = {c: [] for c in CHARS}
        self.strokes = []
        self.pen_down = False
        self.center = None
        self.smooth = None
        self.cursor = None
        self.cooldown_until = 0.0
        self.g_cur, self.g_start, self.g_fired, self.g_progress = None, 0.0, False, 0.0
        self.msg, self.msg_until = "", 0.0
        self.thumbs = None
        self.export_text = []
        self.quit_at = None
        self.drawing_now = False
        self.pen_lifted = False

    # --- etat
    def flash(self, text, now, dur=1.5):
        self.msg, self.msg_until = text, now + dur

    def break_stroke(self):
        self.pen_down = False

    def trim_since(self, t0):
        kept = []
        for st in self.strokes:
            st = [p for p in st if p[2] <= t0]
            if st:
                kept.append(st)
        self.strokes = kept
        self.break_stroke()

    def add_point(self, x, y, now):
        if not self.pen_down:
            self.strokes.append([(x, y, now)])
            self.pen_down = True
            return
        lx, ly, _ = self.strokes[-1][-1]
        if math.hypot(x - lx, y - ly) >= MIN_STEP:
            self.strokes[-1].append((x, y, now))

    def enter_final(self):
        self.state = "final"
        self.thumbs = {c: render_mask(self.glyphs[c], 78, STROKE_WIDTH * 1.4) for c in CHARS}

    def relevant(self, g):
        if self.state == "start":
            return g == "up"
        if self.state == "draw":
            return g in ("up", "down")
        if self.state == "final":
            return g in ("final", "down")
        return False

    def on_gesture(self, g, now):
        if self.state == "start" and g == "up":
            if self.smooth is None:
                self.flash("Nez non détecté : mets-toi face à la caméra", now)
                return
            self.center = self.smooth
            self.state = "draw"
            self.strokes = []
            self.cooldown_until = now + COOLDOWN
        elif self.state == "draw" and g == "up":
            if not self.strokes:
                self.flash("Dessine d'abord la lettre", now)
                return
            c = CHARS[self.idx]
            self.glyphs[c] = [[(p[0], p[1]) for p in st] for st in self.strokes]
            self.strokes = []
            self.idx += 1
            self.flash("%s validé !" % c, now)
            self.cooldown_until = now + COOLDOWN
            if self.idx >= len(CHARS):
                self.enter_final()
        elif self.state == "draw" and g == "down":
            if self.strokes:
                self.strokes = []
                self.flash("Effacé, recommence %s" % CHARS[self.idx], now)
            elif self.idx > 0:
                self.idx -= 1
                c = CHARS[self.idx]
                self.strokes = [[(p[0], p[1], 0.0) for p in st] for st in self.glyphs[c]]
                self.glyphs[c] = []
                self.flash("Retour à %s" % c, now)
            self.cooldown_until = now + COOLDOWN
        elif self.state == "final" and g == "down":
            self.idx = len(CHARS) - 1
            c = CHARS[self.idx]
            self.strokes = [[(p[0], p[1], 0.0) for p in st] for st in self.glyphs[c]]
            self.glyphs[c] = []
            self.state = "draw"
            self.flash("Retour à %s" % c, now)
            self.cooldown_until = now + COOLDOWN
        elif self.state == "final" and g == "final":
            try:
                n_img, n_font, font_path = export_all(self.glyphs)
                self.export_text = [
                    "Alphabet exporté !",
                    "Images : %s\\%d_A.png ... %d_9.png" % (DIR_IMAGES, n_img, n_img),
                    "Police : %s" % font_path,
                ]
                print("\n".join(self.export_text))
            except Exception as e:  # noqa: BLE001
                self.export_text = ["Erreur d'export :", str(e)]
                print("Erreur d'export :", e)
            self.state = "done"
            self.quit_at = now + 6

    # --- boucle
    def update(self, now, nose, hands):
        if nose is not None:
            if self.smooth is None:
                self.smooth = nose
            else:
                a = SMOOTHING
                self.smooth = (self.smooth[0] + a * (nose[0] - self.smooth[0]),
                               self.smooth[1] + a * (nose[1] - self.smooth[1]))
            if self.center is not None:
                k = 1000.0 * GAIN / DISPLAY_H
                cx = 500 + (self.smooth[0] - self.center[0]) * k
                cy = (CAP_LINE + BASE_LINE) / 2 + (self.smooth[1] - self.center[1]) * k
                self.cursor = (min(1000.0, max(0.0, cx)), min(1000.0, max(0.0, cy)))
        else:
            self.smooth = None
            self.cursor = None

        g = detect_gesture(hands, center_lifts_pen=(self.state == "draw"))
        if g is not None and not self.relevant(g):
            g = None
        if g != self.g_cur:
            if g in ("up", "down") and self.state == "draw" and self.g_cur is None:
                self.trim_since(now - TRIM_ON_GESTURE)
            self.g_cur, self.g_start, self.g_fired = g, now, False
            self.break_stroke()
        hold = HOLD_FINAL if g == "final" else HOLD_CONFIRM
        self.g_progress = 0.0 if (g is None or self.g_fired) else min(1.0, (now - self.g_start) / hold)
        if g is not None and not self.g_fired and now - self.g_start >= hold:
            self.g_fired = True
            self.on_gesture(g, now)

        self.pen_lifted = self.state == "draw" and g is None and pen_lift_requested(hands)
        self.drawing_now = (self.state == "draw" and now >= self.cooldown_until
                            and g is None and self.cursor is not None and not self.pen_lifted)
        if self.drawing_now:
            self.add_point(self.cursor[0], self.cursor[1], now)
        else:
            self.break_stroke()

        if self.quit_at is not None and now >= self.quit_at:
            self.state = "quit"

    def handle_key(self, k, now):
        if k == 27:
            self.state = "quit"
        elif k == 32:
            if self.state in ("start", "draw"):
                self.on_gesture("up", now)
        elif k == 8:
            if self.state in ("draw", "final"):
                self.on_gesture("down", now)
        elif k == 13:
            if self.state == "final":
                self.on_gesture("final", now)
        elif k in (ord("c"), ord("C")):
            if self.smooth is not None and self.state != "start":
                self.center = self.smooth
                self.flash("Nez recentré", now)

    # --- affichage
    def render(self, frame, nose, hands, now):
        H, W = frame.shape[:2]
        out = (frame * 0.4).astype(np.uint8)
        texts = []
        for h in hands:
            for p in h:
                cv2.circle(out, (int(p[0]), int(p[1])), 3, (200, 200, 200), -1, cv2.LINE_AA)
        if nose is not None:
            cv2.circle(out, (int(nose[0]), int(nose[1])), 7, (60, 60, 255), -1, cv2.LINE_AA)
        S = 560
        x0, y0 = (W - S) // 2, 95

        if self.state in ("start", "draw"):
            roi = out[y0:y0 + S, x0:x0 + S]
            out[y0:y0 + S, x0:x0 + S] = (roi * 0.12 + 255 * 0.88).astype(np.uint8)
            sc = S / 1000.0
            for yy, col in ((CAP_LINE, (230, 200, 160)), (BASE_LINE, (170, 170, 240))):
                cv2.line(out, (x0, y0 + int(yy * sc)), (x0 + S, y0 + int(yy * sc)), col, 1, cv2.LINE_AA)
            cv2.rectangle(out, (x0, y0), (x0 + S, y0 + S), (120, 120, 120), 1)

        if self.state == "start":
            texts += [
                ("Alphabet au Nez", (W // 2, y0 + 150), 46, (20, 20, 20), "mm", True),
                ("Place ton nez au centre de la caméra,", (W // 2, y0 + 250), 26, (40, 40, 40), "mm"),
                ("puis lève le pouce pour commencer.", (W // 2, y0 + 290), 26, (40, 40, 40), "mm"),
                ("Pouce au centre = lever le pinceau  ·  Pouce haut / bas sur le côté = valider / recommencer",
                 (W // 2, y0 + 380), 15, (90, 90, 90), "mm"),
                ("Fin : deux mains levées, doigts collés", (W // 2, y0 + 412), 20, (90, 90, 90), "mm"),
            ]

        elif self.state == "draw":
            # zone ou mettre le doigt pour lever le pinceau (pointilles par-dessus la toile)
            zx1, zx2, zy1, zy2 = pen_up_zone_px()
            zcol = (255, 170, 60) if self.pen_lifted else (150, 150, 150)
            zth = 3 if self.pen_lifted else 1
            for xa in range(zx1, zx2, 16):
                cv2.line(out, (xa, zy1), (min(xa + 8, zx2), zy1), zcol, zth)
                cv2.line(out, (xa, zy2), (min(xa + 8, zx2), zy2), zcol, zth)
            for ya in range(zy1, zy2, 16):
                cv2.line(out, (zx1, ya), (zx1, min(ya + 8, zy2)), zcol, zth)
                cv2.line(out, (zx2, ya), (zx2, min(ya + 8, zy2)), zcol, zth)
            sc = S / 1000.0
            th = max(1, int(STROKE_WIDTH * sc))
            for st in self.strokes:
                pts = np.array([[x0 + p[0] * sc, y0 + p[1] * sc] for p in st], np.int32)
                if len(pts) == 1:
                    cv2.circle(out, tuple(pts[0]), th // 2, (0, 0, 0), -1, cv2.LINE_AA)
                else:
                    cv2.polylines(out, [pts], False, (0, 0, 0), th, cv2.LINE_AA)
            if self.cursor is not None:
                cpos = (int(x0 + self.cursor[0] * sc), int(y0 + self.cursor[1] * sc))
                if self.pen_lifted:
                    col = (255, 170, 60)  # bleu : pinceau leve
                elif self.drawing_now:
                    col = (60, 200, 60)
                else:
                    col = (0, 160, 255)
                cv2.circle(out, cpos, 10, col, 2, cv2.LINE_AA)
                if self.pen_lifted:
                    cv2.circle(out, cpos, 3, col, -1, cv2.LINE_AA)
            c = CHARS[self.idx]
            texts += [
                (c, (x0 // 2, H // 2 - 20), 220, (255, 255, 255), "mm", True),
                ("à dessiner", (x0 // 2, H // 2 + 110), 24, (200, 200, 200), "mm"),
                ("%d / %d" % (self.idx + 1, len(CHARS)), (W // 2, 50), 30, (255, 255, 255), "mm", True),
                ("Pouce au centre = lever le pinceau  ·  Hors du cadre : pouce haut = valider, pouce bas = recommencer",
                 (W // 2, H - 22), 17, (210, 210, 210), "mm"),
            ]
            if self.pen_lifted and now >= self.cooldown_until:
                texts.append(("Pinceau levé : déplace-toi sans écrire",
                              (W // 2, y0 + S - 30), 22, (200, 120, 30), "mm", True))
            if now < self.cooldown_until:
                texts.append(("Replace-toi… le trait reprend dans %.1f s" % (self.cooldown_until - now),
                              (W // 2, y0 + S - 30), 22, (0, 110, 220), "mm", True))
            elif self.cursor is None:
                texts.append(("Nez non détecté", (W // 2, y0 + S - 30), 22, (30, 30, 220), "mm", True))

        elif self.state == "final":
            cell, gap, cols = 78, 8, 6
            gw = cols * cell + (cols - 1) * gap
            gx, gy = (W - gw) // 2, 80
            for i, c in enumerate(CHARS):
                r, q = divmod(i, cols)
                cx, cy = gx + q * (cell + gap), gy + r * (cell + gap)
                tile = 255 - self.thumbs[c]
                out[cy:cy + cell, cx:cx + cell] = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
                texts.append((c, (cx + 4, cy + 2), 13, (150, 150, 150), "la"))
            texts += [
                ("Alphabet terminé !", (W // 2, 50), 32, (255, 255, 255), "mm", True),
                ("Lève les deux mains, doigts collés, pour valider et exporter",
                 (W // 2, H - 55), 22, (255, 255, 255), "mm", True),
                ("Pouce bas = refaire le 9   ·   Entrée = valider au clavier",
                 (W // 2, H - 22), 18, (200, 200, 200), "mm"),
            ]

        elif self.state == "done":
            for i, line in enumerate(self.export_text):
                texts.append((line, (W // 2, H // 2 - 60 + i * 50), 34 if i == 0 else 20,
                              (255, 255, 255), "mm", i == 0))

        if self.g_progress > 0:
            bw = 420
            bx, by = (W - bw) // 2, H - 95
            col = {"up": (60, 200, 60), "down": (60, 60, 230), "final": (230, 160, 40)}.get(self.g_cur, (200, 200, 200))
            cv2.rectangle(out, (bx, by), (bx + bw, by + 14), (80, 80, 80), -1)
            cv2.rectangle(out, (bx, by), (bx + int(bw * self.g_progress), by + 14), col, -1)
            label = {"up": "Validation…", "down": "Effacement…", "final": "Validation finale…"}.get(self.g_cur, "")
            texts.append((label, (W // 2, by - 16), 20, (255, 255, 255), "mm", True))

        if now < self.msg_until:
            texts.append((self.msg, (W // 2, 85 if self.state != "final" else 70), 26, (255, 230, 120), "mm", True))

        return draw_texts(out, texts)


def main():
    import mediapipe as mp

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_H)
    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam (CAMERA_INDEX = %d)." % CAMERA_INDEX)
        return 1

    face = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False,
                                           min_detection_confidence=0.5, min_tracking_confidence=0.5)
    hands_model = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0,
                                           min_detection_confidence=0.6, min_tracking_confidence=0.5)
    app = App()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, DISPLAY_W, DISPLAY_H)
    fullscreen = False
    fails = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails > 60:
                print("La webcam ne renvoie plus d'image.")
                break
            continue
        fails = 0
        frame = cv2.flip(frame, 1)
        if frame.shape[1] != DISPLAY_W or frame.shape[0] != DISPLAY_H:
            fh, fw = frame.shape[:2]  # recadrage 16:9 (pas de deformation)
            target_h = int(fw * DISPLAY_H / DISPLAY_W)
            if target_h <= fh:
                top = (fh - target_h) // 2
                frame = frame[top:top + target_h]
            else:
                target_w = int(fh * DISPLAY_W / DISPLAY_H)
                left = (fw - target_w) // 2
                frame = frame[:, left:left + target_w]
            frame = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
        rgb = cv2.cvtColor(cv2.resize(frame, (PROC_W, PROC_H)), cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        fr = face.process(rgb)
        hr = hands_model.process(rgb)

        nose = None
        if fr.multi_face_landmarks:
            lm = fr.multi_face_landmarks[0].landmark[1]  # bout du nez
            nose = (lm.x * DISPLAY_W, lm.y * DISPLAY_H)
        hands = [np.array([[p.x * DISPLAY_W, p.y * DISPLAY_H] for p in h.landmark], np.float32)
                 for h in (hr.multi_hand_landmarks or [])]

        now = time.time()
        app.update(now, nose, hands)
        cv2.imshow(WIN, app.render(frame, nose, hands, now))

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("f"), ord("F")):
            fullscreen = not fullscreen
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
        elif k != 255:
            app.handle_key(k, now)
        if app.state == "quit":
            break
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def _test_export(folder):
    """Genere des traces synthetiques (boucles, traits multiples) et exporte."""
    glyphs = {}
    for i, c in enumerate(CHARS):
        ang = np.linspace(0, 2 * np.pi, 60)
        loop = [(500 + 220 * np.cos(a), 450 + 300 * np.sin(a)) for a in ang]  # trou (contre-forme)
        bar = [(200 + 20 * i, 800), (800, 100 + 10 * i)]                      # chevauchement
        dot = [(150, 150)]                                                     # point isole
        glyphs[c] = [loop, bar, dot] if i % 2 == 0 else [bar, dot]
    return export_all(glyphs, os.path.join(folder, "img"), os.path.join(folder, "font"))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--test-export":
        print(_test_export(sys.argv[2]))
        print(_test_export(sys.argv[2]))
    else:
        sys.exit(main())
