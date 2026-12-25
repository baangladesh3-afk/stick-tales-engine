#!/usr/bin/env python3
"""Stick Tales Engine — example story "MOM'S CAKE!!".

A procedural 2D stick-figure animation rendered frame by frame with Pillow,
with synthesized music/SFX (NumPy) piped to ffmpeg. Features:
- 2x supersampled anti-aliased rendering (2160x3840 -> 1080x1920 @ 30fps, 33.0s)
- Multi-layer parallax cozy home interior (moonlit window, volumetric light, solid staircase
  with runner/balusters/under-stair door, portraits, plants, lamp glow, hardwood floor, rug)
- Cuter expressive articulated characters (MOM pink dress + bow, BIG BRO blue hoodie + cap,
  LIL BRO yellow tee) with eye-tracking, blinking, both rotated shoes, and layered depth
- True animation principles: Catmull-Rom/eased curves, anticipation holds/crouches, squash &
  stretch, velocity-driven secondary motion (dress sway, bow/hair flop, hoodie drawstrings,
  trailing candle flames, flying laundry)
- Dynamic camera with smooth tracking, zoom punches, subtle tilt feel, and damped impact shake
- Clean frame-1 huge hook "MOM'S CAKE!!", elastic dialogue bubbles, dedicated clean cover
- Rich music + synced cartoon SFX (no narration)
"""
import argparse
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
SS = 2  # 2x supersampling for crisp anti-aliased lines and shapes
SW, SH = W * SS, H * SS
FPS = 30
DUR = 33.0
N_FRAMES = int(round(DUR * FPS))

# Output defaults to ./output next to wherever you run the command.
# Override with --output DIR or the STICK_TALES_OUTPUT environment variable.
OUT = os.environ.get("STICK_TALES_OUTPUT", os.path.join(os.getcwd(), "output"))
WORK = os.path.join(OUT, "work")

# Font lookup: set STICK_TALES_FONT_DIR to a folder with Noto Sans fonts,
# otherwise common system locations are tried, then Pillow's default font.
_FONT_DIR = os.environ.get("STICK_TALES_FONT_DIR", "")
_FONT_CANDIDATES = {
    "black": ["NotoSans-Black.ttf", "DejaVuSans-Bold.ttf"],
    "italic": ["NotoSans-BlackItalic.ttf", "NotoSans-BoldItalic.ttf", "DejaVuSans-Bold.ttf"],
    "bold": ["NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
}
_FONT_SEARCH_DIRS = [d for d in [
    _FONT_DIR,
    "/usr/share/fonts/truetype/noto",
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts",
    "/System/Library/Fonts",
    "C:\\Windows\\Fonts",
] if d]

def _find_font(style):
    for name in _FONT_CANDIDATES.get(style, _FONT_CANDIDATES["bold"]):
        for folder in _FONT_SEARCH_DIRS:
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    return None

_FONT_CACHE = {}
def get_font(size, style="black"):
    key = (int(round(size)), style)
    if key not in _FONT_CACHE:
        path = _find_font(style)
        if path:
            _FONT_CACHE[key] = ImageFont.truetype(path, max(8, key[0]))
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]

# ---------- Math & Easing ----------
def clamp(v, a=0.0, b=1.0):
    return a if v < a else (b if v > b else v)

def lerp(a, b, t):
    return a + (b - a) * t

def smoothstep(t):
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)

def smootherstep(t):
    t = clamp(t)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

def ease_out_cubic(t):
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3

def ease_in_cubic(t):
    t = clamp(t)
    return t * t * t

def ease_out_back(t, s=1.70158):
    t = clamp(t) - 1.0
    return 1.0 + (s + 1.0) * (t ** 3) + s * (t ** 2)

def ease_in_back(t, s=1.4):
    t = clamp(t)
    return (s + 1.0) * (t ** 3) - s * (t ** 2)

def ease_out_elastic(t):
    t = clamp(t)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return (2.0 ** (-9.0 * t)) * math.sin((t * 10.0 - 0.75) * (2.0 * math.pi / 3.0)) + 1.0

def apply_ease(u, mode):
    if mode == "lin":
        return clamp(u)
    if mode == "in":
        return ease_in_cubic(u)
    if mode == "out":
        return ease_out_cubic(u)
    if mode == "back_out":
        return ease_out_back(u)
    if mode == "back_in":
        return ease_in_back(u)
    if mode == "smoother":
        return smootherstep(u)
    return smoothstep(u)

def vec(x, y, ang_deg, length):
    a = math.radians(ang_deg)
    return x + math.cos(a) * length, y + math.sin(a) * length

# ---------- World Constants ----------
# Staircase: 9 steps descending from top-left landing y=792 to FLOOR_Y=1620
FLOOR_Y = 1620
STAIR_X0 = 60
STAIR_Y0 = 792
STEP_W = 78
STEP_H = 92
N_STEPS = 9  # ends at x = 60 + 9*78 = 762, y = 1620

# Banana peel sits on step i=4: x in [372, 450], y = 1160
PEEL_X = 418.0
PEEL_Y = 1156.0

# Laundry basket sits on foreground floor at x=625, rim at y=1515, base at y=1705
BASKET_X = 625.0
BASKET_RIM_Y = 1515.0

# World bounding box for pre-rendered static background layers
WORLD_X0, WORLD_Y0 = -500, -160
WORLD_W, WORLD_H = 2600, 2400

# ---------- Character Animation Keyframes (Real Seconds: 0..33s) ----------
# Fields: x, y (hip), torso (deg), head (rel deg),
#         aLu, aLf (far arm upper, forearm rel), aRu, aRf (near arm upper, forearm rel),
#         lLu, lLf (far leg upper, shin rel), lRu, lRf (near leg upper, shin rel),
#         sq (squash/stretch: <1 squash, >1 stretch), facing (+1 right, -1 left)
FIELDS = ["x", "y", "torso", "head", "aLu", "aLf", "aRu", "aRf", "lLu", "lLf", "lRu", "lRf", "sq", "facing"]

def K(t, expr, ease, *vals):
    return (t, expr, ease, dict(zip(FIELDS, vals)))

# Lil Bro (scale=0.78, hip-to-sole ≈ 138px):
# Walks steps 0->3 carefully carrying cake, steps onto banana peel on step 4 (t=5.25),
# brief comedic freeze anticipation (5.25..5.65), slips & launches airborne (5.65..17.8),
# lands in left side of laundry basket (x=568) at t=17.8, dizzy then happy!
LIL_KEYS = [
    K(0.0,  "focus",  "ss",      136,  702, -84,  6,   36, -34,  30, -28,  78,  16, 102, -12, 1.00,  1),
    K(1.2,  "focus",  "ss",      192,  770, -83,  6,   36, -34,  30, -28,  96, -10,  76,  20, 1.00,  1),
    K(2.5,  "happy",  "ss",      262,  852, -82,  4,   36, -34,  30, -28,  78,  16, 100, -14, 1.00,  1),
    K(3.8,  "happy",  "ss",      334,  936, -82,  3,   36, -34,  30, -28,  96, -10,  76,  18, 1.00,  1),
    K(4.9,  "nervous","ss",      384,  996, -80,  4,   34, -32,  28, -26,  66,  24, 108, -18, 1.00,  1),
    # Foot touches banana peel on step 4 -> anticipation freeze hold!
    K(5.25, "shock",  "out",     402, 1018, -76, -8,   28, -26,  24, -22,  56,  14, 114, -14, 0.94,  1),
    K(5.60, "shock",  "lin",     408, 1022, -74,-12,   24, -24,  20, -20,  52,  10, 116, -12, 0.92,  1),
    # Slip release! Feet kick forward/up, torso snaps back, arms fling!
    K(5.95, "scream", "out",     462,  995, -42,-18,  -55, -35,-115,  30,  18, -45, 128,  32, 1.08,  1),
    K(6.8,  "scream", "ss",      525,  945,  -8,-22, -145, -28, -35, -62, -16, -58, 148,  48, 1.04,  1),
    # Slow-mo airborne tumble (stays slightly left/below Big Bro's high heroic dive!)
    K(9.4,  "scream", "ss",      555, 1005,  28,-18, -165,  22, -82, -55,  14, -70, 165,  45, 1.00,  1),
    K(12.4, "shock",  "ss",      568, 1145,  58,-10, -135,  38, -55, -48,  38, -62, 148,  58, 1.00,  1),
    K(15.2, "shock",  "in",      560, 1295,  82,  0, -110,  48, -35, -52,  58, -50, 130,  52, 1.02,  1),
    K(17.4, "shock",  "in",      550, 1465,  92,  8,  -85,  55, -20, -40,  70, -45, 118,  45, 1.08,  1),
    # Crash squash into left side of basket (x=548)!
    K(17.85,"dizzy",  "out",     548, 1555, -68, 14,  -65,  62,  12, -28,  65, -75, 110,  72, 0.72,  1),
    K(18.25,"dizzy",  "out",     548, 1568, -64, 16,  -72,  68,  18, -32,  65, -75, 110,  72, 0.68,  1),
    K(18.9, "dizzy",  "back_out",548, 1502, -80,  8,  -82,  55,  -8, -40,  68, -68, 106,  65, 1.12,  1),
    K(19.9, "dizzy",  "ss",      548, 1518, -84,  5,  -68,  48,  18, -44,  70, -60, 102,  58, 1.00,  1),
    # Snaps back to happy smile looking right toward Mom!
    K(20.9, "happy",  "ss",      548, 1516, -86,  4,  -52,  40,  22, -48,  70, -60, 102,  58, 1.00,  1),
    K(28.4, "happy",  "ss",      548, 1516, -86,  4,  -52,  40,  22, -48,  70, -60, 102,  58, 1.00,  1),
    # Finale celebration arms raised!
    K(29.1, "love",   "back_out",548, 1504, -86, -4, -125, -22, -52, -25,  70, -60, 102,  58, 1.06,  1),
    K(33.0, "love",   "ss",      548, 1512, -86, -2, -118, -18, -58, -22,  70, -60, 102,  58, 1.00,  1),
]

# Big Bro (scale=1.04, hip-to-sole ≈ 185px, floor y=1665 -> standing hip y=1480):
# Watches from bottom-left, spots banana peel, drops into anticipation crouch, sprints,
# dives heroically for cake, barely misses, tumbles into right side of basket (x=702)!
BIG_KEYS = [
    K(0.0,  "happy",  "ss",      175, 1480, -88, -6,  102,  12,  74, -20,  84,   8,  96,  -6, 1.00,  1),
    K(2.2,  "happy",  "ss",      182, 1480, -88, -8,  102,  12, -32, -55,  84,   8,  96,  -6, 1.00,  1),
    K(4.2,  "happy",  "ss",      186, 1480, -87, -6,  100,  12, -24, -48,  84,   8,  96,  -6, 1.00,  1),
    # Spots banana peel! Startled jump
    K(4.75, "shock",  "back_out",192, 1468, -82,-10,  -45, -30,-112,  22,  78,  18, 104, -14, 1.06,  1),
    K(5.55, "shock",  "ss",      198, 1478, -80,-10,  -42, -30,-110,  22,  76,  20, 106, -16, 1.02,  1),
    # Deep anticipation crouch before sprint!
    K(6.35, "hero",   "in",      202, 1516, -62,  8,  135,  32, 118,  28,  52,  66, 118, -58, 0.80,  1),
    K(6.75, "hero",   "lin",     206, 1520, -58, 10,  140,  34, 122,  30,  48,  70, 122, -62, 0.78,  1),
    # Explosive sprint across floor!
    K(7.45, "hero",   "out",     295, 1468, -56,  6,  -42, -58, 142,  38,  48,  52, 128, -54, 1.05,  1),
    K(8.95, "hero",   "lin",     485, 1452, -54,  4,  -48, -62, 146,  34,  44,  56, 132, -56, 1.02,  1),
    # Launch into high horizontal superhero dive!
    K(9.65, "hero",   "out",     575, 1320, -36,  2,  -22, -32, 152,  24,  42,  52, 140, -48, 1.08,  1),
    K(11.3, "hero",   "ss",      682, 1055, -14,  0,  -14, -10,  -4, -16, 152,  26, 166,  16, 1.06,  1),
    K(12.5, "hero",   "ss",      722,  972,  -8,  2,  -12,  -8,  -2, -12, 158,  22, 170,  12, 1.04,  1),
    # Near miss — arcs cleanly back toward basket (stays WELL LEFT of Mom & cake at x=950!)
    K(13.8, "shock",  "in",      695, 1095,  28,  8,  -32, -24,  18, -30, 142,  38, 160,  28, 1.00,  1),
    K(16.0, "shock",  "in",      662, 1275,  74,  8,  -95,  42, -35, -38, 108, -28, 145,  42, 1.00,  1),
    K(17.7, "shock",  "in",      690, 1458,  82, 10,  -98,  45, -28, -40,  86, -42, 132,  48, 1.08,  1),
    # Big splash crash into right side of basket (x=702), arms flail UP/LEFT away from cake!
    K(18.2, "dizzy",  "out",     702, 1576, -72, 12, -132,  52, -108, 42,  58, -72, 112,  70, 0.68,  1),
    K(18.95,"dizzy",  "back_out",702, 1500, -82,  8, -118,  46,  -88, 38,  62, -64, 108,  62, 1.13,  1),
    K(20.0, "dizzy",  "ss",      702, 1522, -84,  5,  -86,  42,  -48, 44,  65, -56, 104,  54, 1.00,  1),
    # Happy & talking to Mom!
    K(21.1, "happy",  "ss",      702, 1520, -86,  4,  -84,  42,   32, -52, 65, -56, 104,  54, 1.00,  1),
    K(22.1, "happy",  "back_out",702, 1514, -84,  2,  -84,  42,  -42, -26, 65, -56, 104,  54, 1.02,  1),
    K(24.9, "happy",  "ss",      702, 1520, -86,  4,  -84,  42,   32, -52, 65, -56, 104,  54, 1.00,  1),
    K(28.4, "love",   "ss",      702, 1520, -86,  4,  -84,  42,   32, -52, 65, -56, 104,  54, 1.00,  1),
    # Finale celebration arms raised!
    K(29.1, "love",   "back_out",702, 1506, -86, -4, -122, -20, -48, -24,  65, -56, 104,  54, 1.05,  1),
    K(33.0, "love",   "ss",      702, 1514, -86, -2, -114, -16, -54, -20,  65, -56, 104,  54, 1.00,  1),
]

# Mom (scale=0.98, hip-to-sole ≈ 174px, floor y=1665 -> standing hip y=1491, facing=-1 LEFT!):
# Stands cleanly at x=1095 so held cake (x≈958) has generous gap from Big Bro (x=702)!
MOM_KEYS = [
    K(0.0,  "happy",  "ss",     1420, 1491, -90,  0,   98, -10,  82,  10,  86,  -6,  94,   6, 1.00, -1),
    K(9.8,  "happy",  "ss",     1400, 1491, -90,  0,   98, -10,  82,  10,  86,  -6,  94,   6, 1.00, -1),
    # Enters & gasps seeing flying cake!
    K(11.4, "shock",  "out",    1265, 1485, -96,  8,  135,  32, 220, -25,  76, -18, 106,  14, 1.03, -1),
    # Rushes smoothly leftward into catch position
    K(13.6, "hero",   "ss",     1150, 1482, -98, 10,  156,  38, 178,  26,  68, -26, 114,  28, 1.01, -1),
    # Plants & raises arms ready to receive cake plate!
    K(15.3, "hero",   "ss",     1098, 1492, -94, 10,  164,  38, 154,  44,  82, -10,  98,  10, 0.98, -1),
    K(15.9, "focus",  "in",     1095, 1495, -92,  8,  158,  42, 148,  48,  84, -10,  96,  10, 0.96, -1),
    # CATCH! Cushion squash & follow-through rebound!
    K(16.18,"happy",  "out",    1095, 1516, -90,  2,  132,  56, 124,  62,  76, -24, 104,  24, 0.87, -1),
    K(16.55,"happy",  "back_out",1095,1486, -91,  0,  146,  46, 138,  52,  86,  -8,  94,   8, 1.04, -1),
    K(17.1, "love",   "ss",     1095, 1491, -90,  0,  142,  50, 134,  54,  86,  -6,  94,   6, 1.00, -1),
    # Reacts slightly surprised/amused when brothers crash into basket
    K(18.25,"shock",  "out",    1095, 1485, -88,  4,  145,  48, 137,  52,  86,  -6,  94,   6, 1.03, -1),
    K(19.5, "happy",  "ss",     1095, 1491, -90,  0,  142,  50, 134,  54,  86,  -6,  94,   6, 1.00, -1),
    # Warm loving smile during dialogue & finale
    K(25.1, "happy",  "ss",     1095, 1491, -90,  0,  142,  50, 134,  54,  86,  -6,  94,   6, 1.00, -1),
    K(25.6, "love",   "back_out",1095,1486, -92, -3,  145,  48, 137,  52,  86,  -6,  94,   6, 1.02, -1),
    K(28.6, "love",   "ss",     1095, 1491, -90, -2,  142,  50, 134,  54,  86,  -6,  94,   6, 1.00, -1),
    K(29.2, "love",   "back_out",1095,1484, -90, -4,  150,  46, 142,  50,  86,  -6,  94,   6, 1.03, -1),
    K(33.0, "love",   "ss",     1095, 1491, -90, -2,  144,  48, 136,  52,  86,  -6,  94,   6, 1.00, -1),
]

def sample_pose(keys, t):
    if t <= keys[0][0]:
        return keys[0][1], dict(keys[0][3])
    for i in range(len(keys) - 1):
        t0, e0, _, p0 = keys[i]
        t1, e1, mode, p1 = keys[i + 1]
        if t0 <= t <= t1:
            u = apply_ease((t - t0) / max(1e-4, t1 - t0), mode)
            expr = e0 if u < 0.45 else e1
            pose = {f: lerp(p0[f], p1[f], u) for f in FIELDS}
            return expr, pose
    return keys[-1][1], dict(keys[-1][3])

def get_walk_intensity(kind, t):
    if kind == "lil":
        if t < 5.05:
            return 1.0 * clamp((5.05 - t) / 0.35)
        return 0.0
    if kind == "big":
        if 6.85 < t < 9.55:
            return 1.85 * clamp((t - 6.85) / 0.25) * clamp((9.55 - t) / 0.25)
        return 0.0
    if kind == "mom":
        if 10.6 < t < 15.1:
            return 1.15 * clamp((t - 10.6) / 0.35) * clamp((15.1 - t) / 0.45)
        return 0.0
    return 0.0

def apply_procedural_motion(pose, kind, t):
    """Add walk cycle, subtle idle breathing, and dizzy head-shake."""
    p = dict(pose)
    walk = get_walk_intensity(kind, t)
    if walk > 0.01:
        freq = 5.4 if kind == "lil" else (10.5 if kind == "big" else 7.2)
        ph = t * freq
        stride = 28.0 if kind == "lil" else (40.0 if kind == "big" else 26.0)
        p["lLu"] += stride * math.sin(ph) * walk
        p["lRu"] += stride * math.sin(ph + math.pi) * walk
        knee_sgn = 1.0 if p["facing"] >= 0 else -1.0
        p["lLf"] += knee_sgn * 26.0 * max(0.0, math.sin(ph + 1.1)) * walk
        p["lRf"] += knee_sgn * 26.0 * max(0.0, math.sin(ph + math.pi + 1.1)) * walk
        if kind == "big":
            p["aLu"] += 38.0 * math.sin(ph + math.pi) * walk
            p["aRu"] += 38.0 * math.sin(ph) * walk
        elif kind == "mom":
            p["aLu"] += 16.0 * math.sin(ph + math.pi) * walk
            p["aRu"] += 16.0 * math.sin(ph) * walk
        p["y"] -= abs(math.sin(ph)) * (10.0 if kind == "lil" else 16.0) * walk
    else:
        # Gentle organic breathing when stationary
        br = math.sin(t * 2.6 + (0.0 if kind == "lil" else (1.5 if kind == "big" else 3.1)))
        p["sq"] += br * 0.012
        p["y"] -= br * 2.2
        if kind == "big" and 1.2 < t < 4.5:
            # Cheerful hand wave!
            p["aRf"] += math.sin(t * 10.0) * 18.0
    # Comedic head-shake clearing dizziness around t=20.0..20.7
    if kind in ("lil", "big") and 20.0 < t < 20.85:
        u = (t - 20.0) / 0.85
        p["head"] += math.sin(u * math.pi * 6.0) * 18.0 * math.sin(u * math.pi)
    # Joyful little bounce in finale
    if t > 29.0:
        ph = (t - 29.0) * 5.2 + (0.4 if kind == "big" else (0.9 if kind == "mom" else 0.0))
        b = abs(math.sin(ph))
        p["y"] -= b * (8.0 if kind != "mom" else 4.0)
        if kind != "mom":
            p["aLu"] += math.sin(ph * 2.0) * 8.0
            p["aRu"] -= math.sin(ph * 2.0) * 8.0
    return p

CHAR_SCALE = {"lil": 0.78, "big": 1.04, "mom": 0.98}

def compute_skeleton(p, kind):
    """Forward kinematics for a character pose -> joint dictionary."""
    sc = CHAR_SCALE[kind]
    sq = p["sq"]
    hip = (p["x"], p["y"])
    torso_l = 134.0 * sc * sq
    shoulder = vec(hip[0], hip[1], p["torso"], torso_l)
    head_r = (66.0 * sc) * (1.0 + (1.0 - sq) * 0.25)
    head_c = vec(shoulder[0], shoulder[1], p["torso"] + p["head"] * 0.85, head_r + 12.0 * sc)

    u_arm, f_arm = 76.0 * sc, 72.0 * sc
    u_leg, f_leg = 82.0 * sc * sq, 78.0 * sc

    eL = vec(shoulder[0], shoulder[1], p["aLu"], u_arm)
    hL = vec(eL[0], eL[1], p["aLu"] + p["aLf"], f_arm)
    eR = vec(shoulder[0], shoulder[1], p["aRu"], u_arm)
    hR = vec(eR[0], eR[1], p["aRu"] + p["aRf"], f_arm)

    kL = vec(hip[0], hip[1], p["lLu"], u_leg)
    fL = vec(kL[0], kL[1], p["lLu"] + p["lLf"], f_leg)
    kR = vec(hip[0], hip[1], p["lRu"], u_leg)
    fR = vec(kR[0], kR[1], p["lRu"] + p["lRf"], f_leg)

    return {
        "sc": sc, "sq": sq, "hip": hip, "shoulder": shoulder, "head_c": head_c, "head_r": head_r,
        "eL": eL, "hL": hL, "eR": eR, "hR": hR, "kL": kL, "fL": fL, "kR": kR, "fR": fR,
    }

def hand_midpoint(kind, t):
    _, raw = sample_pose(LIL_KEYS if kind == "lil" else MOM_KEYS, t)
    p = apply_procedural_motion(raw, kind, t)
    sk = compute_skeleton(p, kind)
    return (0.5 * (sk["hL"][0] + sk["hR"][0]), 0.5 * (sk["hL"][1] + sk["hR"][1]))

# Precompute exact cake release and catch anchors from character FK!
CAKE_LAUNCH_T = 5.65
CAKE_CATCH_T = 16.05
_LAUNCH_HAND = hand_midpoint("lil", CAKE_LAUNCH_T)
_CATCH_HAND = hand_midpoint("mom", CAKE_CATCH_T)

def cake_state(t):
    """Returns (cx, cy, rot_deg, vx, vy) for cake center (plate bottom is ~54px below center)."""
    PLATE_OFF = 52.0
    if t <= CAKE_LAUNCH_T:
        hx, hy = hand_midpoint("lil", t)
        # Subtle careful wobble during walk, sharp tilt on anticipation freeze
        wob = math.sin(t * 5.4) * 3.0 if t < 5.05 else 0.0
        if t > 5.25:
            wob = lerp(0.0, -14.0, smoothstep((t - 5.25) / (CAKE_LAUNCH_T - 5.25)))
        return hx + 18.0, hy - PLATE_OFF, wob, 40.0, 20.0
    if t >= CAKE_CATCH_T:
        hx, hy = hand_midpoint("mom", t)
        # Tiny joyful settle tilt right after catch
        dt = t - CAKE_CATCH_T
        tilt = math.sin(dt * 12.0) * 6.0 * math.exp(-dt * 4.5)
        return hx - 14.0, hy - PLATE_OFF, -360.0 + tilt, 0.0, 0.0
    # Airborne slow-mo ballistic arc from exact launch hand to exact Mom catch hand!
    u = (t - CAKE_LAUNCH_T) / (CAKE_CATCH_T - CAKE_LAUNCH_T)
    # Slow-mo time-warp curve: fast pop off hands, hang majestically near apex, accelerate to catch!
    # Smooth monotonic warp s(u):
    s = 0.72 * u + 0.28 * (0.5 - 0.5 * math.cos(math.pi * u))
    # Actually invert slightly so apex hangs LONGER: fast launch (high slope near 0), slow middle!
    # Cubic with slow center: f(u) = u + 0.22 * sin(2*pi*u) / (2*pi) -> derivative = 1 + 0.22*cos(2*pi*u)
    # At u=0 and u=1, speed=1.22; at u=0.5 (apex), speed=0.78!
    w = u + 0.14 * math.sin(2.0 * math.pi * u) / math.pi * 1.4
    w = clamp(w)
    x0, y0 = _LAUNCH_HAND[0] + 18.0, _LAUNCH_HAND[1] - PLATE_OFF
    x1, y1 = _CATCH_HAND[0] - 14.0, _CATCH_HAND[1] - PLATE_OFF
    # Smooth horizontal travel + dramatic high parabolic arc peaking cleanly below headlines!
    cx = lerp(x0, x1, w)
    arc_h = 475.0
    cy = lerp(y0, y1, w) - arc_h * 4.0 * w * (1.0 - w)
    # Smooth full 360-degree flip so cake lands upright (-360 deg) cleanly on Mom's hands!
    rot = -14.0 + (-360.0 + 14.0) * smootherstep(w)
    # Approximate velocity for candle flame trailing
    dt = 0.04
    w2 = clamp((t + dt - CAKE_LAUNCH_T) / (CAKE_CATCH_T - CAKE_LAUNCH_T))
    w2 = clamp(w2 + 0.14 * math.sin(2.0 * math.pi * w2) / math.pi * 1.4)
    cx2 = lerp(x0, x1, w2)
    cy2 = lerp(y0, y1, w2) - arc_h * 4.0 * w2 * (1.0 - w2)
    return cx, cy, rot, (cx2 - cx) / dt, (cy2 - cy) / dt

# ---------- Dynamic Camera ----------
# (t, zoom, cx, cy)
CAM_KEYS = [
    (0.0,  0.96, 465,  990),  # Wide cozy framing: generous open sky/wall above Lil Bro for clean Frame-1 hook!
    (2.8,  1.04, 495, 1030),
    (4.9,  1.20, 445, 1060),  # Punch in toward Lil Bro & banana peel!
    (5.55, 1.28, 455, 1045),  # Tight comedic freeze beat on slip!
    (6.8,  1.12, 585,  955),  # Pull slightly back to show soaring cake + Big Bro crouching
    (9.8,  1.08, 675,  985),  # Track Big Bro's sprint & dive + spinning cake
    (12.6, 1.12, 765, 1005),  # Peak tension near-miss + Mom entering right
    (15.6, 1.12, 910, 1145),  # Follow falling cake right to Mom's waiting hands
    (16.25,1.18, 945, 1215),  # Heroic punch-in on Mom's catch (cleanly framed!)
    (17.5, 1.04, 785, 1240),  # Frame basket + Mom for crash
    (18.5, 1.02, 765, 1265),  # Brothers BOING in basket
    (21.5, 0.94, 810, 1135),  # Balanced heartwarming family dialogue shot
    (28.5, 0.94, 810, 1135),
    (33.0, 1.01, 815, 1155),  # Gentle warm finale push-in
]

def camera_at(t):
    s, cx, cy = CAM_KEYS[-1][1:]
    if t <= CAM_KEYS[0][0]:
        s, cx, cy = CAM_KEYS[0][1:]
    else:
        for i in range(len(CAM_KEYS) - 1):
            a, b = CAM_KEYS[i], CAM_KEYS[i + 1]
            if a[0] <= t <= b[0]:
                u = smootherstep((t - a[0]) / max(1e-4, b[0] - a[0]))
                s = lerp(a[1], b[1], u)
                cx = lerp(a[2], b[2], u)
                cy = lerp(a[3], b[3], u)
                break
    # Subtle organic handheld breath
    cx += math.sin(t * 0.9) * 3.0
    cy += math.cos(t * 0.7) * 2.5
    # Damped camera impact shakes
    sx, sy = 0.0, 0.0
    for t0, amp, freq in [(5.65, 10.0, 68.0), (16.05, 8.0, 58.0), (17.85, 12.0, 62.0), (18.20, 22.0, 74.0)]:
        dt = t - t0
        if 0.0 <= dt < 0.65:
            env = math.exp(-dt * 7.5) * amp
            sx += env * math.sin(dt * freq)
            sy += env * math.cos(dt * (freq * 1.17))
    return s, cx + sx, cy + sy

# ---------- Pre-rendered Rich Layered World Background ----------
def make_radial_glow(size, color_rgb, peak_alpha):
    """Smooth radial light halo using numpy (zero banding!)."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    r = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / c
    a = np.clip(1.0 - r, 0.0, 1.0) ** 2.1
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0] = color_rgb[0]
    arr[..., 1] = color_rgb[1]
    arr[..., 2] = color_rgb[2]
    arr[..., 3] = (a * peak_alpha).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")

def build_world_background():
    """Pre-render detailed cozy home interior at 1x world resolution (smooth gradients,
    wallpaper, arched moonlit window with curtains & volumetric moonbeam, framed family art,
    clock, sideboard + monstera plant, solid architectural staircase with crimson runner &
    balusters, hardwood floor planks, woven oval rug with tassels, standing floor lamp)."""
    W_BG, H_BG = WORLD_W, WORLD_H
    # 1. Smooth dusk plum-to-warm-twilight wall gradient via numpy (zero banding!)
    y_norm = np.linspace(0.0, 1.0, H_BG)[:, None]
    r = lerp(52, 86, np.clip(y_norm * 1.35, 0, 1))
    g = lerp(40, 62, np.clip(y_norm * 1.35, 0, 1))
    b = lerp(90, 112, np.clip(y_norm * 1.35, 0, 1))
    # Subtle warm dusk blush near mid-wall
    warm = np.exp(-((y_norm - 0.58) / 0.28) ** 2)
    r = np.clip(r + warm * 26, 0, 255)
    g = np.clip(g + warm * 14, 0, 255)
    b = np.clip(b + warm * 8, 0, 255)
    wall_arr = np.zeros((H_BG, W_BG, 3), dtype=np.uint8)
    wall_arr[..., 0] = r.astype(np.uint8)
    wall_arr[..., 1] = g.astype(np.uint8)
    wall_arr[..., 2] = b.astype(np.uint8)
    # Keep img as RGB so ImageDraw.Draw(img, "RGBA") alpha-blends cleanly instead of replacing alpha!
    img = Image.fromarray(wall_arr, "RGB")
    d = ImageDraw.Draw(img, "RGBA")

    def P(wx, wy):
        return (wx - WORLD_X0, wy - WORLD_Y0)

    def paste_rgba(overlay, xy=(0, 0)):
        nonlocal d
        img.paste(overlay, xy, overlay)
        d = ImageDraw.Draw(img, "RGBA")

    # Subtle cozy wallpaper stripes + faint diamond damask dots (TRUE soft alpha-blended!)
    for wx in range(WORLD_X0, WORLD_X0 + WORLD_W, 76):
        x0, _ = P(wx, 0)
        d.rectangle([x0, 0, x0 + 34, P(0, 1340)[1]], fill=(255, 232, 255, 14))
    for wx in range(WORLD_X0 + 17, WORLD_X0 + WORLD_W, 152):
        for wy in range(140, 1300, 144):
            px, py = P(wx + (76 if (wy // 144) % 2 else 0), wy)
            d.polygon([(px, py - 6), (px + 5, py), (px, py + 6), (px - 5, py)], fill=(255, 235, 248, 22))

    # Crown molding at top of room
    d.rectangle([0, P(0, 0)[1], W_BG, P(0, 56)[1]], fill=(68, 54, 96, 255))
    d.line([0, P(0, 56)[1], W_BG, P(0, 56)[1]], fill=(180, 152, 134, 180), width=6)

    # --- Large Cozy Bay Window (right-center, x=830..1210, y=240..720) ---
    wx0, wy0 = P(830, 240)
    wx1, wy1 = P(1210, 720)
    # Night sky gradient inside window
    win_h = wy1 - wy0
    win_w = wx1 - wx0
    sky = np.zeros((win_h, win_w, 4), dtype=np.uint8)
    yn = np.linspace(0, 1, win_h)[:, None]
    sky[..., 0] = lerp(16, 44, yn).astype(np.uint8)
    sky[..., 1] = lerp(22, 54, yn).astype(np.uint8)
    sky[..., 2] = lerp(56, 108, yn).astype(np.uint8)
    sky[..., 3] = 255
    paste_rgba(Image.fromarray(sky, "RGBA"), (wx0, wy0))
    # Distant silhouette hills & cozy roof clipped strictly inside window!
    win_ov = Image.new("RGBA", (win_w, win_h), (0, 0, 0, 0))
    wd = ImageDraw.Draw(win_ov)
    wd.ellipse([-40, win_h - 95, 240, win_h + 70], fill=(22, 28, 62, 255))
    wd.ellipse([160, win_h - 110, win_w + 60, win_h + 70], fill=(18, 24, 54, 255))
    paste_rgba(win_ov, (wx0, wy0))
    # Crescent moon + soft moon glow
    mx, my = P(1105, 345)
    paste_rgba(make_radial_glow(190, (255, 240, 185), 95), (mx - 95, my - 95))
    d.ellipse([mx - 42, my - 42, mx + 42, my + 42], fill=(255, 242, 185, 255))
    d.ellipse([mx - 22, my - 48, mx + 52, my + 32], fill=(24, 32, 72, 255))
    # Window stars
    for sx, sy, sr in [(895, 310, 4), (965, 360, 3), (910, 465, 3), (1040, 445, 4), (1145, 480, 3), (985, 290, 2.5)]:
        px, py = P(sx, sy)
        d.ellipse([px - sr, py - sr, px + sr, py + sr], fill=(255, 250, 225, 235))
    # Soft diagonal volumetric moonlight shaft streaming into the room
    beam = Image.new("RGBA", (W_BG, H_BG), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam)
    bd.polygon([P(835, 250), P(1205, 250), P(860, 1620), P(360, 1620)], fill=(180, 205, 255, 26))
    beam = beam.filter(ImageFilter.GaussianBlur(24))
    paste_rgba(beam, (0, 0))
    # Window frame & mullions
    d.rounded_rectangle([wx0 - 12, wy0 - 12, wx1 + 12, wy1 + 12], 18, outline=(228, 208, 182, 255), width=16)
    d.rounded_rectangle([wx0 - 18, wy0 - 18, wx1 + 18, wy1 + 18], 22, outline=(90, 68, 84, 220), width=4)
    d.line([(wx0 + wx1) // 2, wy0, (wx0 + wx1) // 2, wy1], fill=(228, 208, 182, 255), width=10)
    d.line([wx0, (wy0 + wy1) // 2, wx1, (wy0 + wy1) // 2], fill=(228, 208, 182, 255), width=10)
    # Window sill
    d.rounded_rectangle([wx0 - 28, wy1 + 4, wx1 + 28, wy1 + 32], 10, fill=(236, 218, 192, 255), outline=(128, 98, 86, 255), width=4)
    # Soft cozy curtains framing left & right of window
    for side in (-1, 1):
        cx_edge = wx0 if side < 0 else wx1
        pts = [
            (cx_edge - side * 52, wy0 - 24),
            (cx_edge + side * 44, wy0 - 24),
            (cx_edge + side * 12, wy0 + 260),
            (cx_edge + side * 36, wy1 + 48),
            (cx_edge - side * 66, wy1 + 48),
            (cx_edge - side * 48, wy0 + 260),
        ]
        d.polygon(pts, fill=(138, 66, 98, 235), outline=(72, 34, 58, 255), width=4)
        # Curtain tieback
        d.line([(cx_edge - side * 52, wy0 + 260), (cx_edge + side * 14, wy0 + 260)], fill=(240, 198, 118, 255), width=10)
    # Curtain rod
    d.line([wx0 - 78, wy0 - 26, wx1 + 78, wy0 - 26], fill=(176, 138, 96, 255), width=9)
    d.ellipse([wx0 - 92, wy0 - 38, wx0 - 68, wy0 - 14], fill=(220, 178, 118, 255))
    d.ellipse([wx1 + 68, wy0 - 38, wx1 + 92, wy0 - 14], fill=(220, 178, 118, 255))

    # --- Cozy Framed Family Pictures (left wall, below hook zone so hook stays super clean!) ---
    # Picture 1: Family portrait (x=280..450, y=410..610)
    def draw_frame(fx, fy, fw, fh, bg_col, kind):
        x0, y0 = P(fx, fy)
        # Soft drop shadow
        d.rounded_rectangle([x0 + 8, y0 + 12, x0 + fw + 8, y0 + fh + 12], 12, fill=(20, 14, 34, 90))
        d.rounded_rectangle([x0, y0, x0 + fw, y0 + fh], 12, fill=(168, 122, 82, 255), outline=(92, 62, 42, 255), width=5)
        d.rounded_rectangle([x0 + 14, y0 + 14, x0 + fw - 14, y0 + fh - 14], 6, fill=(250, 245, 236, 255))
        # Draw inner artwork on a clipped sub-canvas so nothing ever spills outside the frame!
        in_w, in_h = fw - 48, fh - 48
        art = Image.new("RGBA", (in_w, in_h), bg_col + (255,))
        ad = ImageDraw.Draw(art)
        acx, acy = in_w // 2, in_h // 2
        if kind == "family":
            for dx, dy, r2, c2 in [(-32, 10, 16, (90, 170, 255)), (0, -4, 19, (255, 130, 175)), (32, 18, 14, (255, 210, 75))]:
                ad.ellipse([acx + dx - r2, acy + dy - r2, acx + dx + r2, acy + dy + r2], fill=(255, 244, 232))
                ad.pieslice([acx + dx - r2 * 1.3, acy + dy + r2 * 0.7, acx + dx + r2 * 1.3, acy + dy + r2 * 3.4], 180, 360, fill=c2)
            ad.ellipse([acx - 8, 14, acx + 2, 24], fill=(255, 110, 145))
            ad.ellipse([acx - 2, 14, acx + 8, 24], fill=(255, 110, 145))
            ad.polygon([(acx - 8, 21), (acx + 8, 21), (acx, 31)], fill=(255, 110, 145))
        elif kind == "heart_home":
            ad.ellipse([-24, acy + 12, in_w + 24, in_h + 44], fill=(134, 210, 152))
            ad.ellipse([acx + 14, 12, acx + 42, 40], fill=(255, 224, 110))
            ad.polygon([(acx - 26, acy + 28), (acx + 26, acy + 28), (acx + 26, acy - 6), (acx - 26, acy - 6)], fill=(255, 185, 150))
            ad.polygon([(acx - 34, acy - 4), (acx + 34, acy - 4), (acx, acy - 34)], fill=(224, 102, 118))
        paste_rgba(art, (x0 + 24, y0 + 24))

    draw_frame(260, 420, 175, 205, (232, 242, 255), "family")
    draw_frame(475, 455, 145, 170, (255, 242, 228), "heart_home")

    # Cozy round wall clock between pictures and window
    ckx, cky = P(710, 505)
    d.ellipse([ckx - 48 + 5, cky - 48 + 8, ckx + 48 + 5, cky + 48 + 8], fill=(20, 14, 34, 80))
    d.ellipse([ckx - 48, cky - 48, ckx + 48, cky + 48], fill=(250, 244, 232), outline=(168, 126, 86), width=9)
    for m in range(12):
        ang = math.radians(m * 30)
        d.line([ckx + math.cos(ang) * 32, cky + math.sin(ang) * 32,
                ckx + math.cos(ang) * 38, cky + math.sin(ang) * 38], fill=(90, 74, 70), width=3)
    d.line([ckx, cky, ckx + 18, cky - 16], fill=(46, 38, 52), width=5)
    d.line([ckx, cky, ckx - 6, cky - 28], fill=(46, 38, 52), width=4)
    d.ellipse([ckx - 5, cky - 5, ckx + 5, cky + 5], fill=(220, 90, 110))

    # --- Wainscoting & Chair Rail across ENTIRE wide world ---
    wy_rail = P(0, 1320)[1]
    wy_floor = P(0, FLOOR_Y)[1]
    d.rectangle([0, wy_rail, W_BG, wy_floor], fill=(70, 56, 94, 255))
    d.rectangle([0, wy_rail - 14, W_BG, wy_rail + 10], fill=(214, 184, 152, 255))
    d.line([0, wy_rail + 10, W_BG, wy_rail + 10], fill=(42, 32, 60, 180), width=5)
    for wx in range(WORLD_X0 + 20, WORLD_X0 + WORLD_W, 196):
        px, _ = P(wx, 0)
        d.rounded_rectangle([px, wy_rail + 34, px + 156, wy_floor - 38], 12,
                            fill=(80, 65, 108, 255), outline=(110, 92, 142, 255), width=4)
    # Baseboard trim
    d.rectangle([0, wy_floor - 26, W_BG, wy_floor], fill=(208, 178, 146, 255))
    d.line([0, wy_floor - 26, W_BG, wy_floor - 26], fill=(238, 214, 184, 255), width=4)

    # --- Background Sideboard & Potted Plant on Right (adds depth behind Mom!) ---
    sbx0, sby0 = P(1135, 1390)
    sbx1, sby1 = P(1475, FLOOR_Y)
    d.rounded_rectangle([sbx0, sby0, sbx1, sby1 - 24], 12, fill=(116, 78, 58, 255), outline=(66, 42, 32, 255), width=5)
    d.rectangle([sbx0 - 10, sby0 - 12, sbx1 + 10, sby0 + 10], fill=(154, 108, 76, 255), outline=(66, 42, 32, 255), width=4)
    for dx in (24, 178):
        d.rounded_rectangle([sbx0 + dx, sby0 + 28, sbx0 + dx + 136, sby1 - 52], 8,
                            fill=(102, 68, 50, 255), outline=(74, 48, 36, 255), width=4)
        d.ellipse([sbx0 + dx + 60, sby0 + 92, sbx0 + dx + 76, sby0 + 108], fill=(236, 198, 120, 255))
    # Potted leafy plant on sideboard (x=1225, y=1380)
    px, py = P(1225, 1380)
    for ang, ln, w2, col in [(-125, 125, 30, (56, 148, 94)), (-98, 145, 34, (72, 174, 108)),
                             (-72, 135, 32, (62, 160, 98)), (-48, 112, 28, (82, 184, 116))]:
        ex, ey = vec(px, py - 48, ang, ln)
        d.line([(px, py - 40), (ex, ey)], fill=(48, 118, 76), width=8)
        mx2, my2 = (px + ex) * 0.5 + (ex - px) * 0.15, (py - 40 + ey) * 0.5 + (ey - py + 40) * 0.15
        d.ellipse([mx2 - w2, my2 - w2 * 0.65, mx2 + w2, my2 + w2 * 0.65], fill=col, outline=(36, 94, 58), width=3)
    d.polygon([(px - 38, py - 58), (px + 38, py - 58), (px + 28, py), (px - 28, py)],
              fill=(216, 124, 92, 255), outline=(126, 66, 48, 255), width=4)
    d.rounded_rectangle([px - 44, py - 70, px + 44, py - 52], 6, fill=(232, 140, 106, 255), outline=(126, 66, 48, 255), width=4)

    # --- Hardwood Floor across ENTIRE wide world (y = 1620 .. 2240) ---
    fh = H_BG - wy_floor
    fl_arr = np.zeros((fh, W_BG, 4), dtype=np.uint8)
    yf = np.linspace(0, 1, fh)[:, None]
    fl_arr[..., 0] = lerp(128, 94, yf).astype(np.uint8)
    fl_arr[..., 1] = lerp(88, 62, yf).astype(np.uint8)
    fl_arr[..., 2] = lerp(60, 42, yf).astype(np.uint8)
    fl_arr[..., 3] = 255
    paste_rgba(Image.fromarray(fl_arr, "RGBA"), (0, wy_floor))
    # Horizontal plank seams + warm specular highlight lines
    y_cur = wy_floor
    step_y = 48
    while y_cur < H_BG:
        d.line([0, y_cur, W_BG, y_cur], fill=(74, 48, 32, 210), width=4)
        d.line([0, y_cur + 4, W_BG, y_cur + 4], fill=(164, 118, 82, 95), width=2)
        y_cur += int(step_y)
        step_y *= 1.12
    # Perspective vertical plank joints fanning from center vanishing point
    vp_x = P(640, 0)[0]
    for k in range(-10, 14):
        bx = vp_x + k * 210
        d.line([bx, wy_floor, bx + (bx - vp_x) * 0.55, H_BG], fill=(74, 48, 32, 175), width=3)

    # --- Plush Woven Oval Living Room Rug (x=140..1080, y=1650..1860) ---
    rx0, ry0 = P(130, 1650)
    rx1, ry1 = P(1080, 1855)
    # Soft rug shadow
    d.ellipse([rx0 - 6, ry0 + 8, rx1 + 6, ry1 + 12], fill=(32, 18, 16, 100))
    # Rug fringe border
    d.ellipse([rx0, ry0, rx1, ry1], fill=(224, 176, 112, 255), outline=(146, 98, 56, 255), width=5)
    d.ellipse([rx0 + 18, ry0 + 12, rx1 - 18, ry1 - 12], fill=(158, 52, 76, 255), outline=(238, 194, 120, 255), width=6)
    d.ellipse([rx0 + 84, ry0 + 36, rx1 - 84, ry1 - 36], fill=(182, 68, 94, 255), outline=(244, 206, 138, 170), width=4)
    d.ellipse([rx0 + 190, ry0 + 62, rx1 - 190, ry1 - 62], fill=(166, 58, 82, 255))

    # --- SOLID ARCHITECTURAL STAIRCASE (Zero gaps, zero floating boxes!) ---
    # 1. Solid enclosed under-stair wall following exact step outline
    under_pts = [P(WORLD_X0, STAIR_Y0), P(STAIR_X0, STAIR_Y0)]
    for i in range(N_STEPS):
        sx = STAIR_X0 + i * STEP_W
        sy = STAIR_Y0 + i * STEP_H
        under_pts.append(P(sx + STEP_W, sy))
        under_pts.append(P(sx + STEP_W, sy + STEP_H))
    under_pts.extend([P(STAIR_X0 + N_STEPS * STEP_W, FLOOR_Y), P(WORLD_X0, FLOOR_Y)])
    d.polygon(under_pts, fill=(84, 64, 98, 255), outline=(48, 34, 62, 255), width=5)

    # Diagonal wood stringer board along the side of the stairs
    stringer = [
        P(STAIR_X0 - 12, STAIR_Y0 + 18),
        P(STAIR_X0 + N_STEPS * STEP_W - 8, FLOOR_Y - 10),
        P(STAIR_X0 + N_STEPS * STEP_W - 8, FLOOR_Y + 26),
        P(STAIR_X0 - 12, STAIR_Y0 + 64),
    ]
    d.polygon(stringer, fill=(138, 94, 66, 255), outline=(74, 46, 32, 255), width=5)

    # Cute recessed under-stair closet door & wainscoting panels!
    door_x0, door_y0 = P(130, 1210)
    door_x1, door_y1 = P(330, FLOOR_Y - 12)
    d.rounded_rectangle([door_x0, door_y0, door_x1, door_y1], 14, fill=(104, 80, 118, 255), outline=(62, 46, 78, 255), width=5)
    d.rounded_rectangle([door_x0 + 22, door_y0 + 24, door_x1 - 22, door_y0 + 165], 8, fill=(92, 70, 108, 255), outline=(126, 102, 146, 255), width=3)
    d.rounded_rectangle([door_x0 + 22, door_y0 + 190, door_x1 - 22, door_y1 - 28], 8, fill=(92, 70, 108, 255), outline=(126, 102, 146, 255), width=3)
    d.ellipse([door_x1 - 44, door_y0 + 185, door_x1 - 24, door_y0 + 205], fill=(240, 202, 118, 255), outline=(136, 98, 42, 255), width=3)
    # Small under-stair panel to the right of the door
    p2x0, p2y0 = P(375, 1390)
    p2x1, p2y1 = P(535, FLOOR_Y - 26)
    d.rounded_rectangle([p2x0, p2y0, p2x1, p2y1], 10, fill=(96, 74, 112, 255), outline=(124, 100, 144, 255), width=4)

    # Top landing wood & runner
    lx0, ly0 = P(WORLD_X0, STAIR_Y0)
    lx1, ly1 = P(STAIR_X0 + 8, STAIR_Y0 + 34)
    d.rectangle([lx0, ly0, lx1, ly1], fill=(168, 116, 78, 255), outline=(82, 52, 34, 255), width=4)
    d.line([lx0, ly0 + 3, lx1, ly0 + 3], fill=(236, 192, 144, 255), width=6)

    # 2. Each step: shaded wooden riser + bullnose wooden tread + plush crimson runner + brass rod!
    for i in range(N_STEPS):
        sx = STAIR_X0 + i * STEP_W
        sy = STAIR_Y0 + i * STEP_H
        x0, y0 = P(sx, sy)
        x1, y1 = P(sx + STEP_W, sy + STEP_H)
        # Riser face (vertical front)
        d.rectangle([x0, y0, x1, y1], fill=(134, 92, 62, 255), outline=(78, 50, 34, 255), width=4)
        # Red plush carpet runner on riser
        d.rectangle([x0 + 14, y0 + 10, x1 - 12, y1 - 2], fill=(176, 44, 66, 255))
        d.line([x0 + 18, y0 + 10, x0 + 18, y1 - 2], fill=(240, 192, 112, 220), width=3)
        d.line([x1 - 16, y0 + 10, x1 - 16, y1 - 2], fill=(240, 192, 112, 220), width=3)
        # Wooden bullnose tread lip on top
        d.rounded_rectangle([x0 - 6, y0 - 6, x1 + 8, y0 + 16], 7, fill=(192, 138, 92, 255), outline=(82, 52, 34, 255), width=4)
        # Tread top specular highlight
        d.line([x0 - 2, y0 - 2, x1 + 4, y0 - 2], fill=(244, 206, 158, 255), width=4)
        # Runner top edge + shiny brass stair rod under lip
        d.rectangle([x0 + 14, y0 - 4, x1 - 12, y0 + 10], fill=(198, 54, 78, 255))
        d.line([x0 + 12, y0 + 16, x1 - 10, y0 + 16], fill=(238, 198, 114, 255), width=5)

    # 3. Handrail & balusters cleanly anchored to every step!
    rail_y_off = 184
    rail_pts = [P(WORLD_X0, STAIR_Y0 - rail_y_off), P(STAIR_X0, STAIR_Y0 - rail_y_off),
                P(STAIR_X0 + N_STEPS * STEP_W, FLOOR_Y - rail_y_off)]
    # Balusters from every step straight up to handrail
    for i in range(N_STEPS):
        bx = STAIR_X0 + i * STEP_W + STEP_W * 0.5
        by_bot = STAIR_Y0 + i * STEP_H - 4
        by_top = STAIR_Y0 - rail_y_off + (bx - STAIR_X0) * (STEP_H / STEP_W)
        p_bot, p_top = P(bx, by_bot), P(bx, by_top)
        d.line([p_bot, p_top], fill=(82, 54, 38, 255), width=13)
        d.line([p_bot, p_top], fill=(214, 174, 122, 255), width=7)
    # Top and bottom sturdy newel posts
    for nx, ny_bot in [(STAIR_X0, STAIR_Y0), (STAIR_X0 + N_STEPS * STEP_W, FLOOR_Y)]:
        ny_top = ny_bot - rail_y_off - 14
        p0, p1 = P(nx - 14, ny_top), P(nx + 14, ny_bot + 4)
        d.rounded_rectangle([p0[0], p0[1], p1[0], p1[1]], 6, fill=(186, 138, 92, 255), outline=(74, 48, 32, 255), width=4)
        fc = P(nx, ny_top - 10)
        d.ellipse([fc[0] - 20, fc[1] - 20, fc[0] + 20, fc[1] + 20], fill=(224, 178, 116, 255), outline=(74, 48, 32, 255), width=4)
    # Continuous sloped handrail with warm highlight
    d.line(rail_pts, fill=(74, 48, 32, 255), width=24, joint="curve")
    d.line(rail_pts, fill=(214, 166, 112, 255), width=16, joint="curve")
    d.line([(x, y - 4) for x, y in rail_pts], fill=(246, 212, 162, 200), width=4, joint="curve")

    # --- Cozy Standing Floor Lamp (far left x=78, standing on floor y=1655) ---
    lx, ly_base = P(78, 1655)
    ly_shade = P(78, 1240)[1]
    # Warm radial ambient glow pool from lamp
    paste_rgba(make_radial_glow(680, (255, 198, 108), 86), (lx - 340, ly_shade - 260))
    # Lamp base & pole
    d.ellipse([lx - 48, ly_base - 14, lx + 48, ly_base + 14], fill=(82, 66, 78, 255), outline=(40, 32, 44, 255), width=4)
    d.line([(lx, ly_base), (lx, ly_shade)], fill=(40, 32, 44, 255), width=15)
    d.line([(lx, ly_base), (lx, ly_shade)], fill=(122, 104, 116, 255), width=8)
    # Lampshade
    d.polygon([(lx - 64, ly_shade + 4), (lx + 64, ly_shade + 4), (lx + 42, ly_shade - 108), (lx - 42, ly_shade - 108)],
              fill=(255, 214, 134, 255), outline=(146, 102, 58, 255), width=5)
    d.line([(lx - 58, ly_shade - 2), (lx + 58, ly_shade - 2)], fill=(255, 240, 192, 255), width=6)

    # Warm ambient ceiling glow near center-right
    paste_rgba(make_radial_glow(760, (255, 165, 180), 42), (P(800, 1320)[0] - 380, P(800, 1320)[1] - 380))
    return img

# ---------- Pre-rendered High-Res Cake Base Sprite ----------
def build_cake_base():
    """High-res (440x440) adorable 2-tier strawberry birthday cake sprite (without flames,
    since flames are animated dynamically to trail velocity & flicker!)."""
    S = 440
    sp = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(sp)
    cx, cy = S // 2, S // 2 + 44
    ink = (42, 30, 48, 255)

    # Elegant porcelain cake plate with soft rim shadow
    d.ellipse([cx - 146, cy + 56, cx + 146, cy + 108], fill=(208, 216, 232, 255), outline=ink, width=7)
    d.ellipse([cx - 134, cy + 52, cx + 134, cy + 94], fill=(246, 249, 255, 255))
    d.ellipse([cx - 106, cy + 62, cx + 106, cy + 84], fill=(224, 232, 244, 255))

    # Bottom tier sponge + warm shading
    d.rounded_rectangle([cx - 118, cy - 16, cx + 118, cy + 74], 26, fill=(255, 142, 174, 255), outline=ink, width=7)
    d.rounded_rectangle([cx - 112, cy + 32, cx + 112, cy + 68], 18, fill=(240, 114, 152, 255))
    # Cream middle ribbon on bottom tier
    d.rectangle([cx - 114, cy + 26, cx + 114, cy + 40], fill=(255, 232, 200, 255))
    # Fluffy white-pink frosting top & drips
    d.rounded_rectangle([cx - 120, cy - 22, cx + 120, cy + 18], 22, fill=(255, 244, 248, 255), outline=ink, width=6)
    drip_h = [38, 52, 34, 56, 40, 50, 36]
    for i, dh in enumerate(drip_h):
        dx = cx - 96 + i * 32
        d.ellipse([dx - 16, cy + 2, dx + 16, cy + dh], fill=(255, 244, 248, 255))
        d.arc([dx - 16, cy + 2, dx + 16, cy + dh], 15, 165, fill=ink, width=4)

    # Top tier sponge + frosting
    d.rounded_rectangle([cx - 84, cy - 86, cx + 84, cy - 12], 22, fill=(255, 118, 158, 255), outline=ink, width=7)
    d.rounded_rectangle([cx - 86, cy - 90, cx + 86, cy - 54], 20, fill=(255, 244, 248, 255), outline=ink, width=6)
    for i, dh in enumerate([26, 36, 28, 38, 26]):
        dx = cx - 64 + i * 32
        d.ellipse([dx - 14, cy - 68, dx + 14, cy - 68 + dh], fill=(255, 244, 248, 255))

    # Cute strawberries on the frosting ledge
    for sx, sy in [(cx - 92, cy - 22), (cx + 92, cy - 22), (cx - 56, cy - 92), (cx + 56, cy - 92)]:
        d.ellipse([sx - 15, sy - 16, sx + 15, sy + 12], fill=(238, 54, 80, 255), outline=ink, width=4)
        d.ellipse([sx - 8, sy - 10, sx - 2, sy - 4], fill=(255, 160, 175, 220))
        d.polygon([(sx - 11, sy - 14), (sx, sy - 20), (sx + 11, sy - 14), (sx, sy - 8)], fill=(78, 188, 96, 255))

    # Colorful sprinkles
    spr_cols = [(72, 198, 255, 255), (255, 218, 70, 255), (112, 232, 148, 255), (255, 128, 196, 255)]
    for i in range(10):
        sx = cx - 90 + i * 20
        sy = cy + 46 + (i % 3) * 7
        d.line([(sx, sy), (sx + 10, sy + (5 if i % 2 else -5))], fill=spr_cols[i % 4], width=6)
    for i in range(6):
        sx = cx - 55 + i * 22
        sy = cy - 34 + (i % 2) * 10
        d.line([(sx, sy), (sx + 9, sy + (-4 if i % 2 else 4))], fill=spr_cols[(i + 1) % 4], width=5)

    # 3 striped birthday candles (flames drawn dynamically!)
    candle_cols = [(78, 190, 255, 255), (255, 206, 74, 255), (126, 226, 152, 255)]
    for idx, cx2 in enumerate([cx - 38, cx, cx + 38]):
        d.rounded_rectangle([cx2 - 8, cy - 146, cx2 + 8, cy - 86], 5, fill=candle_cols[idx], outline=ink, width=4)
        for stripe_y in range(cy - 138, cy - 92, 14):
            d.line([(cx2 - 6, stripe_y), (cx2 + 6, stripe_y - 6)], fill=(255, 255, 255, 220), width=4)
        # Little wick
        d.line([(cx2, cy - 146), (cx2, cy - 156)], fill=ink, width=4)
    return sp

# ---------- Pre-rendered Soft Vignette Mask ----------
def build_vignette():
    yy, xx = np.mgrid[0:H, 0:W]
    nx = (xx - W * 0.5) / (W * 0.58)
    ny = (yy - H * 0.5) / (H * 0.60)
    r2 = nx * nx + ny * ny
    alpha = np.clip((r2 - 0.58) * 0.52, 0.0, 0.42)
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[..., 0] = 18
    arr[..., 1] = 12
    arr[..., 2] = 32
    arr[..., 3] = (alpha * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")

# Global worker assets (initialized once in main and inherited by forked workers on Linux!)
WORLD_BG = None
CAKE_BASE = None
VIGNETTE_IMG = None
CANDLE_GLOW = None
TOP_SCRIM_IMG = None

def build_top_scrim():
    h_scrim = int(420 * SS)
    arr = np.zeros((h_scrim, 1, 4), dtype=np.uint8)
    a = np.linspace(1.0, 0.0, h_scrim) ** 1.6
    arr[:, 0, 0] = 20
    arr[:, 0, 1] = 12
    arr[:, 0, 2] = 36
    arr[:, 0, 3] = (a * 125).astype(np.uint8)
    return Image.fromarray(arr, "RGBA").resize((SW, h_scrim), Image.Resampling.NEAREST)

def init_assets():
    global WORLD_BG, CAKE_BASE, VIGNETTE_IMG, CANDLE_GLOW, TOP_SCRIM_IMG
    if WORLD_BG is None:
        WORLD_BG = build_world_background()
        CAKE_BASE = build_cake_base()
        VIGNETTE_IMG = build_vignette()
        CANDLE_GLOW = make_radial_glow(220, (255, 210, 110), 110)
        TOP_SCRIM_IMG = build_top_scrim()

# ---------- 2x Supersampled Frame Canvas ----------
class FrameCanvas:
    def __init__(self, t):
        s, cx, cy = camera_at(t)
        self.s = s
        self.cx = cx
        self.cy = cy
        # Transform from world (wx, wy) -> supersampled screen (sx, sy)
        self.ss_s = s * SS
        self.ox = SW * 0.5 - cx * self.ss_s
        self.oy = SH * 0.5 - cy * self.ss_s

        # Crop & scale pre-rendered background cleanly using affine transform (fast & exact!)
        # Inverse transform: screen (px, py) -> WORLD_BG image coords (bx, by)
        # wx = (px - ox) / ss_s ; bx = wx - WORLD_X0
        inv_s = 1.0 / self.ss_s
        a = inv_s
        c_off = -self.ox * inv_s - WORLD_X0
        e = inv_s
        f_off = -self.oy * inv_s - WORLD_Y0
        self.img = WORLD_BG.transform((SW, SH), Image.Transform.AFFINE, (a, 0, c_off, 0, e, f_off),
                                      resample=Image.Resampling.BILINEAR)
        self.d = ImageDraw.Draw(self.img, "RGBA")

    def P(self, wx, wy):
        return (wx * self.ss_s + self.ox, wy * self.ss_s + self.oy)

    def R(self, val):
        return val * self.ss_s

    def capsule(self, p0, p1, fill, width):
        """Anti-aliased thick round-capped segment."""
        x0, y0 = self.P(*p0)
        x1, y1 = self.P(*p1)
        w = max(2, int(round(width * self.ss_s)))
        r = w * 0.5
        self.d.line([(x0, y0), (x1, y1)], fill=fill, width=w)
        self.d.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=fill)
        self.d.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=fill)

    def polyline(self, pts, fill, width):
        sp = [self.P(x, y) for x, y in pts]
        w = max(2, int(round(width * self.ss_s)))
        r = w * 0.5
        self.d.line(sp, fill=fill, width=w, joint="curve")
        for x, y in sp:
            self.d.ellipse([x - r, y - r, x + r, y + r], fill=fill)

    def poly(self, pts, fill, outline=None, width=3):
        sp = [self.P(x, y) for x, y in pts]
        if outline:
            self.d.polygon(sp, fill=fill, outline=outline, width=max(2, int(round(width * self.ss_s))))
        else:
            self.d.polygon(sp, fill=fill)

    def ellipse(self, box, fill, outline=None, width=3):
        x0, y0 = self.P(box[0], box[1])
        x1, y1 = self.P(box[2], box[3])
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
        if outline:
            self.d.ellipse([x0, y0, x1, y1], fill=fill, outline=outline, width=max(2, int(round(width * self.ss_s))))
        else:
            self.d.ellipse([x0, y0, x1, y1], fill=fill)

    def rrect(self, box, rad, fill, outline=None, width=3):
        x0, y0 = self.P(box[0], box[1])
        x1, y1 = self.P(box[2], box[3])
        if outline:
            self.d.rounded_rectangle([x0, y0, x1, y1], radius=rad * self.ss_s, fill=fill,
                                     outline=outline, width=max(2, int(round(width * self.ss_s))))
        else:
            self.d.rounded_rectangle([x0, y0, x1, y1], radius=rad * self.ss_s, fill=fill)

# ---------- Dynamic Background Details (Bunting, Fairy Lights, Dust Motes) ----------
def draw_bunting_and_lights(c, t):
    # Positioned slightly lower than top hook zone OR cleanly draped above window & ceiling
    # Wait: keep y=340..395? No, top hook MOM'S CAKE!! sits at screen y=170..300 on t<3.0s!
    # Placing bunting along ceiling y=32..115 looks festive AND stays cleanly ABOVE the hook or behind a soft dark scrim!
    cols = [(255, 102, 138), (255, 206, 84), (84, 198, 255), (118, 228, 152), (196, 140, 255)]
    pts_cord = []
    for i in range(19):
        wx = -120 + i * 95
        sag = 48.0 * math.sin((i / 18.0) * math.pi)
        wy = 46.0 + sag + 3.0 * math.sin(t * 1.8 + i * 0.5)
        pts_cord.append((wx, wy))
    c.polyline(pts_cord, (238, 224, 204, 220), 4)
    for i in range(18):
        x0, y0 = pts_cord[i]
        x1, y1 = pts_cord[i + 1]
        mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        sway = math.sin(t * 2.2 + i * 0.7) * 5.0
        c.poly([(x0 + 8, y0 + 2), (x1 - 8, y1 + 2), (mx + sway, my + 58)],
               cols[i % 5] + (235,), outline=(46, 32, 54, 200), width=2.5)
    # Warm twinkling fairy lights draped gently below bunting
    for i in range(16):
        wx = -40 + i * 100
        wy = 86.0 + 62.0 * math.sin((i / 15.0) * math.pi) + 5.0 * math.sin(t * 2.1 + i)
        px, py = c.P(wx, wy)
        tw = 0.65 + 0.35 * math.sin(t * 4.5 + i * 1.7)
        r_outer = c.R(24 * tw)
        r_inner = c.R(12 * tw)
        col = cols[i % 5]
        c.d.ellipse([px - r_outer, py - r_outer, px + r_outer, py + r_outer], fill=col + (int(44 * tw),))
        c.d.ellipse([px - r_inner, py - r_inner, px + r_inner, py + r_inner], fill=(255, 244, 198, int(115 * tw)))
        rb = c.R(5.5)
        c.d.ellipse([px - rb, py - rb, px + rb, py + rb], fill=(255, 252, 230, 255))

def draw_dust_motes(c, t):
    """Gentle warm floating light motes in the room for atmospheric depth."""
    for i in range(18):
        bx = 160 + (i * 197) % 1080
        by = 340 + (i * 263) % 1240
        wx = bx + math.sin(t * 0.7 + i * 1.3) * 26
        wy = by - ((t * 14 + i * 47) % 240)
        al = int((0.45 + 0.45 * math.sin(t * 2.2 + i * 2.1)) * 75)
        px, py = c.P(wx, wy)
        rr = c.R(3.5 + (i % 3) * 1.8)
        c.d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(255, 236, 186, al))

# ---------- Props: Banana Peel, Laundry Basket, Animated Cake ----------
def draw_banana(c, t):
    if t < 5.25:
        x, y, sx, sy, rot = PEEL_X, PEEL_Y, 1.0, 1.0, 0.0
    elif t < 5.65:
        # Squish flat during anticipation hold!
        u = smoothstep((t - 5.25) / 0.40)
        x, y, sx, sy, rot = PEEL_X, PEEL_Y + 6 * u, 1.0 + 0.35 * u, 1.0 - 0.42 * u, -8 * u
    elif t < 8.4:
        # Spinning parabolic flight after slip!
        u = (t - 5.65) / 2.75
        x = PEEL_X - 180.0 * u
        y = PEEL_Y - 310.0 * u + 790.0 * u * u
        sx, sy = 0.95, 0.95
        rot = -420.0 * u
    else:
        # Resting cleanly on the floor on the far left (out of everyone's way!)
        x, y, sx, sy, rot = PEEL_X - 180.0, FLOOR_Y + 16.0, 0.92, 0.88, -60.0

    ink = (42, 30, 48, 255)
    # Subtle contact shadow when resting on step or floor
    if t < 5.65 or t >= 8.4:
        c.ellipse([x - 42 * sx, y + 8, x + 42 * sx, y + 22], (20, 14, 30, 75))
    # 4 curved banana peel petals
    rad_r = math.radians(rot)
    cr, sr = math.cos(rad_r), math.sin(rad_r)
    def rot_pt(dx, dy):
        dx *= sx
        dy *= sy
        return (x + dx * cr - dy * sr, y + dx * sr + dy * cr)

    for a_deg in (-62, -22, 22, 62):
        ang = math.radians(a_deg - 90)
        pts = []
        for u in np.linspace(0.0, 1.0, 9):
            dx = math.cos(ang) * 52.0 * u
            dy = math.sin(ang) * 44.0 * u + 42.0 * u * u
            pts.append(rot_pt(dx, dy))
        c.polyline(pts, ink, 22.0)
        c.polyline(pts, (254, 214, 52, 255), 14.0)
        c.polyline(pts[1:-1], (255, 240, 140, 220), 5.0)
    # Brown stem nub
    st0 = rot_pt(0, -14)
    st1 = rot_pt(0, -28)
    c.capsule(st0, st1, (92, 62, 36, 255), 11.0)
    # Subtle comedic glint sparkle on the peel before Lil Bro slips!
    if 2.6 < t < 5.25:
        gl = max(0.0, math.sin((t - 2.6) * 5.2))
        if gl > 0.2:
            gx, gy = c.P(x + 18, y - 24)
            gs = c.R(18 * gl)
            c.d.line([(gx - gs, gy), (gx + gs, gy)], fill=(255, 255, 210, int(230 * gl)), width=max(2, int(c.R(4))))
            c.d.line([(gx, gy - gs), (gx, gy + gs)], fill=(255, 255, 210, int(230 * gl)), width=max(2, int(c.R(4))))

def basket_squash(t):
    """Volume-preserving (sx, sy) for the laundry basket on Lil Bro & Big Bro impact."""
    sy = 1.0
    for t0, amp in [(17.85, 0.22), (18.20, 0.30)]:
        dt = t - t0
        if 0.0 <= dt < 1.6:
            # Damped spring bounce: compresses then overshoots tall then settles!
            sy -= amp * math.exp(-dt * 4.2) * math.cos(dt * 10.5)
    sx = 1.0 / math.sqrt(max(0.6, sy))
    return sx, sy

def draw_basket_back(c, t):
    sx, sy = basket_squash(t)
    x = BASKET_X
    y_base = 1705.0
    h = 190.0 * sy
    y = y_base - h
    w = 340.0 * sx
    ink = (56, 36, 24, 255)
    # Floor contact shadow under basket
    c.ellipse([x - w * 0.56, y_base - 18, x + w * 0.56, y_base + 24], (18, 10, 24, 95))
    # Dark interior rim
    c.ellipse([x - w * 0.48, y - 20, x + w * 0.48, y + 26], (116, 82, 48, 255), outline=ink, width=5)
    # Soft puffy colorful laundry piled inside the basket!
    piles = [(-95, -6, 74, 46, (124, 204, 255)), (10, -20, 86, 52, (255, 162, 194)),
             (102, -4, 72, 44, (144, 232, 168)), (-35, -14, 68, 42, (255, 224, 128))]
    for dx, dy, rx, ry, col in piles:
        c.ellipse([x + dx * sx - rx * sx, y + dy * sy - ry * sy,
                   x + dx * sx + rx * sx, y + dy * sy + ry * sy],
                  col + (255,), outline=(62, 48, 66, 200), width=4)

def draw_basket_front(c, t):
    sx, sy = basket_squash(t)
    x = BASKET_X
    y_base = 1705.0
    h = 190.0 * sy
    y = y_base - h
    w = 340.0 * sx
    ink = (58, 38, 24, 255)
    # Front body trapezoid
    pts = [(x - w * 0.5, y), (x + w * 0.5, y), (x + w * 0.39, y_base), (x - w * 0.39, y_base)]
    c.poly(pts, (206, 158, 98, 255), outline=ink, width=6)
    # Subtle side shading on right half for 3D cylindrical volume
    sh_pts = [(x + w * 0.14, y + 4), (x + w * 0.49, y + 4), (x + w * 0.38, y_base - 4), (x + w * 0.08, y_base - 4)]
    c.poly(sh_pts, (184, 136, 78, 160))
    # Wicker weave horizontal & vertical ribs
    for i in range(1, 5):
        f = i / 5.0
        yy = y + h * f
        hw = lerp(w * 0.49, w * 0.39, f)
        c.polyline([(x - hw, yy), (x + hw, yy)], (152, 108, 60, 230), 5.5)
    for k in range(-3, 4):
        c.polyline([(x + k * 42 * sx, y + 8), (x + k * 34 * sx, y_base - 6)], (152, 108, 60, 210), 4.5)
    # Thick rolled wicker rim + side handles
    c.rrect([x - w * 0.53, y - 22, x + w * 0.53, y + 20], 20, (232, 186, 122, 255), outline=ink, width=6)
    c.polyline([(x - w * 0.48, y - 10), (x + w * 0.48, y - 10)], (250, 218, 162, 190), 5)
    # Cutout handle ovals
    c.ellipse([x - 42 * sx, y + 28 * sy, x + 42 * sx, y + 52 * sy], (118, 82, 46, 255), outline=ink, width=4)

def draw_cake(c, t, ghost=False):
    cx, cy, rot, vx, vy = cake_state(t)
    # Optional motion-blur afterimages during rapid slow-mo airborne spin!
    if not ghost and CAKE_LAUNCH_T < t < CAKE_CATCH_T:
        for dt_g, al in [(0.09, 55), (0.045, 95)]:
            gx, gy, grot, _, _ = cake_state(max(CAKE_LAUNCH_T, t - dt_g))
            _paste_cake(c, gx, gy, grot, t - dt_g, 0, 0, alpha_mult=al / 255.0)
    _paste_cake(c, cx, cy, rot, t, vx, vy, alpha_mult=1.0)

def _paste_cake(c, cx, cy, rot, t, vx, vy, alpha_mult=1.0):
    sp = CAKE_BASE.copy()
    # Draw dynamic flickering candle flames that trail opposite to velocity!
    d = ImageDraw.Draw(sp)
    S = sp.width
    scx, scy = S // 2, S // 2 + 44
    # Velocity transformed into cake local space
    rad = math.radians(-rot)
    lvx = vx * math.cos(rad) - vy * math.sin(rad)
    lvy = vx * math.sin(rad) + vy * math.cos(rad)
    trail_x = clamp(-lvx * 0.035, -18, 18)
    trail_y = clamp(-lvy * 0.025, -12, 12)
    for idx, cx2 in enumerate([scx - 38, scx, scx + 38]):
        flick = math.sin(t * 17.0 + idx * 2.1) * 3.5
        fh = 24.0 + math.sin(t * 13.0 + idx * 1.4) * 4.5
        bx, by = cx2, scy - 156
        tx, ty = bx + trail_x + flick, by - fh + trail_y * 0.4
        # Outer orange-gold teardrop flame
        d.polygon([(bx - 10, by - 4), (bx, by + 3), (bx + 10, by - 4), (tx, ty - 6)],
                  fill=(255, 168, 42, 255))
        d.ellipse([bx - 10, by - 14, bx + 10, by + 4], fill=(255, 178, 48, 255))
        # Inner bright cream core
        d.polygon([(bx - 5, by - 3), (bx + 5, by - 3), ((bx + tx) * 0.5, (by + ty) * 0.5 - 3)],
                  fill=(255, 250, 198, 255))

    if alpha_mult < 0.99:
        a = sp.getchannel("A").point(lambda v: int(v * alpha_mult))
        sp.putalpha(a)

    # Rotate & paste onto supersampled frame
    # Note: PIL rotate(+deg) rotates CCW, whereas our screen +angle is CW, so rotate(-rot)!
    sp = sp.rotate(-rot, resample=Image.Resampling.BICUBIC, expand=False)
    px, py = c.P(cx, cy)
    size = max(16, int(round(S * c.ss_s * 0.64)))
    sp = sp.resize((size, size), Image.Resampling.BILINEAR)
    # Warm candle light glow behind full-opacity cake
    if alpha_mult >= 0.99:
        g_size = max(24, int(round(290 * c.ss_s)))
        gl = CANDLE_GLOW.resize((g_size, g_size), Image.Resampling.BILINEAR)
        # Position glow near candle tops in world space
        gx, gy = vec(cx, cy, rot - 90, 62)
        gpx, gpy = c.P(gx, gy)
        c.img.paste(gl, (int(gpx - g_size * 0.5), int(gpy - g_size * 0.5)), gl)
    c.img.paste(sp, (int(px - size * 0.5), int(py - size * 0.5)), sp)

# ---------- Cute Expressive Articulated Character Renderer ----------
INK = (34, 26, 44, 255)
SKIN = (255, 243, 230, 255)
SKIN_D = (232, 212, 194, 255)
SKIN_SH = (244, 224, 206, 255)

CHAR_PALETTE = {
    "lil": {"cloth": (255, 206, 58, 255), "cloth_d": (232, 174, 34, 255), "pants": (74, 108, 178, 255),
            "pants_d": (54, 82, 146, 255), "shoe": (255, 196, 48, 255), "badge": (255, 214, 76, 245), "name": "LIL BRO"},
    "big": {"cloth": (68, 152, 248, 255), "cloth_d": (46, 118, 212, 255), "pants": (54, 62, 94, 255),
            "pants_d": (38, 44, 70, 255), "shoe": (66, 148, 245, 255), "badge": (92, 176, 255, 245), "name": "BIG BRO"},
    "mom": {"cloth": (255, 116, 166, 255), "cloth_d": (228, 86, 140, 255), "pants": (255, 243, 230, 255),
            "pants_d": (232, 212, 194, 255), "shoe": (244, 98, 152, 255), "badge": (255, 134, 178, 245), "name": "MOM"},
}

def draw_shoe(c, foot_pt, shin_ang, facing, col, sc, is_far=False):
    """Draw a cute rotated sneaker/flat cleanly aligned with ankle & facing direction."""
    # Foot angle: roughly perpendicular forward from shin, clamped reasonably during walking
    fwd_dir = 0.0 if facing >= 0 else 180.0
    # Blend between natural horizontal ground orientation and shin orientation when airborne
    a_rad = math.radians((shin_ang - 90.0) * 0.45)
    if facing < 0:
        a_rad = math.radians((shin_ang - 90.0) * 0.45)
    ca, sa = math.cos(a_rad), math.sin(a_rad)
    f = 1.0 if facing >= 0 else -1.0

    def pt(lx, ly):
        lx *= sc * f
        ly *= sc
        return (foot_pt[0] + lx * ca - ly * sa, foot_pt[1] + lx * sa + ly * ca)

    # Rounded sneaker silhouette
    shoe_col = tuple(int(v * 0.84) for v in col[:3]) + (255,) if is_far else col
    poly_pts = [pt(-14, -8), pt(12, -11), pt(32, -3), pt(36, 8), pt(30, 14), pt(-14, 14), pt(-18, 4)]
    c.poly(poly_pts, shoe_col, outline=INK, width=4.5 * sc)
    # Crisp white sole
    sole_pts = [pt(-15, 8), pt(34, 8), pt(30, 14), pt(-14, 14)]
    c.poly(sole_pts, (252, 252, 255, 255), outline=INK, width=3.0 * sc)
    # Cute white toe highlight
    c.capsule(pt(14, -4), pt(24, 0), (255, 255, 255, 180), 4.5 * sc)

def draw_limb(c, p0, p1, p2, skin_col, sleeve_col, w, sc, draw_hand=True):
    """Smooth 2-bone articulated limb with warm ink outline, sleeve/shorts, and cute mitten hand."""
    # Outer warm-charcoal outline
    c.polyline([p0, p1, p2], INK, w + 12.0 * sc)
    # Skin inner stroke
    c.polyline([p0, p1, p2], skin_col, w)
    # Colored sleeve or pants over upper segment
    if sleeve_col is not None:
        s_end = (lerp(p0[0], p1[0], 0.78), lerp(p0[1], p1[1], 0.78))
        c.capsule(p0, s_end, INK, w + 15.0 * sc)
        c.capsule(p0, s_end, sleeve_col, w + 5.0 * sc)
    if draw_hand:
        hr = w * 0.62
        c.ellipse([p2[0] - hr, p2[1] - hr, p2[0] + hr, p2[1] + hr], skin_col, outline=INK, width=4.2 * sc)

def draw_character(c, kind, t, look_target=None, show_badge=True, badge_y_off=0.0):
    keys = {"lil": LIL_KEYS, "big": BIG_KEYS, "mom": MOM_KEYS}[kind]
    expr, raw = sample_pose(keys, t)
    p = apply_procedural_motion(raw, kind, t)
    # Velocity estimation for secondary motion (dress sway, drawstrings, hair flop, bow bounce!)
    _, raw_prev = sample_pose(keys, max(0.0, t - 0.08))
    p_prev = apply_procedural_motion(raw_prev, kind, max(0.0, t - 0.08))
    vx = (p["x"] - p_prev["x"]) / 0.08
    vy = (p["y"] - p_prev["y"]) / 0.08

    sk = compute_skeleton(p, kind)
    sc, sq = sk["sc"], sk["sq"]
    pal = CHAR_PALETTE[kind]
    facing = 1 if p["facing"] >= 0 else -1
    hip, sh = sk["hip"], sk["shoulder"]
    hc, hr = sk["head_c"], sk["head_r"]

    # --- 1. Ground/Stair Contact Shadow ---
    # Only draw contact shadow when character is on floor or stairs (not inside basket)
    in_basket = (kind in ("lil", "big") and t > 17.6)
    if not in_basket:
        # Estimate surface y below character
        if kind == "lil" and t < 5.75:
            surf_y = max(sk["fL"][1], sk["fR"][1]) + 14 * sc
        else:
            surf_y = 1668.0
        h_above = max(0.0, surf_y - max(sk["fL"][1], sk["fR"][1]))
        sh_alpha = int(85 * clamp(1.0 - h_above / 680.0))
        if sh_alpha > 8:
            sh_w = (76.0 * sc) * clamp(1.0 - h_above / 1200.0, 0.45, 1.0)
            c.ellipse([hip[0] - sh_w, surf_y - 14 * sc, hip[0] + sh_w, surf_y + 18 * sc], (18, 10, 28, sh_alpha))

    # --- 2. Far Limbs (slightly shaded for 3D depth) ---
    draw_limb(c, sh, sk["eL"], sk["hL"], SKIN_D, pal["cloth_d"], 24.0 * sc, sc, draw_hand=True)
    if not in_basket:
        draw_limb(c, hip, sk["kL"], sk["fL"], SKIN_D, pal["pants_d"] if kind != "mom" else None, 26.0 * sc, sc, draw_hand=False)
        draw_shoe(c, sk["fL"], p["lLu"] + p["lLf"], facing, pal["shoe"], sc, is_far=True)
        # For Mom, draw BOTH legs BEFORE the dress so the flared pink skirt drapes naturally OVER her thighs!
        if kind == "mom":
            draw_limb(c, hip, sk["kR"], sk["fR"], SKIN, None, 26.0 * sc, sc, draw_hand=False)
            draw_shoe(c, sk["fR"], p["lRu"] + p["lRf"], facing, pal["shoe"], sc, is_far=False)

    # --- 3. Clothed Torso & Signature Outfit Details ---
    # Local torso frame: axis u from hip->shoulder, right perpendicular n
    t_rad = math.radians(p["torso"])
    ux, uy = math.cos(t_rad), math.sin(t_rad)
    nx, ny = -uy * facing, ux * facing  # forward vector along torso

    def tp(along, fwd):
        """Point in torso local space: along in [0..1] hip->shoulder, fwd in px (+ is front)."""
        tl = 134.0 * sc * sq
        return (hip[0] + ux * (along * tl) + nx * (fwd * sc),
                hip[1] + uy * (along * tl) + ny * (fwd * sc))

    if kind == "mom":
        # Cute A-line flared pink dress with dynamic velocity sway & scalloped hem!
        sway = clamp(-vx * 0.055, -28, 28) + math.sin(t * 3.1) * 5.0
        dress_outline = [
            tp(0.95, -24), tp(0.95, 24),
            tp(0.45, 34),
            (hip[0] + nx * 82 * sc - ux * 88 * sc + sway * 1.1, hip[1] + ny * 82 * sc - uy * 88 * sc),
            (hip[0] - ux * 98 * sc + sway * 0.85, hip[1] - uy * 98 * sc),
            (hip[0] - nx * 82 * sc - ux * 88 * sc + sway * 0.7, hip[1] - ny * 82 * sc - uy * 88 * sc),
            tp(0.45, -34),
        ]
        c.poly(dress_outline, pal["cloth"], outline=INK, width=5.5 * sc)
        # Soft right-side shading fold on dress
        sh_fold = [
            tp(0.92, -20), tp(0.92, -2),
            tp(0.45, -6),
            (hip[0] - nx * 12 * sc - ux * 92 * sc + sway * 0.8, hip[1] - ny * 12 * sc - uy * 92 * sc),
            (hip[0] - nx * 74 * sc - ux * 84 * sc + sway * 0.7, hip[1] - ny * 74 * sc - uy * 84 * sc),
            tp(0.45, -30),
        ]
        c.poly(sh_fold, pal["cloth_d"])
        # Cute pastel polka dots on skirt
        for al, fw in [(0.15, -24), (0.05, 18), (-0.28, -42), (-0.36, 4), (-0.25, 42), (-0.52, -18), (-0.50, 26)]:
            dx, dy = tp(al, fw)
            dx += sway * clamp(0.4 - al, 0, 1) * 0.7
            c.ellipse([dx - 8 * sc, dy - 8 * sc, dx + 8 * sc, dy + 8 * sc], (255, 224, 238, 220))
        # White waist ribbon sash
        c.polyline([tp(0.48, -32), tp(0.48, 32)], (255, 236, 244, 255), 11.0 * sc)
        # White rounded collar at neckline
        c.polyline([tp(0.92, -20), tp(0.84, 0), tp(0.92, 20)], (255, 248, 252, 255), 10.0 * sc)
        # Scalloped cream hem accent
        hem_l = (hip[0] - nx * 78 * sc - ux * 86 * sc + sway * 0.7, hip[1] - ny * 78 * sc - uy * 86 * sc)
        hem_m = (hip[0] - ux * 95 * sc + sway * 0.85, hip[1] - uy * 95 * sc)
        hem_r = (hip[0] + nx * 78 * sc - ux * 86 * sc + sway * 1.1, hip[1] + ny * 78 * sc - uy * 86 * sc)
        c.polyline([hem_l, hem_m, hem_r], (255, 232, 242, 245), 9.0 * sc)
    else:
        # Cute rounded clothed torso capsule (Big Bro hoodie / Lil Bro yellow tee)
        tw = 74.0 * sc
        c.capsule(hip, sh, INK, tw + 13.0 * sc)
        c.capsule(hip, sh, pal["cloth"], tw)
        # Back-side shading crescent for volume
        c.capsule(tp(0.08, -14), tp(0.92, -14), pal["cloth_d"], tw * 0.36)
        if kind == "big":
            # Hoodie hood resting behind neck/back!
            hood_pts = [tp(0.96, -12), tp(1.06, -42), tp(0.76, -48), tp(0.68, -20)]
            c.poly(hood_pts, pal["cloth_d"], outline=INK, width=4.5 * sc)
            # Front kangaroo pocket rotated cleanly with torso!
            pk_pts = [tp(0.08, -16), tp(0.08, 28), tp(0.38, 26), tp(0.38, -8)]
            c.poly(pk_pts, pal["cloth_d"], outline=INK, width=4.0 * sc)
            # Center zipper line
            c.polyline([tp(0.40, 12), tp(0.94, 14)], (228, 242, 255, 230), 5.5 * sc)
            # Secondary motion white hoodie drawstrings swinging with velocity!
            drag_x = clamp(-vx * 0.045, -24, 24)
            drag_y = clamp(-vy * 0.03, -18, 18)
            for ds_off, ph_s in [(6, 0.0), (18, 1.1)]:
                s0 = tp(0.90, ds_off)
                sw = math.sin(t * 7.0 + ph_s) * 4.0
                s1 = (s0[0] + drag_x * 0.6 + sw, s0[1] + 24 * sc + drag_y * 0.5)
                s2 = (s0[0] + drag_x + sw * 1.4, s0[1] + 44 * sc + drag_y)
                c.polyline([s0, s1, s2], (248, 252, 255, 255), 5.0 * sc)
                c.ellipse([s2[0] - 4 * sc, s2[1] - 4 * sc, s2[0] + 4 * sc, s2[1] + 4 * sc], (248, 252, 255, 255))
        elif kind == "lil":
            # Coral-orange playful chest stripe + cute white star emblem on yellow tee!
            c.polyline([tp(0.56, -34), tp(0.56, 34)], (255, 118, 86, 255), 18.0 * sc)
            c.polyline([tp(0.42, -33), tp(0.42, 33)], (255, 246, 200, 230), 6.0 * sc)
            # Tiny cute star on chest
            st_x, st_y = c.P(*tp(0.56, 8))
            sr = c.R(11 * sc)
            star_pts = []
            for k in range(10):
                a = math.radians(k * 36 - 90)
                rr = sr if k % 2 == 0 else sr * 0.45
                star_pts.append((st_x + math.cos(a) * rr, st_y + math.sin(a) * rr))
            c.d.polygon(star_pts, fill=(255, 248, 210, 255))
            # Denim shorts hem at hip
            c.capsule(tp(-0.08, 0), tp(0.08, 0), pal["pants"], tw * 0.96)

    # --- 4. Near Limbs (in front of torso; Mom's near leg already drawn behind skirt!) ---
    if not in_basket and kind != "mom":
        draw_limb(c, hip, sk["kR"], sk["fR"], SKIN, pal["pants"], 26.0 * sc, sc, draw_hand=False)
        draw_shoe(c, sk["fR"], p["lRu"] + p["lRf"], facing, pal["shoe"], sc, is_far=False)
    draw_limb(c, sh, sk["eR"], sk["hR"], SKIN, pal["cloth"], 24.0 * sc, sc, draw_hand=True)

    # --- 5. Cute Shaded Head + Hair + Accessories (Oriented cleanly to head angle!) ---
    hx, hy = c.P(*hc)
    r = c.R(hr)
    # Head tilt angle in screen space (0 = upright)
    h_tilt_deg = (p["torso"] + 90.0) * 0.65 + p["head"] * 0.85
    h_rad = math.radians(h_tilt_deg)
    ch, sh_a = math.cos(h_rad), math.sin(h_rad)

    def hp(lx, ly):
        """Point in head-local unit coords (-1..1, +x is facing direction, +y is down)."""
        wx = hc[0] + (lx * facing * ch - ly * sh_a) * hr
        wy = hc[1] + (lx * facing * sh_a + ly * ch) * hr
        return c.P(wx, wy)

    # Mom's hair bun behind head (drawn before head outline for clean overlap!)
    if kind == "mom":
        bounce_y = clamp(vy * 0.00055, -0.14, 0.14)
        bx, by = hp(-0.56, -0.82 + bounce_y)
        br = r * 0.44
        c.d.ellipse([bx - br, by - br, bx + br, by + br], fill=(92, 54, 42, 255), outline=INK, width=max(3, int(c.R(5.5 * sc))))
        # Subtle warm chestnut highlight on bun
        c.d.arc([bx - br * 0.65, by - br * 0.65, bx + br * 0.65, by + br * 0.65], 200, 310,
                fill=(136, 86, 66, 200), width=max(2, int(c.R(5 * sc))))

    # Main head circle with soft warm skin shading
    ow = max(4, int(round(c.R(6.8 * sc))))
    c.d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=SKIN, outline=INK, width=ow)
    # Subtle soft lower-back chin shadow crescent inside head
    c.d.arc([hx - r * 0.86, hy - r * 0.86, hx + r * 0.86, hy + r * 0.86],
            45 if facing > 0 else 15, 165 if facing > 0 else 135,
            fill=SKIN_SH, width=max(4, int(c.R(12 * sc))))

    # Hair & Signature Head Accessories (NEVER crossing over the face!)
    if kind == "lil":
        # Fluffy adorable golden-yellow hair tufts sitting cleanly ON THE CROWN of the head!
        flop = clamp(-vx * 0.0006, -0.25, 0.25)
        tufts = [
            [hp(-0.34, -0.86), hp(-0.52 + flop, -1.32), hp(-0.08, -0.98)],
            [hp(-0.14, -0.94), hp(0.04 + flop * 1.2, -1.48), hp(0.24, -0.94)],
            [hp(0.14, -0.90), hp(0.46 + flop, -1.28), hp(0.42, -0.78)],
        ]
        for tp_pts in tufts:
            c.d.polygon(tp_pts, fill=(255, 206, 52, 255), outline=INK, width=max(3, int(c.R(4.5 * sc))))
        # Soft crown cap bridging tufts cleanly above forehead
        crown = [hp(-0.48, -0.78), hp(-0.18, -1.04), hp(0.20, -1.02), hp(0.48, -0.76), hp(0.16, -0.84), hp(-0.18, -0.84)]
        c.d.polygon(crown, fill=(255, 212, 68, 255))
    elif kind == "big":
        # Cool rotated baseball cap sitting cleanly ABOVE his eyes!
        cap_lag = clamp(-vx * 0.00025, -0.08, 0.08)
        dome = [hp(-0.96, -0.34), hp(-0.88, -0.78), hp(-0.48, -1.06), hp(0.05, -1.12),
                hp(0.58, -1.02), hp(0.92, -0.66), hp(0.96, -0.34), hp(0.0, -0.44)]
        c.d.polygon(dome, fill=(68, 152, 248, 255), outline=INK, width=max(3, int(c.R(5.5 * sc))))
        # Lighter front highlight panel on cap
        hi_dome = [hp(0.05, -1.06), hp(0.52, -0.96), hp(0.76, -0.64), hp(0.15, -0.52)]
        c.d.polygon(hi_dome, fill=(104, 180, 255, 255))
        # Cute little top cap button
        btn = hp(0.0, -1.12)
        br = c.R(8 * sc)
        c.d.ellipse([btn[0] - br, btn[1] - br, btn[0] + br, btn[1] + br], fill=(42, 108, 204, 255), outline=INK, width=max(2, int(c.R(3.5 * sc))))
        # Curved forward visor tilted cleanly ABOVE eyes!
        visor = [hp(0.28, -0.46), hp(1.42 + cap_lag, -0.38), hp(1.38 + cap_lag, -0.20), hp(0.32, -0.28)]
        c.d.polygon(visor, fill=(44, 114, 216, 255), outline=INK, width=max(3, int(c.R(5.5 * sc))))
    elif kind == "mom":
        # Soft sculpted chestnut bangs framing top of forehead + big cute pink bow with ribbons!
        bangs = [hp(-0.94, -0.18), hp(-0.86, -0.72), hp(-0.36, -1.02), hp(0.24, -1.00),
                 hp(0.76, -0.72), hp(0.94, -0.20), hp(0.54, -0.48), hp(0.05, -0.60), hp(-0.48, -0.42)]
        c.d.polygon(bangs, fill=(92, 54, 42, 255), outline=INK, width=max(3, int(c.R(5.0 * sc))))
        # Big cute sculpted pink bow anchored right at base of hair bun!
        bounce_y = clamp(vy * 0.00055, -0.14, 0.14)
        rib_sway = clamp(-vx * 0.0008, -0.28, 0.28) + math.sin(t * 4.0) * 0.06
        bow_c = hp(-0.46, -0.84 + bounce_y)
        # Fluttering ribbon tails
        tail1 = [bow_c, hp(-0.88 + rib_sway, -0.52 + bounce_y), hp(-0.74 + rib_sway, -0.40 + bounce_y)]
        tail2 = [bow_c, hp(-0.66 + rib_sway, -0.44 + bounce_y), hp(-0.50 + rib_sway, -0.38 + bounce_y)]
        c.d.polygon(tail1, fill=(240, 82, 142, 255), outline=INK, width=max(2, int(c.R(3.5 * sc))))
        c.d.polygon(tail2, fill=(255, 108, 162, 255), outline=INK, width=max(2, int(c.R(3.5 * sc))))
        # Puffy left & right bow loops
        loop1 = [bow_c, hp(-0.98, -1.16 + bounce_y), hp(-1.04, -0.84 + bounce_y), hp(-0.86, -0.66 + bounce_y)]
        loop2 = [bow_c, hp(-0.18, -1.28 + bounce_y), hp(0.02, -1.06 + bounce_y), hp(-0.12, -0.78 + bounce_y)]
        c.d.polygon(loop1, fill=(255, 96, 156, 255), outline=INK, width=max(3, int(c.R(4.5 * sc))))
        c.d.polygon(loop2, fill=(255, 114, 170, 255), outline=INK, width=max(3, int(c.R(4.5 * sc))))
        # Center bow knot
        kr = c.R(13 * sc)
        c.d.ellipse([bow_c[0] - kr, bow_c[1] - kr, bow_c[0] + kr, bow_c[1] + kr],
                    fill=(255, 156, 194, 255), outline=INK, width=max(2, int(c.R(4 * sc))))

    # --- 6. Expressive Face with Eye-Tracking & Natural Blinking ---
    ew = max(3, int(round(c.R(5.2 * sc))))
    # Pupil offset toward look_target (in screen space)
    px_off, py_off = 0.0, 0.0
    if look_target is not None:
        tx, ty = c.P(*look_target)
        dx, dy = tx - hx, ty - hy
        dist = math.hypot(dx, dy) + 1e-4
        px_off = (dx / dist) * r * 0.075
        py_off = (dy / dist) * r * 0.065

    # Natural blink every ~3.2s (disabled during shock/scream/dizzy/love)
    blink_cycle = (t + (0.4 if kind == "big" else (1.7 if kind == "mom" else 0.0))) % 3.4
    is_blinking = (expr in ("happy", "focus", "nervous")) and (blink_cycle > 3.26)

    # Rosy warm oval cheeks
    for sgn in (-1, 1):
        cx_c, cy_c = hp(0.12 + sgn * 0.46, 0.24)
        crx, cry = r * 0.17, r * 0.10
        c.d.ellipse([cx_c - crx, cy_c - cry, cx_c + crx, cy_c + cry], fill=(255, 146, 162, 138))

    eye_xs = [-0.20, 0.42]  # Shifted slightly toward facing direction for super cute 3/4 appeal!
    if expr == "dizzy":
        for ex_l in eye_xs:
            ex, ey = hp(ex_l, -0.06)
            s_e = r * 0.16
            # Animated rotating spiral/X dizzy eyes!
            ang0 = t * 8.0
            for k in (0, 1):
                a = ang0 + k * math.pi * 0.5
                c.d.line([ex - math.cos(a) * s_e, ey - math.sin(a) * s_e,
                          ex + math.cos(a) * s_e, ey + math.sin(a) * s_e], fill=INK, width=ew)
        # Wobbly wavy dizzy mouth
        mpts = [hp(0.10 + k * 0.09, 0.36 + (0.06 if k % 2 else -0.04)) for k in range(-2, 3)]
        c.d.line(mpts, fill=INK, width=ew, joint="curve")
    elif expr in ("shock", "scream"):
        for ex_l in eye_xs:
            ex, ey = hp(ex_l, -0.08)
            er = r * (0.21 if expr == "scream" else 0.18)
            c.d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=(255, 255, 255, 255), outline=INK, width=ew)
            # Tiny trembling pupil tracking target!
            pr = er * 0.32
            jtx = math.sin(t * 48.0) * r * 0.018
            c.d.ellipse([ex + px_off * 0.6 + jtx - pr, ey + py_off * 0.6 - pr,
                         ex + px_off * 0.6 + jtx + pr, ey + py_off * 0.6 + pr], fill=INK)
            # High raised eyebrows
            bx, by = hp(ex_l, -0.44)
            c.d.line([bx - r * 0.15, by, bx + r * 0.15, by - r * 0.05], fill=INK, width=ew)
        # Expressive open shock/scream mouth with cute tongue!
        mx, my = hp(0.11, 0.36)
        mr_x = r * (0.22 if expr == "scream" else 0.15)
        mr_y = r * (0.28 if expr == "scream" else 0.20)
        c.d.ellipse([mx - mr_x, my - mr_y, mx + mr_x, my + mr_y], fill=(138, 36, 54, 255), outline=INK, width=ew)
        if expr == "scream":
            c.d.ellipse([mx - mr_x * 0.65, my + mr_y * 0.05, mx + mr_x * 0.65, my + mr_y * 0.85], fill=(246, 114, 134, 255))
    elif expr == "love":
        # Glowing pink heart eyes!
        for ex_l in eye_xs:
            ex, ey = hp(ex_l, -0.06)
            hs = r * 0.21
            hpts = [(ex, ey + hs * 0.95), (ex - hs, ey - hs * 0.15), (ex - hs * 0.55, ey - hs * 0.85),
                    (ex, ey - hs * 0.32), (ex + hs * 0.55, ey - hs * 0.85), (ex + hs, ey - hs * 0.15)]
            c.d.polygon(hpts, fill=(255, 76, 126, 255), outline=INK, width=max(2, ew // 2))
            c.d.ellipse([ex - hs * 0.52, ey - hs * 0.55, ex - hs * 0.22, ey - hs * 0.25], fill=(255, 224, 236, 230))
        # Big joyful open D-smile
        mx, my = hp(0.11, 0.24)
        c.d.chord([mx - r * 0.34, my - r * 0.18, mx + r * 0.34, my + r * 0.38], 0, 180,
                  fill=(230, 82, 108, 255), outline=INK, width=ew)
    elif expr in ("focus", "hero", "nervous"):
        for idx_e, ex_l in enumerate(eye_xs):
            ex, ey = hp(ex_l, -0.06)
            if is_blinking:
                c.d.line([ex - r * 0.14, ey, ex + r * 0.14, ey], fill=INK, width=ew)
            else:
                er = r * (0.145 if kind == "lil" else 0.13)
                c.d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=INK)
                # Bright specular catchlight!
                cr_s = er * 0.36
                c.d.ellipse([ex + px_off * 0.4 - er * 0.38 - cr_s, ey + py_off * 0.4 - er * 0.38 - cr_s,
                             ex + px_off * 0.4 - er * 0.38 + cr_s, ey + py_off * 0.4 - er * 0.38 + cr_s],
                            fill=(255, 255, 255, 255))
                if kind == "mom":
                    # Cute curved eyelash flick!
                    c.d.line([ex - er * 0.85, ey - er * 0.65, ex - er * 1.35, ey - er * 1.05], fill=INK, width=max(2, ew - 1))
            # Expressive brows
            bx, by = hp(ex_l, -0.34)
            slope = (0.09 if idx_e == 0 else -0.09) * (1.2 if expr == "hero" else (-0.8 if expr == "nervous" else 0.5))
            c.d.line([bx - r * 0.16, by - r * slope, bx + r * 0.16, by + r * slope], fill=INK, width=ew)
        mx, my = hp(0.11, 0.34)
        if expr == "hero":
            # Determined grit grin
            c.d.rounded_rectangle([mx - r * 0.22, my - r * 0.08, mx + r * 0.22, my + r * 0.12],
                                  r * 0.06, fill=(255, 255, 255, 255), outline=INK, width=max(2, ew - 1))
        elif expr == "nervous":
            c.d.arc([mx - r * 0.20, my - r * 0.06, mx + r * 0.20, my + r * 0.20], 200, 340, fill=INK, width=ew)
            # Cute blue sweat drop on forehead!
            sdx, sdy = hp(-0.56, -0.38)
            sr = r * 0.13
            c.d.polygon([(sdx, sdy - sr * 1.4), (sdx + sr * 0.8, sdy + sr * 0.4), (sdx - sr * 0.8, sdy + sr * 0.4)],
                        fill=(110, 214, 255, 240))
            c.d.ellipse([sdx - sr * 0.8, sdy - sr * 0.2, sdx + sr * 0.8, sdy + sr * 1.1],
                        fill=(110, 214, 255, 240), outline=(44, 128, 200, 220), width=max(2, ew // 2))
        else:
            c.d.arc([mx - r * 0.18, my - r * 0.14, mx + r * 0.18, my + r * 0.12], 20, 160, fill=INK, width=ew)
    else:  # "happy"
        for ex_l in eye_xs:
            ex, ey = hp(ex_l, -0.06)
            if is_blinking or t > 20.5:
                # Joyful curved smiling eyes (^ ^)
                c.d.arc([ex - r * 0.16, ey - r * 0.14, ex + r * 0.16, ey + r * 0.18], 195, 345, fill=INK, width=ew + 1)
                if kind == "mom":
                    c.d.line([ex - r * 0.16, ey - r * 0.02, ex - r * 0.24, ey - r * 0.10], fill=INK, width=max(2, ew - 1))
            else:
                # Bright sparkling happy cartoon eyes!
                er = r * (0.15 if kind == "lil" else 0.135)
                c.d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=INK)
                cr_s = er * 0.38
                c.d.ellipse([ex + px_off * 0.35 - er * 0.35 - cr_s, ey + py_off * 0.35 - er * 0.35 - cr_s,
                             ex + px_off * 0.35 - er * 0.35 + cr_s, ey + py_off * 0.35 - er * 0.35 + cr_s],
                            fill=(255, 255, 255, 255))
                if kind == "mom":
                    c.d.line([ex - er * 0.85, ey - er * 0.65, ex - er * 1.35, ey - er * 1.05], fill=INK, width=max(2, ew - 1))
        mx, my = hp(0.11, 0.20)
        c.d.arc([mx - r * 0.34, my - r * 0.22, mx + r * 0.34, my + r * 0.34], 15, 165, fill=INK, width=ew + 1)

    # --- 7. Orbiting Golden Dizzy Stars when dizzy! ---
    if expr == "dizzy":
        for k in range(3):
            ang = t * 5.2 + k * (2.0 * math.pi / 3.0)
            sx_s = hc[0] + math.cos(ang) * (hr * 1.05)
            sy_s = hc[1] - hr * 1.32 + math.sin(ang) * (hr * 0.28)
            px_s, py_s = c.P(sx_s, sy_s)
            sr = c.R(15 * sc)
            pts = []
            for j in range(10):
                a = math.radians(j * 36 - 90)
                rr = sr if j % 2 == 0 else sr * 0.45
                pts.append((px_s + math.cos(a) * rr, py_s + math.sin(a) * rr))
            c.d.polygon(pts, fill=(255, 224, 72, 255), outline=INK, width=max(2, int(c.R(2.5))))

    # --- 8. Clean Non-Overlapping Name Badge (ONLY when head is actually on-screen!) ---
    if show_badge and (35 * SS < hx < SW - 35 * SS) and (60 * SS < hy < SH - 40 * SS):
        f = get_font(c.R(27), "black")
        name = pal["name"]
        tw = c.d.textlength(name, font=f)
        pad_x = c.R(16)
        bw, bh = tw + pad_x * 2, c.R(40)
        bx = clamp(hx - bw * 0.5, 20 * SS, SW - bw - 20 * SS)
        by = hy - r * 1.48 - bh + c.R(badge_y_off)
        c.d.rounded_rectangle([bx + 4, by + 5, bx + bw + 4, by + bh + 5], bh * 0.5, fill=(14, 10, 26, 95))
        c.d.rounded_rectangle([bx, by, bx + bw, by + bh], bh * 0.5, fill=pal["badge"], outline=INK, width=max(3, int(c.R(3.8))))
        c.d.text((bx + bw * 0.5, by + bh * 0.5), name, font=f, fill=(26, 20, 36, 255), anchor="mm")

    return hc, hr

# ---------- Impact Effects, Speed Lines, Particles, Flying Laundry ----------
def draw_slowmo_vfx(c, t):
    """Subtle cool cinematic slow-mo tint + tapered dynamic speed lines during slip & dive."""
    if not (5.8 < t < 15.8):
        return
    env = clamp((t - 5.8) / 0.5) * clamp((15.8 - t) / 0.5)
    # Cool dramatic subtle wash
    c.d.rectangle([0, 0, SW, SH], fill=(24, 34, 88, int(34 * env)))
    # Crisp tapered diagonal speed lines
    for i in range(14):
        seed_y = 260 + i * 118
        offset = ((t * 920 + i * 193) % 1480) - 240
        x0 = offset * SS
        y0 = (seed_y + (i % 3) * 28) * SS
        ln = (190 + (i % 4) * 75) * SS
        ang = -0.14
        x1, y1 = x0 + math.cos(ang) * ln, y0 + math.sin(ang) * ln
        al = int((70 + (i % 3) * 32) * env)
        col = (255, 255, 255, al) if i % 2 == 0 else (164, 218, 255, al)
        w = (5 if i % 3 == 0 else 3) * SS
        c.d.polygon([(x0, y0), (x1, y1 - w), (x1, y1 + w)], fill=col)

def draw_comic_effects(c, t, head_b, head_l):
    # 1. Big Bro "!" alert icon cleanly to the right of his head (zero badge overlap!)
    if 4.65 < t < 5.65:
        u = ease_out_back(clamp((t - 4.65) / 0.25))
        ax, ay = c.P(head_b[0] + 108, head_b[1] - 42)
        f = get_font(c.R(74 * u), "italic")
        c.d.text((ax, ay), "!", font=f, fill=(255, 86, 98, 255), anchor="mm",
                 stroke_width=max(4, int(c.R(8))), stroke_fill=INK)

    # 2. Slip anticipation shock lines & foot burst (5.25..6.1s)
    if 5.25 < t < 6.1:
        u = clamp((t - 5.25) / 0.85)
        al = int(255 * (1.0 - u * 0.85))
        fx, fy = c.P(PEEL_X + 6, PEEL_Y - 12)
        for k in range(8):
            a = k * (math.pi * 2 / 8) + 0.25
            r0 = c.R(36 + u * 55)
            r1 = c.R(78 + u * 95)
            c.d.line([(fx + math.cos(a) * r0, fy + math.sin(a) * r0),
                      (fx + math.cos(a) * r1, fy + math.sin(a) * r1)],
                     fill=(255, 240, 140, al), width=max(3, int(c.R(7 * (1 - u * 0.5)))))

    # 3. Sprint dust puffs behind Big Bro's shoes (6.8..9.5s)
    if 6.8 < t < 9.8:
        for step_t in [6.85, 7.35, 7.85, 8.35, 8.85, 9.35]:
            dt = t - step_t
            if 0.0 <= dt < 0.65:
                u = dt / 0.65
                px_w = lerp(200, 560, clamp((step_t - 6.85) / 2.6)) - u * 55
                py_w = 1658 - u * 36
                rr = (18 + 30 * ease_out_cubic(u)) * (1.0 - u * 0.35)
                al = int(175 * (1.0 - u))
                c.ellipse([px_w - rr, py_w - rr * 0.7, px_w + rr, py_w + rr * 0.7], (244, 236, 224, al))

    # 4. Mom's golden catch shockwave ring + radiating sparkles (16.05..17.7s)
    if 16.05 < t < 17.7:
        u = (t - 16.05) / 1.65
        cx_k, cy_k, _, _, _ = cake_state(t)
        px, py = c.P(cx_k, cy_k + 12)
        # Expanding golden ring
        if u < 0.65:
            ru = u / 0.65
            rr = c.R(65 + 260 * ease_out_cubic(ru))
            al = int(225 * (1.0 - ru))
            c.d.ellipse([px - rr, py - rr * 0.78, px + rr, py + rr * 0.78],
                        outline=(255, 232, 132, al), width=max(3, int(c.R(10 * (1 - ru * 0.6)))))
        # 10 twinkling 4-point starbursts orbiting cake
        for i in range(10):
            a = i * (2 * math.pi / 10) + u * 1.4
            dist = c.R(125 + 115 * ease_out_cubic(u) + (i % 2) * 35)
            sx, sy = px + math.cos(a) * dist, py + math.sin(a) * dist * 0.82
            ssz = c.R((22 if i % 2 == 0 else 14) * math.sin(u * math.pi))
            al = int(255 * clamp(math.sin(u * math.pi) * 1.4))
            if ssz > 2:
                pts = [(sx, sy - ssz), (sx + ssz * 0.28, sy - ssz * 0.28), (sx + ssz, sy),
                       (sx + ssz * 0.28, sy + ssz * 0.28), (sx, sy + ssz),
                       (sx - ssz * 0.28, sy + ssz * 0.28), (sx - ssz, sy), (sx - ssz * 0.28, sy - ssz * 0.28)]
                c.d.polygon(pts, fill=(255, 240, 152, al))

    # 5. Basket crash impact stars, dust puffs & flying colorful laundry (17.85..21.2s)
    if 17.85 < t < 20.6:
        # Impact stars on Big Bro crash (18.2s)
        if 18.18 < t < 19.35:
            u = (t - 18.18) / 1.17
            for i in range(12):
                a = i * (2 * math.pi / 12) + 0.15
                dist = 90 + 275 * ease_out_cubic(u)
                sx, sy = c.P(BASKET_X + math.cos(a) * dist, BASKET_RIM_Y - 10 + math.sin(a) * dist * 0.56)
                ssz = c.R(26 * (1.0 - u) + 6)
                al = int(255 * (1.0 - u))
                pts = [(sx, sy - ssz), (sx + ssz * 0.32, sy - ssz * 0.32), (sx + ssz, sy),
                       (sx + ssz * 0.32, sy + ssz * 0.32), (sx, sy + ssz),
                       (sx - ssz * 0.32, sy + ssz * 0.32), (sx - ssz, sy), (sx - ssz * 0.32, sy - ssz * 0.32)]
                c.d.polygon(pts, fill=(255, 224, 90, al))
        # Flying colorful socks & folded shirts popping out in gravity arcs!
        items = [
            (17.90, -195, 360, (124, 206, 255), 240),
            (18.22, -90,  420, (255, 154, 192), -310),
            (18.24, 125,  390, (144, 232, 168), 280),
            (18.28, 225,  310, (255, 218, 108), -260),
        ]
        for t0, vx_i, vy_i, col, spin in items:
            dt = t - t0
            if 0.0 <= dt < 1.9:
                u = dt / 1.9
                ix = BASKET_X + vx_i * u
                iy = BASKET_RIM_Y - vy_i * u + 420.0 * u * u
                if iy > FLOOR_Y + 42:
                    iy = FLOOR_Y + 42
                rot = math.radians(spin * u)
                cr, sr = math.cos(rot), math.sin(rot)
                # Cute tumbling t-shirt/cloth polygon
                raw_pts = [(-36, -18), (36, -18), (44, 6), (22, 18), (-22, 18), (-44, 6)]
                wpts = [(ix + px2 * cr - py2 * sr, iy + px2 * sr + py2 * cr) for px2, py2 in raw_pts]
                al = int(255 * clamp((1.9 - dt) / 0.35))
                c.poly(wpts, col + (al,), outline=(48, 34, 56, al), width=3.5)

# ---------- Clean Typography, Speech Bubbles & Finale Celebration ----------
def draw_top_scrim(c, alpha=125):
    """Pre-rendered soft top readability gradient (fast & zero banding)."""
    c.img.paste(TOP_SCRIM_IMG, (0, 0), TOP_SCRIM_IMG)

def draw_headline(c, text, y_1x, size_1x=98, fill=(255, 222, 68), style="black",
                  stroke_col=(28, 18, 42), scale_pop=1.0, tilt_deg=0.0):
    sz = int(round(size_1x * SS * scale_pop))
    f = get_font(sz, style)
    cx, cy = SW * 0.5, y_1x * SS
    sw = max(6, int(round(size_1x * 0.11 * SS)))
    # Drop shadow for punchy contrast
    c.d.text((cx + 6 * SS, cy + 9 * SS), text, font=f, fill=(14, 8, 26, 175), anchor="mm",
             stroke_width=sw, stroke_fill=(14, 8, 26, 175))
    c.d.text((cx, cy), text, font=f, fill=fill + (255,) if len(fill) == 3 else fill, anchor="mm",
             stroke_width=sw, stroke_fill=stroke_col + (255,))

def draw_speech_bubble(c, x_1x, y_1x, text, tail_wx, tail_wy, appear_u, size_1x=58, accent=(255, 232, 240)):
    """Comic dialogue bubble with elastic pop-in, soft shadow, and cleanly aimed pointer tail."""
    pop = ease_out_elastic(clamp(appear_u))
    if pop < 0.05:
        return
    f = get_font(size_1x * SS * pop, "bold")
    tw = c.d.textlength(text, font=f)
    bw = tw + 84 * SS * pop
    bh = (size_1x + 56) * SS * pop
    bx = clamp(x_1x * SS - bw * 0.5, 36 * SS, SW - bw - 36 * SS)
    by = y_1x * SS - bh * 0.5
    rad = 44 * SS * pop

    tx, ty = c.P(tail_wx, tail_wy)
    # Clamp tail base cleanly inside bubble bottom edge so tail never detaches!
    base_x = clamp(tx, bx + rad + 26 * SS, bx + bw - rad - 26 * SS)
    base_y = by + bh - 6 * SS
    tw_half = 24 * SS * pop

    # Drop shadow
    c.d.rounded_rectangle([bx + 8 * SS, by + 12 * SS, bx + bw + 8 * SS, by + bh + 12 * SS],
                          rad, fill=(14, 10, 28, 105))
    # Tail outline + fill
    tail_pts = [(base_x - tw_half, base_y), (base_x + tw_half, base_y), (tx, ty)]
    c.d.polygon(tail_pts, fill=(255, 255, 255, 255))
    c.d.line([(base_x - tw_half, base_y), (tx, ty), (base_x + tw_half, base_y)], fill=INK, width=6 * SS, joint="curve")
    # Main crisp white bubble + pastel bottom tint
    c.d.rounded_rectangle([bx, by, bx + bw, by + bh], rad, fill=(255, 255, 255, 255), outline=INK, width=6 * SS)
    c.d.rounded_rectangle([bx + 6 * SS, by + bh - 26 * SS * pop, bx + bw - 6 * SS, by + bh - 6 * SS],
                          max(4, int(18 * SS * pop)), fill=accent + (255,))
    # Re-fill small seam where tail joins bubble interior so outline doesn't cut across the tail!
    c.d.polygon([(base_x - tw_half + 4 * SS, base_y - 4 * SS),
                 (base_x + tw_half - 4 * SS, base_y - 4 * SS),
                 (base_x, base_y + 18 * SS)], fill=accent + (255,))
    c.d.text((bx + bw * 0.5, by + bh * 0.48), text, font=f, fill=(32, 24, 44, 255), anchor="mm")

def draw_heart(c, wx, wy, scale, pulse=1.0):
    s = scale * pulse
    pts = []
    for a in np.linspace(0, 2 * math.pi, 64):
        px = 16.0 * (math.sin(a) ** 3)
        py = 13.0 * math.cos(a) - 5.0 * math.cos(2 * a) - 2.0 * math.cos(3 * a) - math.cos(4 * a)
        pts.append(c.P(wx + px * s, wy - py * s))
    # Soft warm pink glow halo
    cx_p, cy_p = c.P(wx, wy)
    gr = c.R(24 * s)
    c.d.ellipse([cx_p - gr, cy_p - gr, cx_p + gr, cy_p + gr], fill=(255, 96, 148, 55))
    c.d.polygon(pts, fill=(255, 78, 128, 255), outline=INK, width=max(4, int(c.R(5.5))))
    # Glossy white highlight on upper-left lobe
    hl_x, hl_y = c.P(wx - 6.5 * s, wy - 5.2 * s)
    hr = c.R(3.6 * s)
    c.d.ellipse([hl_x - hr, hl_y - hr * 0.7, hl_x + hr, hl_y + hr * 0.7], fill=(255, 214, 228, 210))

def draw_confetti(c, t, t0=28.6):
    dt = t - t0
    if dt < 0:
        return
    cols = [(255, 98, 136), (255, 208, 72), (76, 198, 255), (116, 232, 152), (206, 138, 255), (255, 156, 92)]
    rng = np.random.default_rng(42)
    n = 110
    xs0 = rng.random(n) * SW
    ys0 = rng.random(n) * SH - SH * 0.45
    spds = (210 + rng.random(n) * 260) * SS
    freqs = 2.0 + rng.random(n) * 5.0
    phases = rng.random(n) * math.pi * 2
    sizes = (10 + rng.random(n) * 11) * SS
    for i in range(n):
        y = (ys0[i] + dt * spds[i]) % (SH + 120 * SS) - 60 * SS
        x = xs0[i] + math.sin(dt * freqs[i] + phases[i]) * 38 * SS
        # 3D tumbling ribbon flip width!
        flip = abs(math.cos(dt * freqs[i] * 1.4 + phases[i]))
        w = sizes[i]
        h = max(3 * SS, sizes[i] * 0.55 * flip)
        rot = dt * freqs[i] * 0.9 + phases[i]
        cr, sr = math.cos(rot), math.sin(rot)
        pts = [(-w, -h), (w, -h), (w, h), (-w, h)]
        rpts = [(x + px * cr - py * sr, y + px * sr + py * cr) for px, py in pts]
        al = int(235 * clamp(dt / 0.4))
        c.d.polygon(rpts, fill=cols[i % len(cols)] + (al,))

# ---------- Master Frame Renderer ----------
def render_frame(t, cover_mode=False):
    init_assets()
    c = FrameCanvas(t)

    # 1. Dynamic background accents (bunting, fairy lights, dust motes)
    draw_bunting_and_lights(c, t)
    draw_dust_motes(c, t)

    # 2. Banana peel
    draw_banana(c, t)

    # 3. Slow-mo visual tint & speed lines
    draw_slowmo_vfx(c, t)

    # 4. Laundry basket BACK (visible whole time sitting neatly near bottom of stairs!)
    draw_basket_back(c, t)

    # 5. Eye-tracking targets so characters genuinely watch the story unfold!
    cx_k, cy_k, _, _, _ = cake_state(t)
    if t < 5.0:
        look_lil = (cx_k + 40, cy_k + 80)
        look_big = (cx_k, cy_k)
        look_mom = (cx_k, cy_k)
    elif t < 16.5:
        look_lil = (cx_k, cy_k)
        look_big = (cx_k, cy_k)
        look_mom = (cx_k, cy_k)
    elif t < 20.8:
        look_lil = (cx_k, cy_k)
        look_big = (cx_k, cy_k)
        look_mom = (BASKET_X, BASKET_RIM_Y - 120)
    else:
        # Heartwarming eye contact between Mom and the brothers!
        look_lil = (1095, 1280)
        look_big = (1095, 1280)
        look_mom = (650, 1340)

    # Show clean badges when characters are clearly visible & not mid-chaos/speech-bubble-collision
    show_lil_badge = (t < 5.4 or (20.8 < t < 28.5)) and not cover_mode
    show_big_badge = (t < 6.4 or (20.8 < t < 21.8) or (25.1 < t < 28.5)) and not cover_mode
    show_mom_badge = ((11.2 < t < 15.6) or (20.8 < t < 25.1)) and not cover_mode
    if cover_mode:
        show_lil_badge = show_big_badge = show_mom_badge = True

    # Draw characters in clean depth order
    head_m, _ = draw_character(c, "mom", t, look_target=look_mom, show_badge=show_mom_badge)
    head_b, _ = draw_character(c, "big", t, look_target=look_big, show_badge=show_big_badge)
    head_l, _ = draw_character(c, "lil", t, look_target=look_lil, show_badge=show_lil_badge)

    # 6. Laundry basket FRONT (properly covers brothers' legs once they crash inside!)
    draw_basket_front(c, t)

    # 7. Birthday cake (always cleanly in front of hands & never obscured!)
    draw_cake(c, t)

    # 8. Comic impact effects, sparkles, flying laundry
    draw_comic_effects(c, t, head_b, head_l)

    # 9. Story Text, Clean Frame-1 Hook, Dialogue Bubbles & Finale (skipped in cover_mode)
    if not cover_mode:
        if t < 3.05:
            # CLEAN HUGE HOOK RIGHT ON FRAME 1 (t=0.0)!
            draw_top_scrim(c)
            # Punchy immediate presence on frame 1 (pop 1.0 -> 1.07 -> 1.0 over 0.35s)
            pop = 1.0 + 0.07 * math.sin(clamp(t / 0.35) * math.pi)
            draw_headline(c, "MOM'S CAKE!!", 178, 122, fill=(255, 224, 62), style="black", scale_pop=pop)
            sub_a = clamp(t / 0.25 + 0.65)
            draw_headline(c, "don't drop it...", 296, 60, fill=(255, 248, 240), style="bold", scale_pop=0.95 + 0.05 * sub_a)
        elif 3.05 <= t < 5.20:
            draw_top_scrim(c, alpha=95)
            pop = ease_out_back(clamp((t - 3.05) / 0.28))
            draw_headline(c, "careful... careful...", 210, 74, fill=(255, 250, 240), style="bold", scale_pop=pop)
        elif 5.25 <= t < 5.75:
            draw_top_scrim(c, alpha=105)
            pop = ease_out_back(clamp((t - 5.25) / 0.16))
            draw_headline(c, "UH OH!!", 215, 118, fill=(255, 112, 112), style="italic", scale_pop=pop)
        elif 5.75 <= t < 8.4:
            draw_top_scrim(c, alpha=105)
            pop = ease_out_back(clamp((t - 5.75) / 0.22))
            draw_headline(c, "WHOOOAA!", 215, 126, fill=(255, 108, 116), style="italic", scale_pop=pop)
        elif 8.6 <= t < 12.1:
            draw_top_scrim(c, alpha=100)
            pop = ease_out_back(clamp((t - 8.6) / 0.22))
            draw_headline(c, "I GOT IT!", 215, 116, fill=(104, 206, 255), style="italic", scale_pop=pop)
        elif 12.2 <= t < 15.6:
            draw_top_scrim(c, alpha=100)
            pop = ease_out_back(clamp((t - 12.2) / 0.22))
            draw_headline(c, "THE CAKE!!", 215, 116, fill=(255, 178, 86), style="italic", scale_pop=pop)
        elif 16.05 <= t < 18.0:
            draw_top_scrim(c, alpha=105)
            pop = ease_out_back(clamp((t - 16.05) / 0.22))
            draw_headline(c, "MOM CAUGHT IT!", 215, 104, fill=(128, 255, 172), style="black", scale_pop=pop)
        elif 18.2 <= t < 20.8:
            draw_top_scrim(c, alpha=100)
            pop = ease_out_elastic(clamp((t - 18.2) / 0.45))
            draw_headline(c, "BOING!!", 215, 126, fill=(128, 224, 255), style="italic", scale_pop=pop)

        # Heartwarming Dialogue Bubbles (zero overlap with characters, cake, or badges!)
        if 21.8 <= t < 25.0:
            draw_speech_bubble(c, 470, 745, "You saved the cake!", head_b[0] + 8, head_b[1] - 118,
                               appear_u=(t - 21.8) / 0.38, size_1x=58, accent=(224, 242, 255))
        if 25.2 <= t < 28.5:
            draw_speech_bubble(c, 610, 745, "We saved each other.", head_m[0] - 8, head_m[1] - 122,
                               appear_u=(t - 25.2) / 0.38, size_1x=58, accent=(255, 228, 240))

        # Emotional Birthday Finale!
        if t >= 28.6:
            dt_f = t - 28.6
            u = ease_out_back(clamp(dt_f / 0.45))
            draw_top_scrim(c, alpha=125)
            draw_confetti(c, t, 28.6)
            pulse = 1.0 + 0.08 * math.sin(dt_f * 5.2)
            # Cleanly centered in open space ABOVE characters & cake (world y=840 -> screen y≈680)
            draw_heart(c, 820, 845, 7.6 * clamp(u, 0.1, 1.15), pulse=pulse)
            draw_headline(c, "HAPPY BIRTHDAY,", 195, 88, fill=(255, 224, 92), style="black", scale_pop=clamp(u, 0.2, 1.12))
            draw_headline(c, "MOM!", 305, 118, fill=(255, 154, 196), style="black", scale_pop=clamp(u, 0.2, 1.12))

    # 10. Downsample 2x -> 1x using exact 2x2 area box filter (crisp, fast anti-aliasing!)
    out = c.img.resize((W, H), Image.Resampling.BOX)
    # 11. Subtle cinematic vignette
    out.paste(VIGNETTE_IMG, (0, 0), VIGNETTE_IMG)
    return out

def render_cover():
    """Dedicated ultra-clean dramatic cover image (ZERO overlapping story text or badges!)."""
    # Peak dramatic slip moment (6.85s): cake soaring high above Lil Bro, peel flying, Big Bro lunging!
    img = render_frame(6.85, cover_mode=True)
    # Render clean cover title overlays at 2x then downsample for ultra-crisp text!
    ov = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # Subtle dark top & bottom readability scrims
    for y in range(440 * SS):
        a = int(155 * ((1.0 - y / (440 * SS)) ** 1.5))
        d.line([(0, y), (SW, y)], fill=(18, 12, 34, a))
    for y in range(SH - 340 * SS, SH):
        u = (y - (SH - 340 * SS)) / (340 * SS)
        a = int(165 * (u ** 1.4))
        d.line([(0, y), (SW, y)], fill=(18, 12, 34, a))

    f_top = get_font(126 * SS, "black")
    f_bot = get_font(104 * SS, "italic")
    # Top hook
    d.text((SW * 0.5 + 7 * SS, 215 * SS + 10 * SS), "MOM'S CAKE!!", font=f_top,
           fill=(14, 8, 26, 190), anchor="mm", stroke_width=14 * SS, stroke_fill=(14, 8, 26, 190))
    d.text((SW * 0.5, 215 * SS), "MOM'S CAKE!!", font=f_top,
           fill=(255, 224, 62, 255), anchor="mm", stroke_width=14 * SS, stroke_fill=(28, 18, 42, 255))
    # Bottom dramatic tease
    d.text((SW * 0.5 + 7 * SS, 1745 * SS + 10 * SS), "HE SLIPPED!!", font=f_bot,
           fill=(14, 8, 26, 190), anchor="mm", stroke_width=12 * SS, stroke_fill=(14, 8, 26, 190))
    d.text((SW * 0.5, 1745 * SS), "HE SLIPPED!!", font=f_bot,
           fill=(255, 255, 255, 255), anchor="mm", stroke_width=12 * SS, stroke_fill=(28, 18, 42, 255))

    ov1 = ov.resize((W, H), Image.Resampling.BOX)
    img.paste(ov1, (0, 0), ov1)
    return img

# ---------- Upgraded Musical Score + Synced Cartoon SFX (No Narration) ----------
SR = 44100

def synth_audio(path):
    n = int(round(DUR * SR))
    mix = np.zeros(n, dtype=np.float64)

    def add(sig, start_s, gain=1.0):
        i = int(round(start_s * SR))
        if i >= n or len(sig) == 0:
            return
        if i < 0:
            sig = sig[-i:]
            i = 0
        j = min(n, i + len(sig))
        mix[i:j] += sig[:j - i] * gain

    def marimba(freq, dur=0.45):
        s = np.arange(int(dur * SR)) / SR
        env = np.exp(-8.5 * s) * (1.0 - np.exp(-180.0 * s))
        w = (0.72 * np.sin(2 * np.pi * freq * s)
             + 0.22 * np.sin(2 * np.pi * freq * 4.0 * s) * np.exp(-26.0 * s)
             + 0.08 * np.sin(2 * np.pi * freq * 2.0 * s) * np.exp(-14.0 * s))
        return w * env

    def epiano_chord(freqs, dur=1.6):
        s = np.arange(int(dur * SR)) / SR
        env = np.exp(-1.6 * s) * (1.0 - np.exp(-45.0 * s))
        w = np.zeros_like(s)
        for f in freqs:
            w += 0.65 * np.sin(2 * np.pi * f * s) + 0.22 * np.sin(2 * np.pi * 2 * f * s) * np.exp(-3.5 * s)
        return (w / max(1, len(freqs))) * env

    def bass_pluck(freq, dur=0.55):
        s = np.arange(int(dur * SR)) / SR
        env = np.exp(-4.5 * s) * (1.0 - np.exp(-120.0 * s))
        return (0.8 * np.sin(2 * np.pi * freq * s) + 0.2 * np.sin(2 * np.pi * 2 * freq * s)) * env

    def sweep(f0, f1, dur, kind="sine", decay=2.5):
        s = np.arange(int(dur * SR)) / SR
        f = np.geomspace(max(20.0, f0), max(20.0, f1), len(s))
        ph = 2 * np.pi * np.cumsum(f) / SR
        if kind == "tri":
            w = 2 * np.abs(2 * (ph / (2 * np.pi) % 1) - 1) - 1
        else:
            w = np.sin(ph)
        return w * np.exp(-decay * s) * (1.0 - np.exp(-90.0 * s))

    def noise_burst(dur, cutoff_n=80, seed=1):
        rng = np.random.default_rng(seed)
        raw = rng.standard_normal(int(dur * SR))
        if cutoff_n > 1:
            k = np.ones(cutoff_n) / cutoff_n
            raw = np.convolve(raw, k, mode="same")
        s = np.arange(len(raw)) / SR
        return raw * np.hanning(len(raw)) * np.exp(-2.2 * s)

    # --- 1. Cheerful Family Music Track (C - G - Am - F -> warm slow-mo suspense -> joyful return!) ---
    chords = [
        [261.63, 329.63, 392.00, 523.25],  # C
        [196.00, 246.94, 293.66, 392.00],  # G
        [220.00, 261.63, 329.63, 440.00],  # Am
        [174.61, 220.00, 261.63, 349.23],  # F
    ]
    beat = 0.34
    step = 0
    tm = 0.0
    while tm < DUR - 0.6:
        bar = (step // 4) % 4
        ch = chords[bar]
        slow = (5.65 <= tm < 16.05)
        finale = (tm >= 28.6)
        if slow:
            # Suspenseful slow-motion warm pad + heartbeat pulse!
            if step % 2 == 0:
                add(epiano_chord([ch[0] * 0.5, ch[1], ch[2]], 1.4), tm, 0.14)
                add(sweep(85, 52, 0.22, "sine", 9.0), tm, 0.24)  # heartbeat thump
            tm += beat * 1.9
        else:
            gain_m = 0.21 if finale else 0.17
            # Playful bouncy marimba melody arpeggio
            idx = [0, 2, 1, 3][step % 4]
            oct_m = 2.0 if finale else 1.0
            add(marimba(ch[idx] * oct_m, 0.42), tm, gain_m)
            if step % 4 == 0:
                add(epiano_chord(ch, beat * 3.8), tm, 0.13 if not finale else 0.18)
                add(bass_pluck(ch[0] * 0.5, 0.65), tm, 0.22)
            elif step % 4 == 2:
                add(bass_pluck(ch[2] * 0.5, 0.45), tm, 0.16)
            # Soft brushed shaker on off-beats
            if step % 2 == 1:
                sh = noise_burst(0.055, cutoff_n=12, seed=step + 10)
                add(sh, tm, 0.055)
            tm += beat
        step += 1

    # --- 2. Tightly Synced Cartoon SFX ---
    # Wooden stair footsteps during Lil Bro's careful walk (0.4..4.8s)
    for ft in [0.45, 1.15, 1.85, 2.55, 3.25, 3.95, 4.65]:
        add(sweep(260, 145, 0.075, "sine", 22.0), ft, 0.15)
        add(noise_burst(0.03, cutoff_n=35, seed=int(ft * 100)), ft, 0.06)

    # Big Bro spots banana peel: alert pop! (4.70s)
    add(sweep(680, 1380, 0.14, "tri", 5.0), 4.70, 0.26)

    # Banana squish on anticipation hold (5.25s)
    add(sweep(420, 190, 0.18, "sine", 8.0), 5.25, 0.28)
    add(noise_burst(0.12, cutoff_n=60, seed=19), 5.25, 0.18)

    # Classic rubbery cartoon SLIP slide-whistle UP then slow-mo bass drop! (5.65s)
    add(sweep(480, 1750, 0.34, "sine", 1.8), 5.65, 0.42)
    add(sweep(1600, 320, 0.78, "sine", 1.5), 6.02, 0.30)
    add(sweep(180, 58, 0.55, "sine", 4.0), 5.85, 0.38)  # slow-mo drop!

    # Big Bro crouch spring coil (6.40s) + quick sneaker squeaks (7.1..9.1s)
    add(sweep(240, 420, 0.22, "tri", 4.5), 6.45, 0.22)
    for st in [7.2, 7.8, 8.4, 9.0]:
        add(sweep(1250, 1680, 0.06, "sine", 24.0), st, 0.12)

    # Superhero dive WHOOSH! (9.45s)
    add(noise_burst(0.95, cutoff_n=240, seed=31), 9.40, 0.52)
    add(sweep(480, 1180, 0.42, "sine", 2.5), 9.45, 0.22)

    # Near-miss tension sparkle (12.4s)
    add(sweep(980, 740, 0.32, "tri", 3.5), 12.45, 0.20)

    # Mom's heroic CATCH! Magical sparkling bell ding + harp glissando! (16.05s)
    add(marimba(1567.98, 1.15), 16.05, 0.40)
    add(marimba(2093.00, 1.05), 16.14, 0.30)
    for i, f in enumerate([1046.5, 1318.5, 1568.0, 2093.0, 2637.0]):
        add(marimba(f, 0.65), 16.08 + i * 0.065, 0.18)

    # Brothers' double BOING crash into laundry basket! (17.85s & 18.20s)
    for t_b, amp_b, f_base in [(17.85, 0.42, 165.0), (18.20, 0.58, 135.0)]:
        s = np.arange(int(0.95 * SR)) / SR
        freq = f_base + 240.0 * np.exp(-4.5 * s) * np.sin(2 * np.pi * 8.5 * s)
        boing = np.sin(2 * np.pi * np.cumsum(np.abs(freq)) / SR) * np.exp(-3.4 * s)
        add(boing, t_b, amp_b)
        add(sweep(110, 46, 0.32, "sine", 7.5), t_b, amp_b * 1.1)  # soft laundry thud
        add(noise_burst(0.22, cutoff_n=140, seed=int(t_b * 10)), t_b, 0.22)

    # Dizzy little twinkles (19.0..19.8s)
    for i, f in enumerate([1180, 1480, 1280, 1580]):
        add(marimba(f, 0.24), 18.95 + i * 0.18, 0.14)

    # Cute dialogue bubble pop blips (21.8s Big Bro, 25.2s Mom)
    add(sweep(540, 880, 0.16, "tri", 6.0), 21.80, 0.24)
    add(sweep(780, 1180, 0.16, "tri", 6.0), 25.20, 0.24)

    # Birthday Finale confetti pop + joyful Cmaj9 chime swell! (28.6s)
    add(noise_burst(0.18, cutoff_n=40, seed=99), 28.60, 0.36)
    for i, f in enumerate([523.25, 659.25, 783.99, 987.77, 1174.66, 1567.98]):
        add(marimba(f, 1.45), 28.62 + i * 0.085, 0.24)
    add(epiano_chord([261.63, 329.63, 392.00, 493.88, 587.33], 3.8), 28.75, 0.26)

    # Gentle fade-out last 0.7s + clean soft limiting (zero clipping!)
    fade_n = int(0.7 * SR)
    mix[-fade_n:] *= np.linspace(1.0, 0.0, fade_n) ** 1.5
    mix = np.tanh(mix * 1.18)
    peak = max(1e-4, float(np.max(np.abs(mix))))
    mix = (mix / peak) * 0.90

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((mix * 32767.0).astype(np.int16).tobytes())

# ---------- Worker & Main Entry ----------
def _render_frame_bytes(frame_idx):
    t = frame_idx / FPS
    img = render_frame(t, cover_mode=False)
    return frame_idx, img.tobytes()

def save_contact_sheet(times, out_path):
    """Render a high-detail 4x3 (or 3xN) contact sheet with timestamp labels."""
    cols = 4
    rows = (len(times) + cols - 1) // cols
    tw, th = 360, 640
    sheet = Image.new("RGB", (cols * tw, rows * th), (16, 14, 24))
    f_lbl = get_font(26, "bold")
    for idx, t in enumerate(times):
        fr = render_frame(t, cover_mode=False).resize((tw, th), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(fr, "RGBA")
        d.rounded_rectangle([10, 10, 118, 46], 10, fill=(14, 10, 26, 200))
        d.text((64, 28), f"{t:04.1f}s", font=f_lbl, fill=(255, 232, 110, 255), anchor="mm")
        sheet.paste(fr, ((idx % cols) * tw, (idx // cols) * th))
    sheet.save(out_path, quality=92)
    print(f"Saved contact sheet: {out_path}")

def main():
    parser = argparse.ArgumentParser(
        prog="stick-tales",
        description="Render the example stick-figure story \"MOM'S CAKE!!\" "
                    "(33s, 1080x1920, 30fps) with synthesized music and SFX.")
    parser.add_argument("--preview", action="store_true",
                        help="Render 12-frame contact sheet & cover only (fast check)")
    parser.add_argument("--output", metavar="DIR", default=None,
                        help="Output directory (default: ./output, or $STICK_TALES_OUTPUT)")
    args = parser.parse_args()

    global OUT, WORK
    if args.output:
        OUT = os.path.abspath(args.output)
        WORK = os.path.join(OUT, "work")
    os.makedirs(WORK, exist_ok=True)

    t0 = time.time()
    init_assets()
    print(f"Assets initialized in {time.time() - t0:.2f}s", flush=True)

    # 12 key beats across the entire 33s story
    check_times = [0.0, 2.5, 4.8, 5.5, 6.8, 9.8, 12.6, 16.2, 18.3, 23.2, 26.8, 30.8]
    sheet_path = os.path.join(WORK, "contact-sheet.jpg")
    cover_path = os.path.join(OUT, "moms-cake-cover.jpg")

    save_contact_sheet(check_times, sheet_path)
    cover_img = render_cover()
    cover_img.save(cover_path, quality=93)
    print(f"Saved cover: {cover_path}", flush=True)

    if args.preview:
        print(f"Preview complete in {time.time() - t0:.2f}s")
        return

    # Full render: audio + multiprocessing 990 frames piped straight to ffmpeg
    wav_path = os.path.join(WORK, "audio.wav")
    synth_audio(wav_path)
    print(f"Audio synthesized: {wav_path} ({time.time() - t0:.2f}s)", flush=True)

    mp4_path = os.path.join(OUT, "moms-cake.mp4")
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
        "-shortest", mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    n_workers = max(1, min(4, os.cpu_count() or 1))
    print(f"Rendering {N_FRAMES} frames ({DUR:.1f}s @ {FPS}fps) on {n_workers} cores...", flush=True)
    with mp.Pool(processes=n_workers) as pool:
        for idx, raw_bytes in pool.imap(_render_frame_bytes, range(N_FRAMES), chunksize=6):
            proc.stdin.write(raw_bytes)
            if idx % 150 == 0 or idx == N_FRAMES - 1:
                print(f"  frame {idx + 1}/{N_FRAMES} ({idx / FPS:.1f}s) elapsed {time.time() - t0:.1f}s", flush=True)

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")
    ret = proc.wait()
    if ret != 0:
        print("FFMPEG ERROR:\n", err, file=sys.stderr)
        sys.exit(ret)
    print(f"Done! {mp4_path} rendered in {time.time() - t0:.1f}s")

if __name__ == "__main__":
    main()
