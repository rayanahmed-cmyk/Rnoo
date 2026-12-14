#!/usr/bin/env python3
"""
Lego birthday scene  (Python + pygame + PyOpenGL)
Keep this file next to voxel_cake.py.

    pip install pygame PyOpenGL numpy
    python lego_scene.py

A boy and a girl walk in carrying the blue Lego cake, set it on a table,
light the candles, then pull a rose out of their pockets and show it to the camera.

Controls
    Hold left mouse button -> orbit/spin the camera (it eases back when released)
    Mouse wheel            -> zoom
    Space / R              -> replay
    Esc                    -> quit
"""
import math
import numpy as np

from voxel_cake import build_voxels, PALETTE as CAKE_PAL, CX as CK_X, CY as CK_Y

# ------------------------------------------------------------------ palette
PAL = dict(CAKE_PAL)
PAL.update({
    10: (247, 226, 205),  # skin
    11: (196, 110, 52),   # boy hair
    12: (170, 92, 50),    # girl hair
    13: (24, 24, 28),     # black
    14: (40, 122, 150),   # teal
    15: (242, 240, 232),  # white / cream
    16: (30, 52, 44),     # boy pants
    17: (150, 98, 112),   # girl pants
    18: (78, 46, 38),     # girl shoes
    19: (205, 228, 230),  # pale stripe
    20: (150, 198, 206),  # blue stripe
    21: (42, 28, 28),     # eyes / mouth
    22: (212, 136, 198),  # rose outer petals
    23: (180, 88, 154),   # rose inner petals
    24: (142, 42, 104),   # rose centre
    25: (245, 238, 222),  # rose stud
    26: (38, 80, 60),     # leaves / stem
    27: (200, 164, 130),  # table wood
    28: (150, 112, 90),   # table dark wood
    29: (236, 218, 216),  # floor A
    30: (222, 200, 204),  # floor B
    34: (248, 246, 249),  # wrapping paper
    35: (240, 236, 246),  # paper shade
    36: (112, 142, 214),  # ribbon blue
    37: (240, 132, 164),  # bouquet rose outer
    38: (214, 88, 130),   # bouquet rose mid
    39: (176, 44, 92),    # bouquet rose centre
    40: (248, 238, 228),  # baby's breath
    41: (70, 112, 76),    # bouquet leaves
    32: (62, 62, 70),     # boy pocket flap
    33: (30, 96, 120),    # girl pocket patch
})
SKIN, BHAIR, GHAIR, BLACK, TEAL, WHITE, BPANTS, GPANTS, GSHOE = 10, 11, 12, 13, 14, 15, 16, 17, 18
PALE, STRIPE, DARK, R_OUT, R_IN, R_MID, R_STUD, LEAF = 19, 20, 21, 22, 23, 24, 25, 26
WOOD, WOOD2, FLOOR_A, FLOOR_B, FLAP, PATCH = 27, 28, 29, 30, 32, 33

# --------------------------------------------------------- matrix helpers
def T(x, y, z):
    M = np.eye(4); M[:3, 3] = (x, y, z); return M

def S(sx, sy=None, sz=None):
    sy = sx if sy is None else sy; sz = sx if sz is None else sz
    return np.diag([sx, sy, sz, 1.0])

def Rx(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    M = np.eye(4); M[1, 1] = c; M[1, 2] = -s; M[2, 1] = s; M[2, 2] = c; return M

def Ry(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    M = np.eye(4); M[0, 0] = c; M[0, 2] = s; M[2, 0] = -s; M[2, 2] = c; return M

def Rz(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    M = np.eye(4); M[0, 0] = c; M[0, 1] = -s; M[1, 0] = s; M[1, 1] = c; return M

def clamp(v, a=0.0, b=1.0): return max(a, min(b, v))

def sstep(a, b, t):
    u = clamp((t - a) / (b - a)); return u * u * (3 - 2 * u)

# ------------------------------------------------------------- mesh maker
class Part:
    def __init__(self, V, N, C, alpha=None):
        self.V, self.N, self.C, self.n, self.alpha = V, N, C, len(V), alpha


def make_mesh(g, pivot, seed=1):
    """Voxel grid -> triangle mesh (exposed faces only, cheap AO). Grid is (x, y, z-up, front = -y)."""
    solid = g > 0
    PAD = 2
    P = np.pad(solid, PAD)
    X, Y, Z = g.shape
    pal = np.zeros((64, 3), dtype=np.float32)
    for k, v in PAL.items():
        pal[k] = np.array(v, dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    s = 0.475
    V, Nn, C = [], [], []
    for axis in range(3):
        for sign in (1, -1):
            d = np.zeros(3, dtype=int); d[axis] = sign
            nb = P[PAD + d[0]:PAD + d[0] + X, PAD + d[1]:PAD + d[1] + Y, PAD + d[2]:PAD + d[2] + Z]
            idx = np.argwhere(solid & ~nb)
            if len(idx) == 0:
                continue
            t1 = np.zeros(3, dtype=int); t1[(axis + 1) % 3] = 1
            t2 = np.zeros(3, dtype=int); t2[(axis + 2) % 3] = 1
            ring = np.zeros(len(idx))
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if a == 0 and b == 0:
                        continue
                    o = d + a * t1 + b * t2 + PAD
                    ring += P[idx[:, 0] + o[0], idx[:, 1] + o[1], idx[:, 2] + o[2]]
            shade = (1.0 - 0.04 * ring) * (1.0 + rng.uniform(-0.02, 0.02, len(idx)))
            col = pal[g[idx[:, 0], idx[:, 1], idx[:, 2]]] * shade[:, None]
            ctr = idx.astype(np.float32)
            quad = [ctr + s * (d + a * t1 + b * t2) for (a, b) in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            fv = np.stack([quad[k] for k in (0, 1, 2, 0, 2, 3)], axis=1)
            V.append(fv.reshape(-1, 3))
            Nn.append(np.tile(d.astype(np.float32), (len(idx) * 6, 1)))
            C.append(np.repeat(col, 6, axis=0))
    V = np.concatenate(V).astype(np.float32) - np.array(pivot, dtype=np.float32)
    Nn = np.concatenate(Nn).astype(np.float32)
    C = np.concatenate(C).astype(np.float32)
    conv = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)   # grid -> GL
    return Part(V @ conv.T, Nn @ conv.T, C)

# ------------------------------------------------------------- grid tools
def box(g, x0, x1, y0, y1, z0, z1, c):
    g[max(x0, 0):x1 + 1, max(y0, 0):y1 + 1, max(z0, 0):z1 + 1] = c

def paint(g, x0, x1, y0, y1, z0, z1, c):
    """Colour only voxels that already exist."""
    sub = g[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1]
    sub[sub > 0] = c

# --------------------------------------------------------------- characters
def build_head(girl):
    """Head built at 2x resolution (drawn at 0.5 scale) so the face can have real detail."""
    rng = np.random.default_rng(5 if girl else 4)
    g = np.zeros((30, 30, 34), dtype=np.uint8)
    cx, cy, cz, a = 13.5, 13.5, 11.5, 12.0
    X, Y, Z = np.meshgrid(np.arange(30), np.arange(30), np.arange(34), indexing="ij")
    skin = (np.abs((X - cx) / a) ** 5 + np.abs((Y - cy) / a) ** 5 + np.abs((Z - cz) / 12.0) ** 5) <= 1.0
    skin &= (X >= 0) & (Z >= 0)
    g[skin] = SKIN
    H = GHAIR if girl else BHAIR

    def hair(mask):
        g[mask & skin] = H

    def front_y(x, z):
        ys = np.where(g[x, :, z] > 0)[0]
        return int(ys.min()) if len(ys) else None

    def face(x, z, c=DARK, layers=2):
        y = front_y(x, z)
        if y is None or g[x, y, z] != SKIN:
            return
        for k in range(layers):
            if g[x, y + k, z] == SKIN:
                g[x, y + k, z] = c

    front = Y < 9
    if not girl:
        hair(Z >= 19)                                        # top
        hair((Y >= 17) & (Z >= 3))                           # back
        hair(((X <= 3) | (X >= 24)) & (Y >= 9) & (Z >= 6))   # sides
        thr = 17 - ((X * 5) % 3)
        hair(front & (Z >= thr))                             # fringe, jagged edge
        hair(front & (X <= 9) & (Z >= 13 - ((X * 3) % 2)))   # swoop over the left side
        for x in range(5, 23):                               # tousled tuft on top
            for y in range(4, 22):
                h = int(6 - abs(x - 13) / 2.0 - abs(y - 11) / 2.5 + rng.integers(-1, 2))
                for z in range(23, 23 + max(h, 0)):
                    g[x, y, z] = H
        for x in range(2, 10):                               # front swoop tuft
            for z in range(20, 24 + (x % 3)):
                for y in range(3, 7):
                    g[x, y, z] = H
        eye = [(17, 14), (16, 13), (17, 13), (18, 13), (16, 12), (17, 12), (18, 12),
               (16, 11), (17, 11), (18, 11), (16, 10), (17, 10), (18, 10), (17, 9)]
    else:
        hair(Z >= 20)
        hair((Y >= 14) & (Z >= 0))
        hair(((X <= 4) | (X >= 23)) & (Z >= 2))              # long side hair
        hair(front & (Z >= 17))                              # bangs
        hair(front & (X <= 15) & (Z >= 11 + (X - 4) * 0.45)) # swept over one eye
        for (px, py, pz, r) in ((13.5, 14, 28, 5.5), (13.5, 14, 33, 2.5)):   # bun
            m = (X - px) ** 2 + (Y - py) ** 2 + (Z - pz) ** 2 <= r * r
            g[m] = H
        for (px, py, pz) in ((3, 9, 2), (24, 9, 2), (3, 15, 1), (24, 15, 1)):  # curls
            m = (X - px) ** 2 + (Y - py) ** 2 + (Z - pz) ** 2 <= 9
            g[m & (Z >= 0)] = H
        eye = [(17, 14), (16, 13), (17, 13), (18, 13), (16, 12), (17, 12), (18, 12),
               (16, 11), (17, 11), (18, 11), (16, 10), (17, 10), (18, 10), (17, 9)]
    for (x, z) in eye:                                       # one big oval eye
        face(x, z, DARK, 2)
    for x in range(7, 21):                                   # wide smile with upturned ends
        z = 5 + int(round((x - 13.5) ** 2 / 11.0))
        face(x, z, DARK, 1)
        if abs(x - 13.5) > 4:
            face(x, z - 1, DARK, 1)
    return make_mesh(g, (13.5, 13.5, -0.5), 11)


def build_torso(girl):
    g = np.zeros((18, 10, 18), dtype=np.uint8)
    if not girl:
        box(g, 0, 17, 0, 9, 0, 17, BLACK)
        box(g, 5, 12, 0, 2, 0, 17, TEAL)
        box(g, 4, 8, 0, 1, 13, 15, BLACK); box(g, 9, 13, 0, 1, 13, 15, BLACK)   # bow tie
        box(g, 8, 9, 0, 1, 13, 15, 13)
        box(g, 1, 5, 0, 0, 5, 6, FLAP)                                          # pocket
    else:
        box(g, 0, 17, 0, 9, 0, 17, TEAL)
        for z in range(18):
            box(g, 5, 12, 0, 2, z, z, PALE if (z // 2) % 2 == 0 else STRIPE)
        box(g, 5, 12, 0, 2, 0, 1, WHITE)                                        # hem
        box(g, 12, 16, 0, 0, 5, 6, PATCH)                                       # pocket
    return make_mesh(g, (8.5, 4.5, -0.5), 12)


def build_arm(girl):
    g = np.zeros((8, 8, 18), dtype=np.uint8)
    if not girl:
        box(g, 0, 7, 0, 7, 10, 17, BLACK); box(g, 0, 7, 0, 7, 4, 9, WHITE)
    else:
        box(g, 0, 7, 0, 7, 9, 17, TEAL)
        for z in range(4, 9):
            box(g, 0, 7, 0, 7, z, z, PALE if (z // 2) % 2 == 0 else STRIPE)
    box(g, 0, 7, 0, 7, 0, 3, SKIN)
    return make_mesh(g, (3.5, 3.5, 17.5), 13)


def build_leg(girl):
    g = np.zeros((8, 8, 18), dtype=np.uint8)
    box(g, 0, 7, 0, 7, 5, 17, GPANTS if girl else BPANTS)
    box(g, 0, 7, 0, 7, 0, 4, GSHOE if girl else BLACK)
    return make_mesh(g, (3.5, 3.5, 17.5), 14)

# ------------------------------------------------------------------- props
def build_rose():
    g = np.zeros((24, 24, 48), dtype=np.uint8)
    box(g, 11, 12, 11, 12, 0, 32, LEAF)
    for i in range(6):                                   # leaves
        w = 1 if 1 <= i <= 4 else 0
        box(g, 13 + i, 13 + i, 11 - w, 12 + w, 10 + i, 10 + i, LEAF)
        box(g, 10 - i, 10 - i, 11 - w, 12 + w, 16 + i, 16 + i, LEAF)
    c = 11.5
    X, Y = np.meshgrid(np.arange(24), np.arange(24), indexing="ij")
    r = np.hypot(X - c, Y - c); th = np.arctan2(Y - c, X - c)
    for z in range(30, 43):
        h = z - 31
        if h < 0:
            g[r <= 2.4, z] = LEAF; continue
        hh = h / 11.0
        Ro = 2.6 + 4.2 * hh ** 0.55 + 0.7 * np.cos(5 * th + h * 0.35)
        outer = (r <= Ro) & (r >= Ro - 1.7)
        if h <= 2:
            outer = r <= Ro
        g[outer, z] = R_OUT
        if h >= 5:
            swirl = outer & (np.sin(2 * th - h * 0.7) > 0.55)
            g[swirl, z] = R_IN
        if h <= 9:
            Ri = 1.2 + 3.0 * (h / 9.0) ** 0.7
            g[(r <= Ri) & (r >= Ri - 1.3), z] = R_IN
            if h <= 8:
                g[r < Ri - 1.3, z] = R_MID
        if h in (9, 10):
            g[r <= 1.0, z] = R_STUD
    return make_mesh(g, (11.5, 11.5, 20.0), 15)


TABLE_Y = 26.0
TABLE_R = 36.0


def cylinder(r, y0, h, color, seg=64):
    """Smooth cylinder (side + caps) as triangles."""
    col = np.array(color, dtype=np.float32) / 255.0
    V, Nn = [], []
    th = np.linspace(0, 2 * np.pi, seg + 1)
    for i in range(seg):
        a0, a1 = th[i], th[i + 1]
        p0 = (r * math.cos(a0), r * math.sin(a0)); p1 = (r * math.cos(a1), r * math.sin(a1))
        n0 = (math.cos(a0), 0, math.sin(a0)); n1 = (math.cos(a1), 0, math.sin(a1))
        q = [((p0[0], y0, p0[1]), n0), ((p1[0], y0, p1[1]), n1),
             ((p1[0], y0 + h, p1[1]), n1), ((p0[0], y0 + h, p0[1]), n0)]
        for k in (0, 1, 2, 0, 2, 3):
            V.append(q[k][0]); Nn.append(q[k][1])
        for yy, nn in ((y0 + h, (0, 1, 0)), (y0, (0, -1, 0))):
            for pt in ((0, 0), p0, p1):
                V.append((pt[0], yy, pt[1])); Nn.append(nn)
    V = np.array(V, dtype=np.float32); Nn = np.array(Nn, dtype=np.float32)
    return V, Nn, np.tile(col, (len(V), 1))


def build_table():
    """Low white round table with four round legs."""
    parts = [cylinder(TABLE_R, TABLE_Y - 2.0, 2.0, (248, 243, 243)),
             cylinder(TABLE_R - 0.9, TABLE_Y - 2.9, 0.9, (240, 234, 235))]
    for sx in (-1, 1):
        for sz in (-1, 1):
            V, Nn, C = cylinder(3.4, 0.0, TABLE_Y - 2.9, (246, 240, 240), 28)
            parts.append((V + np.array([sx * 20.0, 0, sz * 20.0], dtype=np.float32), Nn, C))
    return Part(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]))


def build_shadow(alpha, seg=40):
    V = []
    for i in range(seg):
        a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
        V += [(0, 0, 0), (math.cos(a0), 0, math.sin(a0)), (math.cos(a1), 0, math.sin(a1))]
    V = np.array(V, dtype=np.float32)
    return Part(V, np.tile(np.array([0, 1, 0], dtype=np.float32), (len(V), 1)),
                np.zeros((len(V), 3), dtype=np.float32), alpha)


def build_bouquet():
    """Pink roses in white paper with a blue ribbon, lying along +x (built at 2x, drawn at 0.45)."""
    X, Y, Z = 64, 44, 34
    g = np.zeros((X, Y, Z), dtype=np.uint8)
    cy = 22
    rng = np.random.default_rng(21)
    PAPER, PAPER2, RIB, OUT, MID, CEN, BREATH, LEAFG = 34, 35, 36, 37, 38, 39, 40, 41

    def Rr(x): return 2.5 + 0.17 * x

    def put(x, y, z, c):
        if 0 <= x < X and 0 <= y < Y and 0 <= z < Z: g[x, y, z] = c

    for x in range(0, 46):                                   # paper cone (open trough)
        R_ = Rr(x)
        for y in range(Y):
            for z in range(Z):
                d = math.hypot(y - cy, z - R_)
                if R_ - 1.3 <= d <= R_ and z <= R_ * 1.25:
                    g[x, y, z] = PAPER if (x + y + z) % 5 else PAPER2
    for x in range(28, 49):                                  # paper wings around the flowers
        for side in (-1, 1):
            yv = int(round(cy + side * (Rr(x) + 1.2 + 1.2 * math.sin(x * 0.5))))
            z0 = int(Rr(x) * 0.9)
            for z in range(z0, z0 + 3 + (x - 28) // 6):
                put(x, yv, z, PAPER if z % 3 else PAPER2)
    for x in (11, 12, 13):                                   # ribbon around the paper
        R_ = Rr(x)
        for y in range(Y):
            for z in range(Z):
                d = math.hypot(y - cy, z - R_)
                if R_ - 1.3 <= d <= R_ + 1.0 and z <= R_ * 1.25:
                    g[x, y, z] = RIB

    def rose(cx, cy_, cz, r):
        for x in range(int(cx - r) - 1, int(cx + r) + 2):
            for y in range(int(cy_ - r) - 1, int(cy_ + r) + 2):
                for z in range(int(cz - r) - 1, int(cz + r) + 2):
                    dx, dy, dz = x - cx, y - cy_, z - cz
                    dd = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if dd <= r and dz >= -0.45 * r:
                        q = dd / r
                        c = OUT
                        if q < 0.38: c = CEN
                        elif q < 0.68 or math.sin(2 * math.atan2(dy, dx) + q * 7) > 0.55: c = MID
                        put(x, y, z, c)

    for (lx, ly, lz) in ((30, -6, 10), (30, 6, 10), (34, 0, 9), (47, -7, 9), (47, 7, 9), (40, -9, 8), (40, 9, 8)):
        for i in range(4):                                   # leaves
            for j in range(3):
                put(lx + i, cy + ly + j - 1, lz + i // 2, LEAFG)
    for (rx, ry, rz, rr) in ((46, 2, 14, 6.5), (39, -6, 13, 6.0), (39, 7, 13, 6.0), (49, -6, 13, 6.0),
                             (33, 0, 12, 5.5), (51, 7, 12, 5.5), (43, -1, 18, 6.0)):
        rose(rx, cy + ry, rz, rr)
    for _ in range(18):                                      # baby's breath
        x = int(rng.integers(30, 52)); y = cy + int(rng.integers(-9, 10)); top = int(rng.integers(15, 21))
        for z in range(int(Rr(x) * 0.9), top):
            if g[x, y, z] == 0: g[x, y, z] = LEAFG
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    if 0 <= x + dx < X and 0 <= y + dy < Y and 0 <= top + dz < Z and g[x + dx, y + dy, top + dz] == 0:
                        g[x + dx, y + dy, top + dz] = BREATH
    yb = 16                                                  # ribbon bow on the front side
    for (x0, x1) in ((4, 10), (14, 20)):
        g[x0:x1 + 1, yb:yb + 2, 2:9] = RIB
        g[x0 + 2:x1 - 1, yb:yb + 2, 4:7] = 0
    g[10:14, yb - 1:yb + 3, 3:8] = RIB
    for i in range(13):                                      # tails
        x1_, y1_ = int(11 - 0.9 * i), int(15 - 1.1 * i)
        g[max(x1_, 0):x1_ + 3, max(y1_, 0):y1_ + 2, 0] = RIB
        x2_, y2_ = int(13 + 0.3 * i), int(15 - 1.05 * i)
        g[x2_:x2_ + 3, max(y2_, 0):y2_ + 2, 0] = RIB
    return make_mesh(g, (26, 22, -0.5), 21)


def build_cake_parts():
    g = build_voxels()
    fm = g == 3
    body = np.where(fm, 0, g).astype(np.uint8)
    cake = make_mesh(body, (CK_X, CK_Y, -0.5), 18)
    flames = []
    for lo, hi in ((0, 34), (34, 46), (46, 80)):
        m = np.zeros_like(fm); m[lo:hi] = fm[lo:hi]
        pts = np.argwhere(m)
        xc = (pts[:, 0].min() + pts[:, 0].max()) / 2
        yc = (pts[:, 1].min() + pts[:, 1].max()) / 2
        zm = pts[:, 2].min()
        fg = np.where(m, 3, 0).astype(np.uint8)
        part = make_mesh(fg, (xc, yc, zm - 0.5), 19)
        flames.append((part, np.array([xc - CK_X, zm, CK_Y - yc])))
    return cake, flames

# ------------------------------------------------------------------ timeline
Z0 = -260.0
T_WALK = 6.0
CAKE_S = 0.5
BODY_X = 45.0
PHI_CARRY, PHI_PLACE, PHI_HANG = 104.0, math.degrees(math.acos((36 - 5 - 26.0) / 18.0)), 8.0
FLAME_T = (8.7, 9.1, 9.5)
T_ROSE = 10.9
T_END = 26.0


class Scene:
    def __init__(self):
        self.table, self.bouquet = build_table(), build_bouquet()
        self.shadows = [build_shadow(a) for a in (0.05, 0.05, 0.05, 0.06)]
        self.cshadows = [build_shadow(a) for a in (0.07, 0.07, 0.08)]
        self.cake, self.flames = build_cake_parts()
        self.rose = build_rose()
        self.chars = {}
        for name, girl in (("boy", False), ("girl", True)):
            self.chars[name] = dict(head=build_head(girl), torso=build_torso(girl),
                                    arm=build_arm(girl), leg=build_leg(girl), girl=girl)

    def camera(self, t):
        d = 270 - 35 * sstep(3, 9, t) - 55 * sstep(11.3, 14.8, t)
        pitch = 14 - 7 * sstep(11.3, 14.8, t)
        return d, pitch, (0.0, 30 + 6 * sstep(11.3, 14.8, t), 0.0)

    def frame(self, t):
        out = [(self.table, np.eye(4), 0), (self.bouquet, T(-4, TABLE_Y, 27.5) @ Ry(12) @ S(0.5), 0)]
        for k, sh in enumerate(self.shadows):
            r = 62 - 8 * k
            out.append((sh, T(0, 0.05 + 0.02 * k, 0) @ S(r, 1, r * 0.85), 3))
        u = clamp(t / T_WALK)
        e = u * (2 - u)
        z = Z0 * (1 - e)
        speed = abs(Z0) * (2 - 2 * u) / T_WALK if u < 1 else 0.0
        amp = clamp(speed / 25.0)
        phase = math.pi * (abs(Z0) * e) / 14.0
        bob = amp * 1.0 * abs(math.sin(phase))

        # inner-arm angle: carry -> place -> release
        phi = PHI_CARRY
        phi += (PHI_PLACE - PHI_CARRY) * sstep(6.0, 6.9, t)
        phi += (PHI_HANG - PHI_PLACE) * sstep(7.3, 8.2, t)
        holding = t < 7.3
        base_y = (36 - 18 * math.cos(math.radians(min(phi, 180))) - 5 + bob) if holding else TABLE_Y
        if t < 7.3 and t >= 6.0:
            base_y = 36 - 18 * math.cos(math.radians(phi)) - 5
        cake_M = T(0, base_y, z) @ S(CAKE_S)
        out.append((self.cake, cake_M, 0))
        for k, (fp, pos) in enumerate(self.flames):
            uu = (t - FLAME_T[k]) / 0.4
            if uu <= 0:
                continue
            sc = uu * (1 + 0.45 * (1 - uu)) if uu < 1 else 1.0
            fl = 1 + 0.09 * math.sin(t * 19 + k * 2) + 0.05 * math.sin(t * 33 + k) if uu >= 1 else 1.0
            Mf = cake_M @ T(*pos) @ S(sc, sc * fl, sc)
            out.append((fp, Mf, 1))
            out.append((fp, cake_M @ T(*pos) @ T(0, 1.2, 0) @ S(sc * 1.9, sc * 1.9 * fl, sc * 1.9), 2))

        nod = 12 * sstep(8.3, 8.8, t) * (1 - sstep(10.3, 10.8, t))
        pr = sstep(T_ROSE, T_ROSE + 0.9, t)
        for name, side in (("boy", -1), ("girl", 1)):
            ch = self.chars[name]
            step = 9.0 * sstep(7.3, 8.3, t)
            B = T(side * (BODY_X + step), bob, z)
            sw = amp * 26 * math.sin(phase) + 18 * math.sin(math.pi * clamp((t - 7.3) / 1.0))
            for k, sh in enumerate(self.cshadows):
                out.append((sh, T(side * (BODY_X + step), 0.06 + 0.02 * k, z) @ S(17 - 3 * k, 1, 11 - 2 * k), 3))
            out.append((ch["torso"], B @ T(0, 18, 0), 0))
            out.append((ch["head"], B @ T(0, 36, 0) @ Rx(nod + 1.5 * math.sin(t * 1.7 + side)) @ S(0.5), 0))
            out.append((ch["leg"], B @ T(-4.5, 18, 0) @ Rx(sw), 0))
            out.append((ch["leg"], B @ T(4.5, 18, 0) @ Rx(-sw), 0))
            out.append((ch["arm"], B @ T(-side * 13, 36, 0) @ Rz(-side * phi), 0))   # inner arm (cake)
            th = -65.0 * pr - amp * 20 * math.sin(phase) * (1 - pr)                  # outer arm
            yaw_in = -side * 14.0 * pr
            out.append((ch["arm"], B @ T(side * 13, 36, 0) @ Ry(yaw_in) @ Rx(th), 0))
            if t >= T_ROSE:
                pocket = np.array([side * 5.5, 24.0, 0.0])
                tip = (T(side * 13, 36, 0) @ Ry(yaw_in) @ Rx(th) @ np.array([0, -18.0, 0, 1.0]))[:3]
                s1 = sstep(0.0, 0.7, pr)
                pos = pocket + (tip - pocket) * s1
                ang = 70.0 * sstep(0.1, 1.0, pr) + 3 * math.sin(t * 2.3 + side) * pr
                sr = 0.3 + 0.7 * sstep(0.0, 0.6, pr)
                out.append((self.rose, B @ T(*pos) @ Ry(yaw_in) @ Rx(ang) @ S(sr), 0))
        out.sort(key=lambda a: a[2])
        return out

# --------------------------------------------------------------------- viewer
BG = (0.93, 0.915, 0.955)   # soft white-lavender studio


def run(scene=None):
    import pygame
    from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE, QUIT, KEYDOWN, K_ESCAPE, K_r, K_SPACE
    from OpenGL.GL import (
        glEnable, glDisable, GL_DEPTH_TEST, GL_LIGHTING, GL_LIGHT0, GL_COLOR_MATERIAL,
        glColorMaterial, GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, GL_NORMALIZE,
        glLightfv, GL_POSITION, GL_DIFFUSE, glLightModelfv, GL_LIGHT_MODEL_AMBIENT,
        glClearColor, glClear, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, glMatrixMode,
        GL_PROJECTION, GL_MODELVIEW, glLoadIdentity, glViewport, glTranslatef, glRotatef,
        glEnableClientState, glDisableClientState, GL_VERTEX_ARRAY, GL_NORMAL_ARRAY,
        GL_COLOR_ARRAY, glVertexPointer, glNormalPointer, glColorPointer, GL_FLOAT,
        glDrawArrays, GL_TRIANGLES, glShadeModel, GL_FLAT, glPushMatrix, glPopMatrix,
        glMultMatrixf, glColor4f, glBlendFunc, GL_BLEND, GL_SRC_ALPHA, GL_ONE, glDepthMask,
        GL_FALSE, GL_TRUE, GL_ONE_MINUS_SRC_ALPHA, GL_SMOOTH, glFogi, glFogf, glFogfv, GL_FOG, GL_FOG_MODE, GL_LINEAR,
        GL_FOG_START, GL_FOG_END, GL_FOG_COLOR)
    from OpenGL.GLU import gluPerspective

    pygame.init()
    pygame.display.set_caption("Lego Birthday - hold the mouse to spin the camera")
    pygame.display.set_mode((1280, 800), DOUBLEBUF | OPENGL | RESIZABLE)
    scene = scene or Scene()

    glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING); glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL); glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glEnable(GL_NORMALIZE); glShadeModel(GL_SMOOTH)
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.85, 0.85, 0.85, 1.0))
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.5, 0.5, 0.52, 1.0))
    glClearColor(*BG, 1)
    glEnable(GL_FOG); glFogi(GL_FOG_MODE, GL_LINEAR)
    glFogf(GL_FOG_START, 300.0); glFogf(GL_FOG_END, 680.0); glFogfv(GL_FOG_COLOR, (*BG, 1.0))
    glEnableClientState(GL_VERTEX_ARRAY); glEnableClientState(GL_NORMAL_ARRAY)

    t, yaw, zoom, held = 0.0, 0.0, 1.0, False
    clock = pygame.time.Clock()
    while True:
        dt = clock.tick(60) / 1000.0
        for e in pygame.event.get():
            if e.type == QUIT:
                return
            if e.type == KEYDOWN:
                if e.key == K_ESCAPE:
                    return
                if e.key in (K_r, K_SPACE):
                    t = 0.0
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                held = True; pygame.mouse.get_rel()
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                held = False
            elif e.type == pygame.MOUSEMOTION and held:
                yaw += e.rel[0] * 0.5
            elif e.type == pygame.MOUSEWHEEL:
                zoom = clamp(zoom * (0.92 ** e.y), 0.4, 2.5)
        t += dt
        if t > getattr(scene, 'T_END', T_END):
            t = 0.0
        if held:
            yaw += 90.0 * dt
        else:
            yaw += (round(yaw / 360.0) * 360.0 - yaw) * min(1.0, dt * 2.5)

        w, h = pygame.display.get_window_size()
        asp = w / max(h, 1)
        fovy = math.degrees(2 * math.atan(math.tan(math.radians(17.5)) * max(1.0, 1.35 / asp)))
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION); glLoadIdentity(); gluPerspective(fovy, asp, 1.0, 2000.0)
        glMatrixMode(GL_MODELVIEW); glLoadIdentity()
        glLightfv(GL_LIGHT0, GL_POSITION, (0.4, 0.8, 1.0, 0.0))
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        d, pitch, tgt = scene.camera(t)
        glTranslatef(0, 0, -d * zoom); glRotatef(pitch, 1, 0, 0); glRotatef(yaw, 0, 1, 0)
        glTranslatef(-tgt[0], -tgt[1], -tgt[2])

        for part, M, mode in scene.frame(t):
            glPushMatrix()
            glMultMatrixf(np.ascontiguousarray(M.T, dtype=np.float32))
            glVertexPointer(3, GL_FLOAT, 0, part.V)
            glNormalPointer(GL_FLOAT, 0, part.N)
            if mode == 0:
                glEnableClientState(GL_COLOR_ARRAY); glColorPointer(3, GL_FLOAT, 0, part.C)
            elif mode == 1:
                glDisable(GL_LIGHTING)
                glEnableClientState(GL_COLOR_ARRAY); glColorPointer(3, GL_FLOAT, 0, part.C)
            elif mode == 2:
                glDisable(GL_LIGHTING); glDisableClientState(GL_COLOR_ARRAY)
                glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE); glDepthMask(GL_FALSE)
                glColor4f(1.0, 0.62, 0.2, 0.2)
            else:                                   # soft contact shadow
                glDisable(GL_LIGHTING); glDisableClientState(GL_COLOR_ARRAY)
                glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA); glDepthMask(GL_FALSE)
                glColor4f(0.32, 0.26, 0.42, part.alpha)
            glDrawArrays(GL_TRIANGLES, 0, part.n)
            if mode:
                glEnable(GL_LIGHTING); glDisable(GL_BLEND); glDepthMask(GL_TRUE)
            glPopMatrix()
        pygame.display.flip()


if __name__ == "__main__":
    run()
