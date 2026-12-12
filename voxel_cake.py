#!/usr/bin/env python3
"""
Voxel Birthday Cake  (Python + pygame + PyOpenGL)

    pip install pygame PyOpenGL numpy
    python voxel_cake.py

Controls
    Hold left mouse button  -> the cake spins; drag to steer it
    Mouse wheel             -> zoom
    R                       -> reset view
    Esc                     -> quit
"""
import math
import random
import numpy as np

# ----------------------------------------------------------------- settings
N, HZ = 80, 84          # voxel grid: x, y, z (z is "up")
CX = CY = 40            # cake centre
R = 30                  # cake body radius

PALETTE = {
    1: (122, 163, 226),  # blue
    2: (246, 240, 228),  # cream
    3: (255, 208, 84),   # flame
    4: (104, 144, 214),  # bow blue
    5: (228, 196, 160),  # stick
}

# ------------------------------------------------------------ 5x7(+) font
def _g(*rows):
    rows = list(rows)
    while len(rows) < 9:
        rows.append("." * len(rows[0]))
    return rows

FONT = {
    "H": _g("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": _g("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "a": _g("....", "....", ".##.", "...#", ".###", "#..#", ".###"),
    "p": _g("....", "....", "###.", "#..#", "#..#", "#..#", "###.", "#...", "#..."),
    "y": _g("....", "....", "#..#", "#..#", "#..#", ".###", "...#", "#..#", ".##."),
    "i": _g("#", ".", "#", "#", "#", "#", "#"),
    "r": _g("....", "....", "#.##", "##..", "#...", "#...", "#..."),
    "t": _g(".#..", ".#..", "###.", ".#..", ".#..", ".#.#", "..#."),
    "h": _g("#...", "#...", "#...", "###.", "#..#", "#..#", "#..#"),
    "d": _g("...#", "...#", ".###", "#..#", "#..#", "#..#", ".###"),
}

def compose(word):
    rows = [""] * 9
    for i, ch in enumerate(word):
        for r in range(9):
            rows[r] += FONT[ch][r] + ("." if i < len(word) - 1 else "")
    return rows

HEART7 = [".##.##.", "#######", "#######", ".#####.", "..###..", "...#..."]
HEART5 = [".#.#.", "#####", ".###.", "..#.."]

# ----------------------------------------------------------- grid helpers
X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
RAD = np.hypot(X - CX, Y - CY)
ANG = np.arctan2(Y - CY, X - CX)


def put(g, x, y, z, c):
    if 0 <= x < N and 0 <= y < N and 0 <= z < HZ:
        g[x, y, z] = c


def box(g, x0, x1, y0, y1, z0, z1, c):
    g[max(x0, 0):x1 + 1, max(y0, 0):y1 + 1, max(z0, 0):z1 + 1] = c


def disc(g, z0, z1, r, c):
    m = RAD <= r
    for z in range(z0, z1 + 1):
        g[m, z] = c


def paste_xz(g, pat, x0, y, ztop, c, depth=2):
    for r, row in enumerate(pat):
        for u, ch in enumerate(row):
            if ch == "#":
                for d in range(depth):
                    put(g, x0 + u, y + d, ztop - r, c)


def paint_front(g, pat, x0, ztop, c):
    """Paint a pixel pattern onto the curved front of the cake."""
    for r, row in enumerate(pat):
        for u, ch in enumerate(row):
            if ch != "#":
                continue
            x = x0 + u
            dx = x - CX
            if abs(dx) >= R:
                continue
            yi = int(round(CY - math.sqrt(R * R - dx * dx)))
            for yy in (yi, yi - 1):
                put(g, x, yy, ztop - r, c)


def loop(g, x0, x1, y0, y1, z0, z1, hole, c, trim=3):
    """A ribbon loop: rounded box with a window through the y axis."""
    box(g, x0, x1, y0, y1, z0, z1, c)
    for dx in range(trim):
        for dz in range(trim):
            if dx + dz <= trim - 1:
                for (xx, zz) in ((x0 + dx, z0 + dz), (x1 - dx, z0 + dz),
                                 (x0 + dx, z1 - dz), (x1 - dx, z1 - dz)):
                    g[xx, y0:y1 + 1, zz] = 0
    hx0, hx1, hz0, hz1 = hole
    g[hx0:hx1 + 1, y0:y1 + 1, hz0:hz1 + 1] = 0


def loop_side(g, y0, y1, x0, x1, z0, z1, hole, c, trim=2):
    """Same as loop() but facing sideways (window through x axis)."""
    box(g, x0, x1, y0, y1, z0, z1, c)
    for dy in range(trim):
        for dz in range(trim):
            if dy + dz <= trim - 1:
                for (yy, zz) in ((y0 + dy, z0 + dz), (y1 - dy, z0 + dz),
                                 (y0 + dy, z1 - dz), (y1 - dy, z1 - dz)):
                    g[x0:x1 + 1, yy, zz] = 0
    hy0, hy1, hz0, hz1 = hole
    g[x0:x1 + 1, hy0:hy1 + 1, hz0:hz1 + 1] = 0


# --------------------------------------------------------------- the cake
def build_voxels():
    g = np.zeros((N, N, HZ), dtype=np.uint8)
    rng = random.Random(7)
    BLUE, CREAM, FLAME, BOW, STICK = 1, 2, 3, 4, 5
    TOP = 41  # top surface of the frosting

    # --- plate
    disc(g, 0, 1, R + 8, CREAM)
    disc(g, 2, 2, R + 6, CREAM)
    ring = (RAD > R + 5) & (RAD <= R + 8)
    stripe = (np.floor(ANG / (2 * np.pi / 28)).astype(int) % 2) == 0
    for z in (0, 1):
        g[ring & stripe, z] = BLUE
    for k in range(18):
        a = 2 * math.pi * k / 18
        x = CX + int(round((R + 4) * math.cos(a)))
        y = CY + int(round((R + 4) * math.sin(a)))
        box(g, x - 1, x + 1, y - 1, y + 1, 3, 5, BLUE if k % 2 == 0 else CREAM)
        if k % 2:
            box(g, x, x, y, y, 6, 6, CREAM)

    # --- body
    disc(g, 3, 4, R + 1, CREAM)
    disc(g, 5, 6, R + 2, BLUE)
    disc(g, 7, 37, R, BLUE)
    # --- frosting + drips
    disc(g, 38, 40, R + 1, CREAM)
    disc(g, TOP, TOP, R - 1, CREAM)
    NB = 44
    lens = [rng.choice([1, 2, 3, 4, 5, 7]) for _ in range(NB)]
    shell = (RAD <= R + 1.6) & (RAD > R - 1)
    bucket = ((ANG + np.pi) / (2 * np.pi) * NB).astype(int) % NB
    for b in range(NB):
        m = shell & (bucket == b)
        for z in range(40 - lens[b], 40):
            g[m, z] = CREAM

    # --- text on the front
    paint_front(g, compose("Happy"), CX - 13, 31, CREAM)
    paint_front(g, compose("Birthday"), CX - 19, 21, CREAM)
    paint_front(g, HEART5, CX - 13 - 8, 29, CREAM)
    paint_front(g, HEART5, CX + 13 + 4, 29, CREAM)

    # --- cream clumps on top
    for _ in range(28):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(R - 9, R - 1)
        x, y = CX + int(r * math.cos(a)), CY + int(r * math.sin(a))
        s = rng.choice([1, 2])
        box(g, x, x + s, y, y + s, TOP + 1, TOP + s, rng.choice([BLUE, CREAM]))

    def pile(x, y):
        box(g, x, x + 4, y, y + 4, TOP + 1, TOP + 2, CREAM)
        box(g, x + 1, x + 3, y + 1, y + 3, TOP + 3, TOP + 3, CREAM)
        box(g, x + 2, x + 2, y + 2, y + 2, TOP + 4, TOP + 4, CREAM)

    pile(CX - 2, CY - 12)     # front centre
    pile(CX - 25, CY + 2)
    pile(CX + 21, CY + 2)

    # --- hearts on sticks
    for hx in (13, 67):
        box(g, hx, hx, 40, 40, TOP + 1, TOP + 8, STICK)
        paste_xz(g, HEART7, hx - 3, 40, TOP + 15, BOW, depth=2)

    # --- big bow on top
    loop(g, 21, 37, 33, 45, 42, 55, (26, 32, 46, 51), BOW)
    loop(g, 43, 59, 33, 45, 42, 55, (48, 54, 46, 51), BOW)
    box(g, 37, 43, 34, 43, 43, 51, BOW)
    # ribbon tails running down over the front edge
    for sgn in (-1, 1):
        for (dx, dy) in ((0.75, -1.0), (1.2, -0.55)):
            dx *= sgn
            n = math.hypot(dx, dy)
            dx, dy = dx / n, dy / n
            px, py = CX + sgn * 3.0, CY - 5.0
            t = 0.0
            while t < 60:
                px += dx * 0.5
                py += dy * 0.5
                t += 0.5
                r = math.hypot(px - CX, py - CY)
                if r > R - 0.5:
                    k = (R + 1.5) / r
                    ex, ey = CX + (px - CX) * k, CY + (py - CY) * k
                    for z in range(TOP - 9, TOP + 2):
                        box(g, int(ex) - 1, int(ex) + 1, int(ey) - 1, int(ey) + 1, z, z, BOW)
                    break
                box(g, int(px) - 1, int(px) + 1, int(py) - 1, int(py) + 1, TOP + 1, TOP + 1, BOW)

    # --- candles
    def candle(x, y, h):
        for z in range(TOP + 1, TOP + 1 + h):
            for dx in range(3):
                for dy in range(3):
                    put(g, x + dx, y + dy, z, BLUE if ((z + dx + dy) // 2) % 2 == 0 else CREAM)
        top = TOP + 1 + h
        put(g, x + 1, y + 1, top, CREAM)
        box(g, x, x + 2, y, y + 2, top + 1, top + 1, FLAME)
        box(g, x, x + 2, y + 1, y + 1, top + 2, top + 2, FLAME)
        box(g, x + 1, x + 1, y, y + 2, top + 2, top + 2, FLAME)
        put(g, x + 1, y + 1, top + 3, FLAME)

    candle(39, 45, 27)
    candle(28, 46, 21)
    candle(50, 46, 21)

    # --- bow at the bottom front
    loop(g, 27, 37, 7, 13, 7, 17, (30, 34, 10, 14), BOW, trim=2)
    loop(g, 43, 53, 7, 13, 7, 17, (46, 50, 10, 14), BOW, trim=2)
    box(g, 37, 43, 6, 12, 9, 15, BOW)

    # --- bows on the sides
    for side in (-1, 1):
        xa = CX + side * (R - 1)
        x0, x1 = (xa - 4, xa + 1) if side < 0 else (xa - 1, xa + 4)
        loop_side(g, 27, 38, x0, x1, 15, 26, (30, 35, 18, 23), BOW)
        loop_side(g, 42, 53, x0, x1, 15, 26, (45, 50, 18, 23), BOW)
        box(g, x0, x1, 37, 43, 18, 23, BOW)

    return g


# ----------------------------------------------------------- mesh builder
def build_mesh(g):
    """Return (vertices, normals, colours) float32 arrays of triangles (only exposed faces)."""
    rng = np.random.default_rng(3)
    solid = g > 0
    PAD = 2
    P = np.pad(solid, PAD)
    pal = np.zeros((8, 3), dtype=np.float32)
    for k, v in PALETTE.items():
        pal[k] = np.array(v, dtype=np.float32) / 255.0

    s = 0.5 - 0.025
    V, Nn, C = [], [], []
    for axis in range(3):
        for sign in (1, -1):
            d = np.zeros(3, dtype=int)
            d[axis] = sign
            nb = P[PAD + d[0]:PAD + d[0] + N,
                   PAD + d[1]:PAD + d[1] + N,
                   PAD + d[2]:PAD + d[2] + HZ]
            idx = np.argwhere(solid & ~nb)
            if len(idx) == 0:
                continue
            t1 = np.zeros(3, dtype=int); t1[(axis + 1) % 3] = 1
            t2 = np.zeros(3, dtype=int); t2[(axis + 2) % 3] = 1

            # cheap ambient occlusion from the 8 cells around the outside cell
            ring = np.zeros(len(idx))
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    if a == 0 and b == 0:
                        continue
                    o = d + a * t1 + b * t2 + PAD
                    ring += P[idx[:, 0] + o[0], idx[:, 1] + o[1], idx[:, 2] + o[2]]
            ao = 1.0 - 0.04 * ring
            jitter = 1.0 + rng.uniform(-0.02, 0.02, len(idx))
            col = pal[g[idx[:, 0], idx[:, 1], idx[:, 2]]] * (ao * jitter)[:, None]

            ctr = idx.astype(np.float32)
            corners = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
            quad = [ctr + s * (d + a * t1 + b * t2) for (a, b) in corners]
            order = (0, 1, 2, 0, 2, 3)
            fv = np.stack([quad[k] for k in order], axis=1)           # (M, 6, 3)
            V.append(fv.reshape(-1, 3))
            Nn.append(np.tile(d.astype(np.float32), (len(idx) * 6, 1)))
            C.append(np.repeat(col, 6, axis=0))
    V = np.concatenate(V).astype(np.float32)
    Nn = np.concatenate(Nn).astype(np.float32)
    C = np.concatenate(C).astype(np.float32)
    # grid (x, y, z-up)  ->  GL (x, y-up, -depth)
    conv = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    return V @ conv.T, Nn @ conv.T, C


# ------------------------------------------------------------------ viewer
def run():
    import pygame
    from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE, QUIT, KEYDOWN, K_ESCAPE, K_r
    from OpenGL.GL import (
        glEnable, GL_DEPTH_TEST, GL_LIGHTING, GL_LIGHT0, GL_COLOR_MATERIAL,
        glColorMaterial, GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, GL_NORMALIZE,
        glLightfv, GL_POSITION, GL_DIFFUSE, glLightModelfv, GL_LIGHT_MODEL_AMBIENT,
        glClearColor, glClear, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
        glMatrixMode, GL_PROJECTION, GL_MODELVIEW, glLoadIdentity, glViewport,
        glTranslatef, glRotatef, glEnableClientState, GL_VERTEX_ARRAY,
        GL_NORMAL_ARRAY, GL_COLOR_ARRAY, glVertexPointer, glNormalPointer,
        glColorPointer, GL_FLOAT, glDrawArrays, GL_TRIANGLES, glShadeModel, GL_FLAT)
    from OpenGL.GLU import gluPerspective

    grid = build_voxels()
    V, Nn, C = build_mesh(grid)
    nverts = len(V)

    occ = np.argwhere(grid > 0)
    lo, hi = occ.min(0), occ.max(0)
    mid = (lo + hi) / 2.0
    centre = (mid[0], mid[2], -mid[1])          # grid -> GL

    pygame.init()
    pygame.display.set_caption("Voxel Cake - hold the mouse to spin")
    pygame.display.set_mode((900, 900), DOUBLEBUF | OPENGL | RESIZABLE)

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
    glEnable(GL_NORMALIZE)
    glShadeModel(GL_FLAT)
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.85, 0.85, 0.85, 1.0))
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (0.5, 0.5, 0.55, 1.0))
    glClearColor(0, 0, 0, 1)
    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_NORMAL_ARRAY)
    glEnableClientState(GL_COLOR_ARRAY)
    glVertexPointer(3, GL_FLOAT, 0, V)
    glNormalPointer(GL_FLOAT, 0, Nn)
    glColorPointer(3, GL_FLOAT, 0, C)

    yaw, pitch, dist = 0.0, 18.0, 185.0
    held = False
    clock = pygame.time.Clock()

    while True:
        dt = clock.tick(60) / 1000.0
        for e in pygame.event.get():
            if e.type == QUIT:
                return
            if e.type == KEYDOWN:
                if e.key == K_ESCAPE:
                    return
                if e.key == K_r:
                    yaw, pitch, dist = 0.0, 18.0, 185.0
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                held = True
                pygame.mouse.get_rel()
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                held = False
            elif e.type == pygame.MOUSEMOTION and held:
                dx, dy = e.rel
                yaw += dx * 0.5
                pitch = max(-15.0, min(85.0, pitch + dy * 0.4))
            elif e.type == pygame.MOUSEWHEEL:
                dist = max(80.0, min(400.0, dist * (0.92 ** e.y)))

        if held:                      # spin while the mouse is held down
            yaw += 120.0 * dt

        w, h = pygame.display.get_window_size()
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(35, w / max(h, 1), 1.0, 1000.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glLightfv(GL_LIGHT0, GL_POSITION, (0.4, 0.8, 1.0, 0.0))
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glTranslatef(0, 0, -dist)
        glRotatef(pitch, 1, 0, 0)
        glRotatef(yaw, 0, 1, 0)
        glTranslatef(-centre[0], -centre[1], -centre[2])
        glDrawArrays(GL_TRIANGLES, 0, nverts)
        pygame.display.flip()


if __name__ == "__main__":
    run()
