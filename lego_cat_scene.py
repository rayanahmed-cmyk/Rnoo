#!/usr/bin/env python3
"""
Lego birthday scene with the kitten  (Python + pygame + PyOpenGL)
Keep this file next to lego_scene.py and voxel_cake.py.

    pip install pygame PyOpenGL numpy
    python lego_cat_scene.py

The kitten walks in on its hind legs carrying the blue Lego cake, sets it on the
white table, the candles light up, then it turns to the camera and shows a rose.

Controls: hold left mouse = spin camera, wheel = zoom, Space/R = replay, Esc = quit
"""
import math
import numpy as np

import lego_scene as L
from lego_scene import (PAL, Part, make_mesh, T, S, Rx, Ry, Rz, clamp, sstep, TABLE_Y,
                        build_table, build_bouquet, build_rose, build_shadow, build_cake_parts)

# ---------------------------------------------------------------- cat colours
PAL.update({
    50: (232, 158, 82),   # orange fur
    51: (243, 190, 118),  # light fur / cheeks
    52: (196, 112, 46),   # darker stripes
    53: (250, 243, 233),  # white muzzle / belly
    54: (236, 150, 150),  # nose
    55: (20, 15, 18),     # eyes
    56: (255, 255, 255),  # eye highlight
    57: (242, 172, 168),  # inner ear
    58: (252, 250, 248),  # whiskers
    59: (170, 92, 96),    # mouth
    60: (250, 238, 222),  # paws
    61: (251, 248, 244),  # white kitten fur
    62: (142, 142, 150),  # grey cap
    63: (226, 222, 224),  # white kitten shade
})
COL_ORANGE = dict(fur=50, fur2=51, stripe=52, paw=60)
COL_WHITE = dict(fur=61, fur2=61, stripe=63, paw=61)
FUR, FUR2, STRIPE, WHITE, NOSE, EYE, GLINT, EARIN, WHISK, MOUTH, PAWC = 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60


def _grid(shape):
    g = np.zeros(shape, dtype=np.uint8)
    X, Y, Z = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    return g, X, Y, Z


def _sup(X, Y, Z, c, r, p):
    return (np.abs((X - c[0]) / r[0]) ** p + np.abs((Y - c[1]) / r[1]) ** p + np.abs((Z - c[2]) / r[2]) ** p) <= 1.0


def _front_y(g, x, z):
    if not (0 <= x < g.shape[0] and 0 <= z < g.shape[2]):
        return None
    ys = np.where(g[x, :, z] > 0)[0]
    return int(ys.min()) if len(ys) else None


def _face(g, x, z, c, layers=2, only_fur=True):
    y = _front_y(g, x, z)
    if y is None:
        return
    for k in range(layers):
        if g[x, y + k, z] > 0:
            g[x, y + k, z] = c


# -------------------------------------------------------------------- cat parts
def build_cat_head(col=COL_ORANGE, white=False):
    FUR, FUR2, STRIPE = col['fur'], col['fur2'], col['stripe']
    g, X, Y, Z = _grid((40, 36, 44))
    cx, cy, cz = 19.5, 17.5, 15.5
    g[_sup(X, Y, Z, (cx, cy, cz), (17.5, 15.0, 14.5), 2.6)] = FUR
    for sx in (-1, 1):                                       # fluffy cheeks
        g[_sup(X, Y, Z, (cx + sx * 12, cy - 4, 9), (4.5, 4, 3.5), 2.2) & (g == 0)] = FUR2
    for sx in (-6, 0, 6):                                    # forehead stripes
        for z in range(21 if sx else 20, 29 if sx == 0 else 27):
            _face(g, int(cx + sx), z, STRIPE, 2)
    for sx in (-10, 10):
        for z in range(22, 26):
            _face(g, int(cx + sx), z, STRIPE, 2)
    for x in range(40):                                      # white muzzle
        for z in range(44):
            if ((x - cx) / 8.5) ** 2 + ((z - 9) / 4.8) ** 2 <= 1.0:
                _face(g, x, z, WHITE, 3)
    for sx in (-1, 1):                                       # big eyes
        ex = int(round(cx + sx * 7.5)); ez = 15
        for dx in range(-5, 6):
            for dz in range(-6, 7):
                if (dx / 4.3) ** 2 + (dz / 5.4) ** 2 <= 1.0:
                    _face(g, ex + dx, ez + dz, EYE, 3)
        _face(g, ex + 1, ez + 3, GLINT, 1); _face(g, ex + 2, ez + 3, GLINT, 1)
        _face(g, ex + 1, ez + 2, GLINT, 1); _face(g, ex + 2, ez + 2, GLINT, 1)
        _face(g, ex - 2, ez - 3, GLINT, 1)
    for (x, z) in ((18, 11), (19, 11), (20, 11), (21, 11), (19, 10), (20, 10)):      # nose
        y = _front_y(g, x, z)
        if y is not None:
            g[x, y - 1, z] = NOSE; g[x, y, z] = NOSE
    for (x, z) in ((19, 8), (20, 8), (18, 7), (17, 7), (21, 7), (22, 7)):             # mouth
        _face(g, x, z, MOUTH, 1)
    for sx in (-1, 1):                                       # whiskers
        for (z0, dz) in ((10, 1), (8, -1)):
            for i in range(7):
                x = int(cx + sx * (9 + i)); z = z0 + (i // 3) * dz
                y = _front_y(g, x, z)
                if y is not None and y > 0:
                    g[x, y - 1, z] = WHISK
    for sx in (-1, 1):                                       # ears
        for k in range(13):
            hw = int(round(5.8 * (1 - k / 13.0)))
            xc = cx + sx * (11 + 0.32 * k)
            dy = int(round(3.2 * (1 - k / 16.0)))
            for x in range(int(xc - hw), int(xc + hw) + 1):
                for y in range(int(cy - dy), int(cy + dy) + 1):
                    z = 25 + k
                    if 0 <= z < 44:
                        g[x, y, z] = EARIN if (y <= cy - 1 and abs(x - xc) <= max(hw - 1.6, 0)) else FUR
    if white:                                                # grey cap + ears like the video kitten
        g[(g == FUR) & (Z >= 20)] = 62
    return make_mesh(g, (cx, cy, 1.0), 31)


def build_cat_torso(col=COL_ORANGE):
    FUR, STRIPE = col['fur'], col['stripe']
    g, X, Y, Z = _grid((30, 24, 44))
    cx, cy = 14.5, 11.5
    g[_sup(X, Y, Z, (cx, cy, 21.5), (12.5, 10.0, 21.5), 2.4)] = FUR
    for z in range(44):                                      # tabby bands
        if z % 9 in (0, 1) and 6 < z < 40:
            for x in range(30):
                for y in range(24):
                    if g[x, y, z] and (abs(x - cx) > 7 or y > cy):
                        g[x, y, z] = STRIPE
    for x in range(30):                                      # white belly
        for z in range(44):
            if ((x - cx) / 7.2) ** 2 + ((z - 23) / 18.5) ** 2 <= 1.0:
                _face(g, x, z, WHITE, 3)
    return make_mesh(g, (cx, cy, 0.0), 32)


def build_cat_arm(col=COL_ORANGE):
    FUR, STRIPE, PAWC = col['fur'], col['stripe'], col['paw']
    g, X, Y, Z = _grid((10, 10, 44))
    g[_sup(X, Y, Z, (4.5, 4.5, 21.5), (4.2, 4.2, 22.0), 2.6)] = FUR
    for z in range(8, 36):
        if z % 10 in (0, 1):
            g[:, :, z][g[:, :, z] > 0] = STRIPE
    g[:, :, 0:8][g[:, :, 0:8] > 0] = PAWC
    return make_mesh(g, (4.5, 4.5, 43.5), 33)


def build_cat_leg(col=COL_ORANGE):
    FUR, PAWC = col['fur'], col['paw']
    g, X, Y, Z = _grid((12, 16, 15))
    g[_sup(X, Y, Z, (5.5, 9.5, 10.0), (4.5, 5.0, 5.0), 2.4)] = FUR
    g[_sup(X, Y, Z, (5.5, 7.5, 3.0), (4.7, 7.0, 3.5), 2.4)] = PAWC
    return make_mesh(g, (5.5, 9.5, 14.5), 34)


def build_cat_tail(col=COL_ORANGE):
    FUR, STRIPE = col['fur'], col['stripe']
    g, X, Y, Z = _grid((14, 20, 46))
    for t in np.linspace(0, 1, 90):
        c = (7.0, 3.0 + 9.0 * math.sin(t * math.pi * 0.55), 2.0 + 41.0 * t)
        r = 3.3 - 0.8 * t
        m = ((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) <= r * r
        g[m] = STRIPE if (int(t * 10) % 2 == 1 and t > 0.25) else FUR
    return make_mesh(g, (7.0, 3.0, 2.0), 35)

def build_hat(c1, c2):
    """Striped party hat with a yellow pom-pom."""
    g, X, Y, Z = _grid((20, 20, 30))
    dx, dy = X - 9.5, Y - 9.5
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    for z in range(0, 25):
        rad = 8.4 * (1 - z / 26.0)
        band = np.floor(z / 3.4 + ang / (2 * np.pi) * 4).astype(int) % 2
        m = r[:, :, z] <= rad
        g[:, :, z][m & (band[:, :, z] == 0)] = c1
        g[:, :, z][m & (band[:, :, z] == 1)] = c2
    g[((X - 9.5) ** 2 + (Y - 9.5) ** 2 + (Z - 26) ** 2) <= 2.7 ** 2] = 3
    return make_mesh(g, (9.5, 9.5, -0.5), 36)


class Kit:
    """All meshes of one kitten."""
    def __init__(self, col, white, hat_cols):
        self.head, self.torso = build_cat_head(col, white), build_cat_torso(col)
        self.arm, self.leg, self.tail = build_cat_arm(col), build_cat_leg(col), build_cat_tail(col)
        self.hat = build_hat(*hat_cols)


L_ARM, Y_S, Z_S = 26.4, 30.0, 0.5            # arm length, shoulder height / forward offset
PHI_CARRY = 100.0
PHI_PLACE = math.degrees(math.acos((Y_S - (TABLE_Y - 1.2)) / L_ARM))
PHI_HANG = 8.0
CAT_X = -(Z_S + L_ARM * math.sin(math.radians(PHI_PLACE)) + 17.0)
X0, T_WALK = -300.0, 6.0
FLAME_T = (8.7, 9.1, 9.5)
T_ROSE = 11.4
T_DANCE = 16.6                                # dance starts
SPOT_A, SPOT_B = (-24.0, 48.0), (24.0, 48.0)
SC = 0.6                                       # voxel size of the cat meshes
BEAT = 0.5                                     # seconds per beat (120 bpm)


def lerp(a, b, w):
    return a + (b - a) * w


def dance_params(td):
    """The video's dance: arms out + bouncing side-to-side stomp, then paws hugged to the chest."""
    b = td / BEAT
    c = b % 8.0
    w = sstep(5.7, 6.1, c) - sstep(7.7, 8.0, c)               # 1 = paws-to-chest part
    sw = math.sin(2 * math.pi * td / (2 * BEAT))               # left/right sway (1 Hz)
    bn = abs(math.sin(2 * math.pi * td / (2 * BEAT)))           # bounce (2 Hz)
    flap = math.sin(2 * math.pi * td / BEAT + 1.0)
    p = {}
    p['x'] = lerp(1.3 * sw, 0.4 * sw, w)
    p['y'] = lerp(1.5 * bn, 0.5 * bn, w)
    p['yaw'] = lerp(9 * math.sin(2 * math.pi * td / (2 * BEAT) + math.pi / 2), 0, w)
    p['abd'] = lerp(68 + 10 * flap, -18, w)                    # arms out -> in
    p['fwd'] = lerp(15 + 8 * flap, 75, w)
    p['sy'] = lerp(1.0, 0.65, w)
    p['legabd'] = lerp(16, 3, w)
    p['liftL'] = lerp(25 * max(0.0, sw), 0, w)
    p['liftR'] = lerp(25 * max(0.0, -sw), 0, w)
    p['hroll'] = lerp(9 * sw, 4 * sw, w)
    p['hnod'] = 4 * math.sin(4 * math.pi * td / (2 * BEAT))
    p['hyaw'] = 6 * sw
    p['tail'] = 20 * sw
    return p


IDLE = dict(x=0.0, y=0.0, yaw=0.0, abd=8.0, fwd=0.0, sy=1.0, legabd=0.0, liftL=0.0, liftR=0.0,
            hroll=0.0, hnod=0.0, hyaw=0.0, tail=0.0)


class CatScene:
    T_END = 29.0

    def __init__(self):
        self.table, self.bouquet = build_table(), build_bouquet()
        self.shadows = [build_shadow(a) for a in (0.05, 0.05, 0.05, 0.06)]
        self.cshadows = [build_shadow(a) for a in (0.07, 0.07, 0.08)]
        self.cake, self.flames = build_cake_parts()
        self.rose = build_rose()
        self.A = Kit(COL_ORANGE, False, (1, 2))            # blue + cream hat
        self.B = Kit(COL_WHITE, True, (54, 2))             # pink + cream hat

    def camera(self, t):
        d = 270 - 40 * sstep(3, 9, t) - 50 * sstep(11.4, 14.8, t) + 55 * sstep(14.5, 16.5, t)
        pitch = 14 - 6 * sstep(11.4, 14.8, t) + 2 * sstep(14.5, 16.5, t)
        k = sstep(14.5, 16.5, t)
        tx = -8.0 * sstep(10, 14, t) * (1 - k)
        return d, pitch, (tx, 32 + 6 * sstep(11.4, 14.8, t) * (1 - k), 20.0 * k)

    # ---- one kitten -----------------------------------------------------
    def emit(self, out, kit, x, z, yaw, bob, h, legs, arms, tail, extra_y=0.0):
        """h = (yaw, pitch, roll) of head; legs = (rotL, rotR) 4x4; arms = (rotL, rotR) 4x4; tail=(sway)."""
        R = T(x, bob + extra_y, z) @ Ry(yaw)
        for k, sh in enumerate(self.cshadows):
            out.append((sh, T(x, 0.06 + 0.02 * k, z) @ S(14 - 3 * k, 1, 10 - 2 * k), 3))
        out.append((kit.torso, R @ T(0, 8.5, 0) @ S(SC), 0))
        Mh = R @ T(0, 31.5, 1.0) @ Ry(h[0]) @ Rx(h[1]) @ Rz(h[2])
        out.append((kit.head, Mh @ S(SC), 0))
        out.append((kit.hat, Mh @ T(0, 16.4, -0.4) @ Rz(7) @ S(0.5), 0))
        out.append((kit.leg, R @ T(-4.2, 9.2, -0.5) @ legs[0] @ S(SC), 0))
        out.append((kit.leg, R @ T(4.2, 9.2, -0.5) @ legs[1] @ S(SC), 0))
        out.append((kit.tail, R @ T(0, 12, -5.2) @ Rz(tail) @ Rx(-8) @ S(SC), 0))
        out.append((kit.arm, R @ T(-7.2, Y_S, Z_S) @ arms[0] @ S(SC), 0))
        out.append((kit.arm, R @ T(7.2, Y_S, Z_S) @ arms[1] @ S(SC), 0))
        return R

    @staticmethod
    def dance_mats(p):
        legs = (Rz(-p['legabd']) @ Rx(-p['liftL']), Rz(p['legabd']) @ Rx(-p['liftR']))
        arms = (Rz(-p['abd']) @ Rx(-p['fwd']) @ S(1, p['sy'], 1), Rz(p['abd']) @ Rx(-p['fwd']) @ S(1, p['sy'], 1))
        return legs, arms

    def frame(self, t):
        out = [(self.table, np.eye(4), 0), (self.bouquet, T(-4, TABLE_Y, 27.5) @ Ry(12) @ S(0.5), 0)]
        for k, sh in enumerate(self.shadows):
            r = 62 - 8 * k
            out.append((sh, T(0, 0.05 + 0.02 * k, 0) @ S(r, 1, r * 0.85), 3))

        # ---------------- kitten A: path (walk in -> table -> dance spot)
        def posA(tt):
            u = clamp(tt / T_WALK); e = u * (2 - u)
            x = X0 + (CAT_X - X0) * e
            z = 0.0
            m = sstep(14.0, 16.0, tt)
            return x + (SPOT_A[0] - CAT_X) * m, z + SPOT_A[1] * m
        xA, zA = posA(t)
        xa2, za2 = posA(t + 0.05)
        speedA = math.hypot(xa2 - xA, za2 - zA) / 0.05
        ampA = clamp(speedA / 25.0)
        distA = 0.0
        for i in range(1, 61):                                      # distance walked so far (for the leg cycle)
            ta = t * i / 60.0
            p0, p1 = posA(ta - t / 60.0 if i > 1 else 0.0), posA(ta)
            distA += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        phaseA = math.pi * distA / 10.0
        bobA = ampA * 0.9 * abs(math.sin(phaseA))

        phi = PHI_CARRY + (PHI_PLACE - PHI_CARRY) * sstep(6.0, 6.9, t) + (PHI_HANG - PHI_PLACE) * sstep(7.3, 8.2, t)
        tip_y = Y_S - L_ARM * math.cos(math.radians(phi))
        tip_z = Z_S + L_ARM * math.sin(math.radians(phi))
        holding = t < 7.3
        cake_x = xA + tip_z + 17.0 if holding else 0.0
        base_y = tip_y + 1.2 + bobA if holding else TABLE_Y
        cake_M = T(cake_x, base_y, 0) @ S(0.5)
        out.append((self.cake, cake_M, 0))
        for k, (fp, pos) in enumerate(self.flames):
            uu = (t - FLAME_T[k]) / 0.4
            if uu <= 0:
                continue
            sc = uu * (1 + 0.45 * (1 - uu)) if uu < 1 else 1.0
            fl = 1 + 0.09 * math.sin(t * 19 + k * 2) + 0.05 * math.sin(t * 33 + k) if uu >= 1 else 1.0
            out.append((fp, cake_M @ T(*pos) @ S(sc, sc * fl, sc), 1))
            out.append((fp, cake_M @ T(*pos) @ T(0, 1.2, 0) @ S(sc * 1.9, sc * 1.9 * fl, sc * 1.9), 2))

        turn = sstep(9.8, 10.9, t)
        yawA = 90.0 * (1 - turn) + 24.0 * sstep(14.0, 14.5, t) * (1 - sstep(15.6, 16.3, t))
        head_yaw = -70.0 * (1 - sstep(6.3, 7.1, t)) * (1 - turn)
        nod = 10 * sstep(8.2, 8.7, t) * (1 - sstep(10.0, 10.5, t))
        swA = ampA * 28 * math.sin(phaseA) + 16 * math.sin(math.pi * clamp((t - 9.8) / 1.1))

        dw = sstep(T_DANCE - 0.3, T_DANCE + 0.3, t)
        td = max(0.0, t - T_DANCE)
        pd = dance_params(td)
        pA = {k: lerp(IDLE[k], pd[k], dw) for k in IDLE}
        dlegs, darms = self.dance_mats(pA)

        pr = sstep(T_ROSE, T_ROSE + 0.9, t) * (1 - sstep(13.6, 14.4, t))
        phi_r = PHI_HANG + 57.0 * pr if t >= T_ROSE else phi
        yaw_in = 10.0 * pr
        carry_or_idle_arms = (Rx(-phi), Ry(yaw_in) @ Rx(-phi_r))
        legsA = (Rx(swA), Rx(-swA))
        if dw > 0:
            legsA = (legsA[0] @ dlegs[0], legsA[1] @ dlegs[1])
        armsA = carry_or_idle_arms if t < T_DANCE - 0.3 else tuple(
            carry_or_idle_arms[i] if dw < 0.01 else lerp_mat(carry_or_idle_arms[i], darms[i], dw) for i in (0, 1))
        R = self.emit(out, self.A, xA + pA['x'], zA, yawA * (1 - dw) + pA['yaw'], bobA + pA['y'],
                      (head_yaw * (1 - dw) + pA['hyaw'], nod * (1 - dw) + pA['hnod'] + 1.2 * math.sin(t * 1.6), pA['hroll']),
                      legsA, armsA, 14 * math.sin(t * 3.1) * (1 - dw) + pA['tail'])
        if T_ROSE <= t < 14.5:
            pocket = np.array([0.0, 22.0, 0.0])
            tip = (T(7.2, Y_S, Z_S) @ Ry(yaw_in) @ Rx(-phi_r) @ np.array([0, -L_ARM, 0, 1.0]))[:3]
            pos = pocket + (tip - pocket) * sstep(0.0, 0.7, pr)
            ang = 70.0 * sstep(0.1, 1.0, pr) + 3 * math.sin(t * 2.3) * pr
            sr = 0.3 + 0.8 * sstep(0.0, 0.6, pr)
            out.append((self.rose, R @ T(*pos) @ Ry(yaw_in) @ Rx(ang) @ S(sr), 0))

        # ---------------- kitten B joins from the right for the dance
        if t >= 13.3:
            def posB(tt):
                m = sstep(13.4, 16.0, tt)
                return SPOT_B[0] + (230.0 - SPOT_B[0]) * (1 - m), SPOT_B[1]
            xB, zB = posB(t)
            speedB = abs(posB(t + 0.05)[0] - xB) / 0.05
            ampB = clamp(speedB / 25.0)
            phaseB = math.pi * (230.0 - xB) / 10.0
            bobB = ampB * 0.9 * abs(math.sin(phaseB))
            yawB = -90.0 * (1 - sstep(15.4, 16.2, t))
            pB = {k: lerp(IDLE[k], pd[k], dw) for k in IDLE}
            blegs, barms = self.dance_mats(pB)
            swB = ampB * 28 * math.sin(phaseB)
            legsB = (Rx(swB) @ blegs[0], Rx(-swB) @ blegs[1])
            self.emit(out, self.B, xB + pB['x'], zB, yawB + pB['yaw'], bobB + pB['y'],
                      (pB['hyaw'], pB['hnod'] + 1.2 * math.sin(t * 1.6 + 1), pB['hroll']),
                      legsB, barms, 14 * math.sin(t * 3.3) * (1 - dw) + pB['tail'])
        out.sort(key=lambda a: a[2])
        return out


def lerp_mat(a, b, w):
    """Blend two rotation matrices (fine for the small angle differences used here)."""
    m = a * (1 - w) + b * w
    for i in range(3):                                         # re-orthonormalise the columns of the 3x3 part
        pass
    u, _, vt = np.linalg.svd(m[:3, :3])
    r = np.eye(4); r[:3, :3] = u @ vt
    return r


if __name__ == "__main__":
    L.run(CatScene())
