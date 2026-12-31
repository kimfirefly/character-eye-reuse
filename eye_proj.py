"""eye_proj.py -- 颅球环带投影几何核心（纯标准库）。

坐标系：X 轴向右，Y 轴向下，Z 轴朝向观察者；颅球半径 R，球心在原点。
水平转角 theta（向右转为正）、俯仰角 phi（低头为正）、侧倾角 roll
（画面内顺时针为正，单位均为度）。

本模块只做几何，不依赖 Pillow / numpy，也不读写文件。
所有投影结果默认先做水平/俯仰旋转，侧倾在 (X, Y) 画面内最后旋转。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

# ---------------------------------------------------------------- 常量口径
R = 100.0                    # 颅球半径（几何单位）
Y0 = 22.0                    # 眼高线在球心下方的距离
FACE_ARC_DROP = 26.0         # 面中弧线下端相对眼高线的纵向距离（Y1 = Y0 + 26 = 48）
FRONT_EYE_WIDTH = 46.10      # 正面单眼眼框宽度 W近 = W0（由 master_eye 眼框点数给出）
EYE_X = 32.0                 # 单眼中心相对颅球中轴的水平距离（母版在 +X 侧）
EYE_CZ = 78.0                # 眼球旋转中心 C 的深度（头局部坐标）
IRIS_L = 14.0                # 虹膜中心到眼球旋转中心 C 的距离 L
IRIS_RADIUS = 11.0           # 虹膜半径（几何单位；独立投影平面上的圆半径）
OCCLUSION_MARGIN = 0.5        # 遮挡判定的深度余量：鼻体深度需比笔触深度大出这个量才算挡住

# 鼻梁轮廓： (纵向偏移 v, 鼻梁中脊相对球面的前突量 p, 鼻梁基座半宽 w)
# 只用于“鼻梁遮挡远眼内眼角”的几何占位，不参与眼睛笔触投影。
NOSE_LEVELS = (
    (-30.0, 6.5, 4.8),
    (-20.0, 9.0, 5.8),
    (-10.0, 11.5, 6.8),
    (0.0, 14.0, 8.0),
    (10.0, 17.5, 9.2),
    (20.0, 22.0, 10.5),
    (30.0, 27.0, 12.0),
    (38.0, 29.0, 13.0),
)


# ---------------------------------------------------------------- 基础工具
def _rad(deg: float) -> float:
    return deg * math.pi / 180.0


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _unit(v: Sequence[float]) -> tuple[float, float, float]:
    n = math.sqrt(sum(float(c) * float(c) for c in v))
    if n <= 1e-12:
        raise ValueError(
            "零向量无法归一化：N=(T-C)/||T-C|| 需要非零的注视方向"
        )
    return (v[0] / n, v[1] / n, v[2] / n)


def _sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


# ---------------------------------------------------------------- 旋转与投影
def rotate_screen(x: float, y: float, roll_deg: float) -> tuple[float, float]:
    """画面内绕原点旋转；roll 正值为顺时针（Y 向下坐标系）。"""
    if roll_deg == 0.0:
        return (x, y)
    r = _rad(roll_deg)
    c, s = math.cos(r), math.sin(r)
    return (x * c - y * s, x * s + y * c)


def rotate_3d(
    x: float, y: float, z: float, theta_deg: float, phi_deg: float, roll_deg: float = 0.0
) -> tuple[float, float, float]:
    """头局部三维点 -> 画面坐标（正交投影后的 X, Y, Z）。

    顺序：水平右转 theta -> 低头 phi -> 画面侧倾 roll（roll 只作用在画面 X/Y 上）。
    公式与规格说明 2.2 的环带投影完全一致：
        X = x cos(theta) + z sin(theta)
        Z1 = -x sin(theta) + z cos(theta)
        Y = y cos(phi) + Z1 sin(phi)
        Z = Z1 cos(phi) - y sin(phi)
    """
    th, ph = _rad(theta_deg), _rad(phi_deg)
    ct, st = math.cos(th), math.sin(th)
    cp, sp = math.cos(ph), math.sin(ph)
    x1 = x * ct + z * st
    y1 = y
    z1 = -x * st + z * ct
    x2 = x1
    y2 = y1 * cp + z1 * sp
    z2 = z1 * cp - y1 * sp
    x3, y3 = rotate_screen(x2, y2, roll_deg)
    return (x3, y3, z2)


def project_point(x: float, v: float, theta_deg: float, phi_deg: float) -> tuple[float, float, float]:
    """规格说明 2.2 的环带投影（未做 roll）。

    x : 正面笔触采样点相对颅球中轴的横坐标（头局部坐标，几何单位）
    v : 相对眼高线 Y0 的纵向偏移（向下为正）

    返回 (X, Y, Z)，满足 X^2 + Y^2 + Z^2 = R^2。
    """
    r0 = math.sqrt(max(R * R - Y0 * Y0, 0.0))
    lam = math.asin(_clamp(x / r0)) + _rad(theta_deg)
    y = Y0 + v
    if abs(y) > R:
        raise ValueError("v 超出颅球范围：|Y0 + v| > R")
    r = math.sqrt(max(R * R - y * y, 0.0))
    cl = math.cos(lam)
    ph = _rad(phi_deg)
    cp, sp = math.cos(ph), math.sin(ph)
    X = r * math.sin(lam)
    Y = y * cp + r * cl * sp
    Z = r * cl * cp - y * sp
    return (X, Y, Z)


def project_band(
    x: float, v: float, theta_deg: float, phi_deg: float, roll_deg: float = 0.0
) -> tuple[float, float, float]:
    """环带投影 + 画面侧倾。返回 (X_roll, Y_roll, Z)。"""
    X, Y, Z = project_point(x, v, theta_deg, phi_deg)
    Xr, Yr = rotate_screen(X, Y, roll_deg)
    return (Xr, Yr, Z)


def band_sample(
    points: Iterable[Sequence[float]],
    theta_deg: float,
    phi_deg: float,
    roll_deg: float = 0.0,
) -> list[tuple[float, float, float]]:
    """环带采样：对一串 (x, v) 采样点逐个做 lambda/phi 投影并加 roll。"""
    return [project_band(float(p[0]), float(p[1]), theta_deg, phi_deg, roll_deg) for p in points]


def depth_sort(items: Iterable[Sequence[object]], descending: bool = True) -> list[tuple[str, float]]:
    """遮挡排序辅助。items 为 (name, z) 或 (name, X, Y, Z)；返回 [(name, Z)]。

    Z 越大越靠近观察者（画面上越靠前）。descending=True 即由近到远。
    """
    pairs: list[tuple[str, float]] = []
    for it in items:
        if len(it) == 2:
            pairs.append((str(it[0]), float(it[1])))
        elif len(it) == 4:
            pairs.append((str(it[0]), float(it[3])))
        else:
            raise ValueError("depth_sort 条目需要 (name,z) 或 (name,x,y,z)")
    return sorted(pairs, key=lambda p: p[1], reverse=bool(descending))


def front_point_3d(x: float, v: float) -> tuple[float, float, float]:
    """正面笔触采样点对应的颅球表面三维点（头局部坐标）。"""
    r0 = math.sqrt(max(R * R - Y0 * Y0, 0.0))
    if abs(x) > r0:
        raise ValueError("x 超出眼高截面半径 r0")
    y = Y0 + v
    r = math.sqrt(max(R * R - y * y, 0.0))
    z = math.sqrt(max(r * r - x * x, 0.0))
    return (x, y, z)


# ---------------------------------------------------------------- 水平透视口径
def horizontal_metrics(
    theta_deg: float,
    w_near: float = FRONT_EYE_WIDTH,
    y0: float = Y0,
    face_arc_drop: float = FACE_ARC_DROP,
) -> dict[str, float]:
    """规格说明 2.1 的水平透视数值表。

    面中弧线取颅球在 x=0 的经线（v 从 -90 到 +90）。
    Xe：面中弧线与眼高线交点的横坐标 = r0 * sin(theta) = d。
    Xb：面中弧线下端（v = face_arc_drop）竖线的横坐标 = r1 * sin(theta)。
    ΔW = |Xb - Xe|，W远 = W0 - ΔW，W近 = W0，Sx = W远 / W近。

    重要口径：Sx 只是 2.1 的宏观水平压缩核对值。2.2 的环带投影已用
    lambda = asin(x/r0) + theta 把水平透视包含在球面投影里，渲染时
    不再乘 Sx，避免重复压缩。
    """
    th = _rad(theta_deg)
    st = math.sin(th)
    r0 = math.sqrt(max(R * R - y0 * y0, 0.0))
    d = r0 * st
    xe = d
    y1 = y0 + face_arc_drop
    r1 = math.sqrt(max(R * R - y1 * y1, 0.0))
    xb = r1 * st
    delta_w = abs(xb - xe)
    w_far = w_near - delta_w
    sx = w_far / w_near
    theta_est = math.degrees(math.asin(_clamp(d / r0)))
    return {
        "theta": theta_deg,
        "R": R,
        "Y0": y0,
        "r": r0,
        "d": d,
        "Xe": xe,
        "Y1": y1,
        "r1": r1,
        "Xb": xb,
        "delta_w": delta_w,
        "w_near": w_near,
        "w_far": w_far,
        "Sx": sx,
        "Sy": 1.0,
        "theta_est": theta_est,
        "asin_error": theta_est - theta_deg,
    }


# ---------------------------------------------------------------- 瞳孔独立透视
def iris_basis(N: Sequence[float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """在垂直于视轴 N 的平面上取一组正交基 (e1, e2)。

    e1 = 世界 X 轴在 N 垂面上的投影（归一化）；e2 = N × e1。
    N=(0,0,1) 时 e1=(1,0,0)，e2=(0,1,0)。
    """
    n = _unit(N)
    ex = (1.0, 0.0, 0.0)
    proj = _sub(ex, tuple(n[i] * sum(n[j] * ex[j] for j in range(3)) for i in range(3)))
    e1 = _unit(proj)
    e2 = _unit(_cross(n, e1))
    return e1, e2


def ellipse_axes(N: Sequence[float], roll_deg: float = 0.0) -> tuple[float, float, float]:
    """虹膜圆在 N⊥ 平面内、按正交视线投影后的椭圆半轴与倾角。

    长半轴 = IRIS_RADIUS（平面内垂直于视线投影方向的那条径，不缩短）
    短半轴 = IRIS_RADIUS * |N_z|（沿视线投影方向被压缩）
    倾角 = 长轴相对画面 +X 的角度（Y 向下，顺时针为正），已含画面侧倾。
    """
    n = _unit(N)
    nz = abs(n[2])
    major_dir = (-n[1], n[0])
    if abs(major_dir[0]) < 1e-12 and abs(major_dir[1]) < 1e-12:
        major_dir = (1.0, 0.0)
    else:
        norm = math.hypot(major_dir[0], major_dir[1])
        major_dir = (major_dir[0] / norm, major_dir[1] / norm)
    mx, my = rotate_screen(major_dir[0], major_dir[1], roll_deg)
    tilt = math.degrees(math.atan2(my, mx))
    return IRIS_RADIUS, IRIS_RADIUS * nz, tilt


def iris_projection(
    side: int,
    theta_deg: float,
    phi_deg: float,
    roll_deg: float,
    gaze_x: float = 0.0,
    gaze_y: float = 0.0,
    target: Sequence[float] | None = None,
) -> dict[str, object]:
    """单眼虹膜/瞳孔的独立透视（规格说明 2.3）。

    C  : 眼球旋转中心（头局部 (±EYE_X, Y0, EYE_CZ) 经水平+俯仰旋转，不含画面侧倾）
    N  : 视轴。给了 target 用 N=(T-C)/||T-C||（每眼独立）；否则用平行视线
         N=normalize((gaze_x, gaze_y, 1))（两眼共用，禁止镜像视线偏移）
    P  : 虹膜中心 = C + L·N
    返回的画面坐标已含侧倾；虹膜基向量 e1/e2 已按正交投影缩短（短轴 × |N_z|）。
    """
    C = rotate_3d(side * EYE_X, Y0, EYE_CZ, theta_deg, phi_deg, 0.0)
    if target is not None:
        d = _sub(tuple(float(t) for t in target), C)
        N = _unit(d)
    else:
        N = _unit((gaze_x, gaze_y, 1.0))
    P = (C[0] + IRIS_L * N[0], C[1] + IRIS_L * N[1], C[2] + IRIS_L * N[2])
    center = rotate_screen(P[0], P[1], roll_deg)
    neutral = rotate_screen(C[0], C[1], roll_deg)
    delta_P = (center[0] - neutral[0], center[1] - neutral[1])

    e1, e2 = iris_basis(N)
    n = _unit(N)
    major_dir = (-n[1], n[0])
    if abs(major_dir[0]) < 1e-12 and abs(major_dir[1]) < 1e-12:
        major_dir = (1.0, 0.0)
    else:
        norm = math.hypot(major_dir[0], major_dir[1])
        major_dir = (major_dir[0] / norm, major_dir[1] / norm)
    mx, my = rotate_screen(major_dir[0], major_dir[1], roll_deg)
    mn = math.hypot(mx, my) or 1.0
    e1_xy = (mx / mn, my / mn)
    minor_dir = (n[0], n[1])
    if abs(minor_dir[0]) < 1e-12 and abs(minor_dir[1]) < 1e-12:
        minor_dir = (0.0, 1.0)
    else:
        norm = math.hypot(minor_dir[0], minor_dir[1])
        minor_dir = (minor_dir[0] / norm, minor_dir[1] / norm)
    sx, sy = rotate_screen(minor_dir[0], minor_dir[1], roll_deg)
    squash = abs(n[2])
    e2_xy = (sx * squash, sy * squash)
    major, minor, tilt = ellipse_axes(N, roll_deg)
    return {
        "side": side,
        "C": C,
        "N": N,
        "P": P,
        "center": center,
        "neutral": neutral,
        "delta_P": delta_P,
        "e1_xy": e1_xy,
        "e2_xy": e2_xy,
        "major_axis": major,
        "minor_axis": minor,
        "ratio": (minor / major) if major else 0.0,
        "tilt": tilt,
    }


# ---------------------------------------------------------------- 鼻梁与遮挡
def _convex_hull(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(set((round(x, 12), round(y, 12)) for x, y in points))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def nose_project(theta_deg: float, phi_deg: float, roll_deg: float = 0.0) -> dict[str, object]:
    """投影鼻梁占位体，返回已含 roll 的二维轮廓（几何单位）。

    每个纵向层取三个头局部点：
      左基座 (-w, y, z_base)、中脊 (0, y, z_base_front + p)、右基座 (+w, y, z_base)
    其中 z_base 在颅球表面，z_base_front = sqrt(R^2 - y^2)。
    所有点经与眼睛相同的旋转后取二维凸包，即为鼻梁在画面上的遮挡区域。

    注意：这个凸包只是“鼻梁占位范围”，真正的遮挡判定走 nose_surface + NoseDepth（按 Z 比深度）。
    """
    ridge, left, right = [], [], []
    all_pts: list[tuple[float, float]] = []
    for vn, p, w in NOSE_LEVELS:
        y = Y0 + vn
        z_front = math.sqrt(max(R * R - y * y, 0.0))
        z_base = math.sqrt(max(R * R - y * y - w * w, 0.0))
        for hx, hz, bucket in (
            (-w, z_base, left),
            (0.0, z_front + p, ridge),
            (w, z_base, right),
        ):
            X, Y, _Z = rotate_3d(hx, y, hz, theta_deg, phi_deg, roll_deg)
            bucket.append((X, Y))
            all_pts.append((X, Y))
    hull = _convex_hull(all_pts)
    wing_left = [pt for (vn, _p, _w), pt in zip(NOSE_LEVELS, left) if vn >= 8.0]
    wing_right = [pt for (vn, _p, _w), pt in zip(NOSE_LEVELS, right) if vn >= 8.0]
    return {
        "hull": hull,
        "ridge": ridge,
        "left": left,
        "right": right,
        "wing_left": wing_left,
        "wing_right": wing_right,
    }


def point_in_polygon(x: float, y: float, poly: Sequence[Sequence[float]]) -> bool:
    """射线法；poly 为闭合顺序的顶点（无需重复首点）。"""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def nose_occludes(x: float, y: float, hull: Sequence[Sequence[float]]) -> bool:
    """屏幕凸包口径的粗判（保留兼容）；精确判定请用 NoseDepth + Z 比较。"""
    return point_in_polygon(x, y, hull)


# ---------------------------------------------------------------- 鼻体前表面深度图
# 鼻体是三维体块：它与眼睛的前后关系必须按 Z 判定，不能用屏幕凸包一刀切。
# 下面采样鼻体前表面（每个采样点带自己的 Z），再按屏幕位置查询“鼻体最靠前的深度”。
NOSE_SURFACE_V_STEP = 2.0
NOSE_SURFACE_ACROSS = 11


def _nose_profile(v: float) -> tuple[float, float]:
    """按纵向偏移 v 线性插值（前突量 p, 基座半宽 w）。"""
    lv = list(NOSE_LEVELS)
    if v <= lv[0][0]:
        return lv[0][1], lv[0][2]
    if v >= lv[-1][0]:
        return lv[-1][1], lv[-1][2]
    for i in range(len(lv) - 1):
        v0, p0, w0 = lv[i]
        v1, p1, w1 = lv[i + 1]
        if v0 <= v <= v1:
            t = (v - v0) / (v1 - v0)
            return p0 + (p1 - p0) * t, w0 + (w1 - w0) * t
    return lv[-1][1], lv[-1][2]


def nose_surface(theta_deg: float, phi_deg: float, roll_deg: float = 0.0) -> list[tuple[float, float, float]]:
    """鼻体前表面采样点 [(X, Y, Z)]；Z 越大越靠近观察者。"""
    pts: list[tuple[float, float, float]] = []
    v = float(NOSE_LEVELS[0][0])
    v_end = float(NOSE_LEVELS[-1][0])
    while v <= v_end + 1e-9:
        p, w = _nose_profile(v)
        y = Y0 + v
        for i in range(NOSE_SURFACE_ACROSS):
            t = -1.0 + 2.0 * i / (NOSE_SURFACE_ACROSS - 1)
            hx = w * t
            zz = math.sqrt(max(R * R - y * y - hx * hx, 0.0))
            zz += p * (1.0 - abs(t))
            X, Y, Z = rotate_3d(hx, y, zz, theta_deg, phi_deg, roll_deg)
            if Z > 0.0:
                pts.append((X, Y, Z))
        v += NOSE_SURFACE_V_STEP
    return pts


class NoseDepth:
    """鼻体前表面深度图：查某屏幕位置处鼻体最靠前的深度 Z（None = 没被鼻体覆盖）。"""

    CELL = 2.0

    def __init__(self, samples: Iterable[Sequence[float]]):
        self.cells: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
        for (X, Y, Z) in samples:
            key = (int(math.floor(X / self.CELL)), int(math.floor(Y / self.CELL)))
            self.cells.setdefault(key, []).append((X, Y, Z))

    def depth_at(self, X: float, Y: float, radius: float = 2.5) -> float | None:
        cx = int(math.floor(X / self.CELL))
        cy = int(math.floor(Y / self.CELL))
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (sx, sy, sz) in self.cells.get((cx + dx, cy + dy), ()):
                    if (sx - X) ** 2 + (sy - Y) ** 2 <= radius * radius:
                        if best is None or sz > best:
                            best = sz
        return best