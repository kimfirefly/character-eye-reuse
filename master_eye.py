"""master_eye.py -- 程序化手写的正面单眼母版笔触集。

母版眼位于 +X 侧（画面右侧、角色左眼），局部坐标：
  u : 相对眼中心的横向偏移，+u 指向外眼角（远离鼻梁）
  v : 相对眼高线 Y0 的纵向偏移，+v 向下
  space="eye"  时使用 (u, v)，环带投影前换算为 x = side*(EYE_X + u)
  space="iris" 时使用虹膜单位圆坐标 (a, b)，|(a,b)| <= 1，半径由 IRIS_RADIUS 给出

每条笔触显式包含：
  id / layer / space / role / order / kind / points / closed / direction /
  pressure / color / width / opacity

layer 严格取自：brow, upper_lid, lower_lid, lash, iris, pupil, highlight。
width 对 eye 空间是几何单位（乘像素比例 S 得像素），对 iris 空间是虹膜半径的
比例（乘 IRIS_RADIUS 得几何单位）。闭合淡彩 wash 的 width=0，仅用 opacity。
"""

from __future__ import annotations

import math
import re

ALLOWED_LAYERS = (
    "brow",
    "upper_lid",
    "lower_lid",
    "lash",
    "iris",
    "pupil",
    "highlight",
)
ALLOWED_SPACES = ("eye", "iris")
ALLOWED_KINDS = ("bezier", "spline", "polyline")

# 眼框（睑裂）闭合轮廓：从内眼角开始，沿上睑到外眼角，再沿下睑回到内眼角。
# 宽度：24.6 - (-21.5) = 46.1；高度：14.8 - (-17.3) = 32.1。
OPENING_POINTS = [
    [-21.5, 3.2],
    [-20.2, -2.0],
    [-16.5, -8.5],
    [-10.5, -13.4],
    [-3.0, -16.6],
    [5.0, -17.3],
    [12.0, -16.2],
    [18.0, -13.2],
    [22.6, -8.8],
    [24.6, -3.8],
    [23.2, 1.8],
    [19.0, 7.8],
    [12.5, 12.2],
    [4.0, 14.6],
    [-4.5, 14.8],
    [-12.0, 13.0],
    [-17.6, 9.4],
    [-20.6, 6.2],
]


def _r(x: float) -> float:
    return round(x, 4)


def _circle(cx=0.0, cy=0.0, rx=1.0, ry=1.0, rot_deg=0.0, n=20, start_deg=0.0):
    """返回闭合椭圆采样点（kind='spline' 用，点数显式）。"""
    out = []
    rot = math.radians(rot_deg)
    cr, sr = math.cos(rot), math.sin(rot)
    for i in range(n):
        a = math.radians(start_deg) + 2.0 * math.pi * i / n
        x = rx * math.cos(a)
        y = ry * math.sin(a)
        out.append([_r(cx + x * cr - y * sr), _r(cy + x * sr + y * cr)])
    return out


def _unicurve(pressure):
    """恒压曲线（用于淡彩/填充类笔触，宽度为 0 只吃 opacity）。"""
    return [[0.0, pressure], [0.5, pressure], [1.0, pressure]]


def _stroke(
    sid,
    layer,
    space,
    role,
    order,
    kind,
    points,
    closed,
    direction,
    pressure,
    color,
    width,
    opacity,
):
    return {
        "id": sid,
        "layer": layer,
        "space": space,
        "role": role,
        "order": order,
        "kind": kind,
        "points": [[_r(p[0]), _r(p[1])] for p in points],
        "closed": bool(closed),
        "direction": direction,
        "pressure": pressure,
        "color": color,
        "width": width,
        "opacity": opacity,
    }


# ---------------------------------------------------------------- 虹膜放射纤维
# 每条：(角度°, 内半径, 外半径, 弯曲角°, 线宽(虹膜半径比例), 不透明度, 颜色)
IRIS_FIBERS = [
    (4.0, 0.46, 0.94, 3.5, 0.046, 0.42, "#465157"),
    (21.0, 0.42, 0.91, -4.0, 0.038, 0.34, "#D9DEE0"),
    (37.0, 0.44, 0.95, 5.0, 0.050, 0.46, "#4A555B"),
    (53.0, 0.41, 0.92, -3.0, 0.040, 0.38, "#C9D0D2"),
    (70.0, 0.45, 0.96, 4.5, 0.048, 0.44, "#414C52"),
    (86.0, 0.43, 0.93, -5.0, 0.036, 0.35, "#DDE2E3"),
    (103.0, 0.47, 0.95, 3.0, 0.046, 0.42, "#4C575D"),
    (120.0, 0.42, 0.92, -4.5, 0.040, 0.36, "#C4CCCF"),
    (137.0, 0.46, 0.95, 5.5, 0.052, 0.45, "#465157"),
    (154.0, 0.44, 0.93, -3.5, 0.036, 0.34, "#D6DBDD"),
    (171.0, 0.47, 0.94, 3.0, 0.046, 0.40, "#505B61"),
    (188.0, 0.43, 0.95, -4.0, 0.038, 0.34, "#D2D7D9"),
    (205.0, 0.45, 0.94, 5.0, 0.050, 0.44, "#485359"),
    (222.0, 0.42, 0.92, -3.0, 0.038, 0.32, "#C8CFD1"),
    (239.0, 0.46, 0.96, 4.5, 0.046, 0.42, "#414C52"),
    (256.0, 0.43, 0.93, -5.5, 0.036, 0.34, "#D8DDDF"),
    (273.0, 0.47, 0.95, 3.0, 0.048, 0.44, "#465157"),
    (290.0, 0.42, 0.92, -4.0, 0.040, 0.36, "#C3CBCE"),
    (307.0, 0.45, 0.95, 6.0, 0.050, 0.44, "#4A555B"),
    (324.0, 0.44, 0.93, -3.0, 0.036, 0.34, "#DDE2E3"),
    (341.0, 0.46, 0.94, 4.0, 0.046, 0.42, "#485359"),
    (355.0, 0.43, 0.92, -4.5, 0.038, 0.34, "#C9D0D2"),
]


def _fiber_points(angle_deg, r_in, r_out, bend_deg):
    a = math.radians(angle_deg)
    b = math.radians(angle_deg + bend_deg)
    p0 = (r_in * math.cos(a), r_in * math.sin(a))
    p3 = (r_out * math.cos(b), r_out * math.sin(b))
    r1 = r_in * 0.62 + r_out * 0.38
    r2 = r_in * 0.30 + r_out * 0.70
    a1 = math.radians(angle_deg + bend_deg * 0.20)
    a2 = math.radians(angle_deg + bend_deg * 0.72)
    p1 = (r1 * math.cos(a1), r1 * math.sin(a1))
    p2 = (r2 * math.cos(a2), r2 * math.sin(a2))
    return [p0, p1, p2, p3]


def _build_strokes():
    s = []

    # ------------------------------------------------------------ 眼周淡彩（先画，留白为主）
    s.append(_stroke(
        "cheek_wash", "lower_lid", "eye", "wash", 1, "spline",
        _circle(0.0, 27.0, 25.0, 7.2, 0.0, 14, 10.0), True, "clockwise",
        _unicurve(0.70), "#E3A496", 0.0, 0.12,
    ))
    s.append(_stroke(
        "upper_lid_wash", "upper_lid", "eye", "wash", 2, "spline",
        [
            [-19.0, -7.5], [-13.0, -14.0], [-5.0, -18.5], [5.0, -20.0],
            [14.0, -18.3], [21.5, -13.0], [25.0, -8.2], [18.0, -12.5],
            [9.0, -15.6], [0.0, -16.2], [-9.5, -14.0], [-16.5, -9.0],
        ],
        True, "clockwise", _unicurve(0.75), "#D8B7AA", 0.0, 0.10,
    ))

    # ------------------------------------------------------------ 眼框（sclera）与上睑内阴影
    s.append(_stroke(
        "sclera_wash", "iris", "eye", "sclera", 5, "spline",
        OPENING_POINTS, True, "inner→upper→outer→lower→inner",
        [[0.0, 0.60], [0.5, 0.95], [1.0, 0.65]], "#F8F5EF", 0.0, 1.0,
    ))
    s.append(_stroke(
        "sclera_shadow", "iris", "eye", "sclera_shadow", 6, "spline",
        [
            [-19.2, -0.8], [-16.0, -6.5], [-10.0, -11.5], [-2.0, -14.0],
            [6.0, -13.8], [13.0, -11.0], [18.5, -7.2], [20.2, -4.0],
            [14.0, -7.8], [7.0, -10.2], [-1.0, -10.7], [-8.5, -9.3],
            [-14.5, -5.6], [-18.0, -1.0],
        ],
        True, "clockwise", [[0.0, 0.45], [0.5, 0.85], [1.0, 0.45]],
        "#A8BAC3", 0.0, 0.42,
    ))

    # ------------------------------------------------------------ 眉眼轮廓
    s.append(_stroke(
        "double_lid_crease", "upper_lid", "eye", "line", 10, "bezier",
        [[-16.8, -9.2], [-9.0, -19.5], [6.0, -24.5], [21.0, -18.2]],
        False, "inner→outer",
        [[0.0, 0.20], [0.38, 0.84], [0.68, 0.76], [1.0, 0.16]],
        "#6B4C42", 0.62, 0.72,
    ))
    s.append(_stroke(
        "brow_main", "brow", "eye", "line", 20, "bezier",
        [
            [-24.0, -28.2], [-18.0, -34.0], [-6.0, -37.2], [6.0, -36.8],
            [13.0, -36.5], [21.0, -33.6], [25.0, -31.0],
        ],
        False, "inner→outer",
        [[0.0, 0.16], [0.30, 0.82], [0.55, 1.00], [0.80, 0.72], [1.0, 0.12]],
        "#261F1B", 2.20, 0.95,
    ))
    s.append(_stroke(
        "brow_hair_1", "brow", "eye", "hair", 21, "bezier",
        [[-19.5, -29.8], [-13.0, -33.4], [-5.0, -35.2], [-1.0, -35.5]],
        False, "inner→mid",
        [[0.0, 0.18], [0.45, 0.80], [1.0, 0.16]],
        "#261F1B", 0.45, 0.62,
    ))
    s.append(_stroke(
        "brow_hair_2", "brow", "eye", "hair", 22, "bezier",
        [[-11.0, -32.5], [-4.0, -35.2], [4.0, -36.2], [11.0, -35.7]],
        False, "inner→outer",
        [[0.0, 0.16], [0.45, 0.76], [1.0, 0.14]],
        "#261F1B", 0.42, 0.52,
    ))
    s.append(_stroke(
        "brow_hair_3", "brow", "eye", "hair", 23, "bezier",
        [[9.0, -36.2], [15.0, -35.7], [21.0, -33.6], [24.0, -31.8]],
        False, "inner→outer",
        [[0.0, 0.14], [0.5, 0.72], [1.0, 0.12]],
        "#261F1B", 0.38, 0.48,
    ))
    s.append(_stroke(
        "upper_lid_main", "upper_lid", "eye", "line", 30, "bezier",
        [
            [-21.9, 3.0], [-20.8, -3.5], [-15.8, -11.6], [-8.2, -16.1],
            [-1.0, -20.0], [9.0, -20.4], [16.2, -16.9],
            [22.0, -14.0], [26.0, -8.8], [29.0, -6.2],
        ],
        False, "inner→outer",
        [[0.0, 0.18], [0.22, 0.72], [0.48, 1.00], [0.72, 0.92], [1.0, 0.12]],
        "#1D1916", 1.75, 1.0,
    ))
    s.append(_stroke(
        "lower_lid_main", "lower_lid", "eye", "line", 40, "bezier",
        [
            [23.4, 1.6], [20.2, 6.8], [15.0, 11.4], [8.2, 13.9],
            [1.0, 16.2], [-8.5, 15.8], [-14.5, 12.4],
            [-17.6, 10.5], [-19.8, 8.2], [-20.6, 6.2],
        ],
        False, "outer→inner",
        [[0.0, 0.25], [0.30, 0.88], [0.65, 0.80], [1.0, 0.12]],
        "#2A211D", 0.78, 0.95,
    ))
    s.append(_stroke(
        "inner_corner_red", "lower_lid", "eye", "accent", 42, "bezier",
        [[-21.8, 3.6], [-21.0, 2.6], [-20.2, 2.0], [-19.4, 2.0]],
        False, "inner→outer",
        [[0.0, 0.25], [0.5, 0.90], [1.0, 0.15]],
        "#B23A2E", 0.55, 0.72,
    ))

    # ------------------------------------------------------------ 灰虹膜（独立透视，单位圆坐标）
    s.append(_stroke(
        "iris_rim_wash", "iris", "iris", "fill", 20, "spline",
        _circle(0.0, 0.0, 1.0, 1.0, 0.0, 24), True, "clockwise",
        _unicurve(0.80), "#7E898E", 0.0, 0.97,
    ))
    s.append(_stroke(
        "iris_mid_wash", "iris", "iris", "wash", 21, "spline",
        _circle(0.0, 0.0, 0.80, 0.80, 0.0, 20), True, "clockwise",
        _unicurve(0.75), "#A7B0B4", 0.0, 0.72,
    ))
    s.append(_stroke(
        "iris_inner_wash", "iris", "iris", "wash", 22, "spline",
        _circle(0.0, 0.04, 0.52, 0.52, 0.0, 18), True, "clockwise",
        _unicurve(0.70), "#5E6A70", 0.0, 0.50,
    ))
    s.append(_stroke(
        "iris_upper_shadow", "iris", "iris", "shade", 23, "spline",
        [
            [-0.94, -0.12], [-0.86, -0.48], [-0.62, -0.78], [-0.25, -0.95],
            [0.18, -0.96], [0.56, -0.80], [0.83, -0.50], [0.94, -0.10],
            [0.66, -0.46], [0.30, -0.68], [-0.10, -0.72], [-0.48, -0.58],
            [-0.76, -0.34], [-0.90, -0.04],
        ],
        True, "clockwise",
        [[0.0, 0.45], [0.5, 0.88], [1.0, 0.45]], "#3F4A50", 0.0, 0.55,
    ))
    s.append(_stroke(
        "iris_lower_light", "iris", "iris", "light", 24, "spline",
        [
            [-0.55, 0.42], [-0.38, 0.62], [-0.10, 0.76], [0.22, 0.76],
            [0.48, 0.62], [0.62, 0.40], [0.42, 0.52], [0.12, 0.60],
            [-0.18, 0.60], [-0.44, 0.50],
        ],
        True, "clockwise",
        [[0.0, 0.40], [0.5, 0.82], [1.0, 0.40]], "#D2D8DA", 0.0, 0.52,
    ))
    for i, (ang, r_in, r_out, bend, width, opacity, color) in enumerate(IRIS_FIBERS):
        s.append(_stroke(
            "iris_fiber_%02d" % (i + 1), "iris", "iris", "fiber", 30 + i, "bezier",
            _fiber_points(ang, r_in, r_out, bend),
            False, "radial_in→out",
            [[0.0, 0.18], [0.45, 0.86], [0.80, 0.64], [1.0, 0.12]],
            color, width, opacity,
        ))
    s.append(_stroke(
        "limbal_upper", "iris", "iris", "limbus", 60, "spline",
        [
            [1.0, 0.0], [0.94, -0.34], [0.77, -0.64], [0.50, -0.866],
            [0.17, -0.985], [-0.17, -0.985], [-0.50, -0.866],
            [-0.77, -0.64], [-0.94, -0.34], [-1.0, 0.0],
        ],
        False, "right→top→left",
        [[0.0, 0.20], [0.30, 0.90], [0.60, 1.00], [1.0, 0.15]],
        "#2F393F", 0.070, 0.90,
    ))
    s.append(_stroke(
        "limbal_lower", "iris", "iris", "limbus", 61, "spline",
        [
            [-1.0, 0.0], [-0.94, 0.34], [-0.77, 0.64], [-0.50, 0.866],
            [-0.17, 0.985], [0.17, 0.985], [0.50, 0.866],
            [0.77, 0.64], [0.94, 0.34], [1.0, 0.0],
        ],
        False, "left→bottom→right",
        [[0.0, 0.18], [0.35, 0.86], [0.65, 0.92], [1.0, 0.14]],
        "#2F393F", 0.060, 0.82,
    ))

    # ------------------------------------------------------------ 瞳孔
    s.append(_stroke(
        "pupil_halo", "pupil", "iris", "fill", 65, "spline",
        _circle(0.0, 0.08, 0.44, 0.44, 0.0, 20), True, "clockwise",
        _unicurve(0.80), "#263035", 0.0, 0.42,
    ))
    s.append(_stroke(
        "pupil_core", "pupil", "iris", "fill", 66, "spline",
        _circle(0.0, 0.08, 0.31, 0.35, 0.0, 18), True, "clockwise",
        _unicurve(0.85), "#151A1E", 0.0, 0.97,
    ))

    # ------------------------------------------------------------ 睫毛（后期细化，位于瞳孔之后）
    s.append(_stroke(
        "lash_outer_1", "lash", "eye", "lash", 71, "bezier",
        [[19.2, -13.6], [22.8, -15.2], [26.8, -16.0], [31.0, -14.8]],
        False, "root→tip",
        [[0.0, 0.18], [0.6, 0.92], [1.0, 0.10]], "#1D1916", 0.95, 0.96,
    ))
    s.append(_stroke(
        "lash_outer_2", "lash", "eye", "lash", 72, "bezier",
        [[22.8, -10.0], [26.2, -11.0], [29.8, -10.7], [33.2, -8.6]],
        False, "root→tip",
        [[0.0, 0.18], [0.58, 0.90], [1.0, 0.10]], "#1D1916", 0.88, 0.94,
    ))
    s.append(_stroke(
        "lash_outer_3", "lash", "eye", "lash", 73, "bezier",
        [[24.6, -5.8], [27.6, -6.0], [30.6, -5.0], [32.8, -2.8]],
        False, "root→tip",
        [[0.0, 0.18], [0.60, 0.88], [1.0, 0.10]], "#1D1916", 0.80, 0.92,
    ))
    s.append(_stroke(
        "lash_lower_1", "lash", "eye", "lash", 74, "bezier",
        [[14.6, 11.6], [15.6, 12.8], [16.8, 14.3], [17.6, 16.4]],
        False, "root→tip",
        [[0.0, 0.20], [0.55, 0.86], [1.0, 0.10]], "#2A211D", 0.52, 0.82,
    ))
    s.append(_stroke(
        "lash_lower_2", "lash", "eye", "lash", 75, "bezier",
        [[7.2, 14.0], [8.2, 15.4], [9.0, 17.0], [9.2, 18.6]],
        False, "root→tip",
        [[0.0, 0.20], [0.55, 0.82], [1.0, 0.10]], "#2A211D", 0.48, 0.78,
    ))

    # ------------------------------------------------------------ 高光
    s.append(_stroke(
        "highlight_main", "highlight", "iris", "highlight", 82, "spline",
        _circle(-0.36, -0.40, 0.27, 0.18, -28.0, 16, 20.0), True, "clockwise",
        _unicurve(0.90), "#FFFFFF", 0.0, 0.94,
    ))
    s.append(_stroke(
        "highlight_dot", "highlight", "iris", "highlight", 83, "spline",
        _circle(0.34, 0.36, 0.075, 0.075, 0.0, 10), True, "clockwise",
        _unicurve(0.85), "#FFFFFF", 0.0, 0.82,
    ))
    s.append(_stroke(
        "highlight_lower", "highlight", "iris", "highlight", 84, "spline",
        _circle(0.10, 0.58, 0.30, 0.065, 12.0, 14, 10.0), True, "clockwise",
        _unicurve(0.70), "#FFFFFF", 0.0, 0.36,
    ))
    return s


MASTER = {
    "meta": {
        "name": "taisho-anime-master-eye",
        "version": "1.0",
        "language": "zh-CN",
        "coordinate_note": "eye 空间 (u,v) 以眼中心/眼高线为原点；iris 空间为垂直视轴平面上的单位圆",
        "eye_x": 32.0,
        "y0": 22.0,
        "iris_center": [0.0, 0.0],
        "iris_center_note": "iris 空间原点 (0,0) 严格对应 P=C+L*N，不做额外画面偏移",
        "iris_radius": 11.0,
        "opening_width": 46.1,
        "opening_height": 32.1,
        "accent_color": "#B23A2E",
        "palette": {
            "paper": "#FBF8F2",
            "ink": "#1D1916",
            "soft_brown": "#6B4C42",
            "accent": "#B23A2E",
            "iris": ["#7E898E", "#A7B0B4", "#5E6A70", "#3F4A50", "#D2D8DA"],
            "skin_wash": "#E3A496",
        },
    },
    "opening_id": "sclera_wash",
    "iris_space": "iris",
    "strokes": _build_strokes(),
}

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def validate_master(master=MASTER):
    """结构校验；任何缺项都抛出 ValueError，不静默补全。"""
    if not isinstance(master, dict) or "strokes" not in master:
        raise ValueError("母版缺少 strokes")
    required = (
        "id", "layer", "space", "role", "order", "kind", "points", "closed",
        "direction", "pressure", "color", "width", "opacity",
    )
    seen = set()
    for st in master["strokes"]:
        miss = [k for k in required if k not in st]
        if miss:
            raise ValueError("笔触 %r 缺少字段: %s" % (st.get("id"), miss))
        sid = st["id"]
        if sid in seen:
            raise ValueError("笔触 id 重复: %s" % sid)
        seen.add(sid)
        if st["layer"] not in ALLOWED_LAYERS:
            raise ValueError("%s: 非法 layer %r" % (sid, st["layer"]))
        if st["space"] not in ALLOWED_SPACES:
            raise ValueError("%s: 非法 space %r" % (sid, st["space"]))
        if st["kind"] not in ALLOWED_KINDS:
            raise ValueError("%s: 非法 kind %r" % (sid, st["kind"]))
        pts = st["points"]
        if st["kind"] == "bezier":
            if len(pts) < 4 or (len(pts) - 1) % 3 != 0:
                raise ValueError("%s: bezier 控制点数必须为 1 + 3k" % sid)
        elif st["kind"] == "spline":
            if len(pts) < (3 if st["closed"] else 2):
                raise ValueError("%s: spline 点数不足" % sid)
        elif st["kind"] == "polyline":
            if len(pts) < 2:
                raise ValueError("%s: polyline 点数不足" % sid)
        if not st["direction"]:
            raise ValueError("%s: 缺少笔触方向" % sid)
        pr = st["pressure"]
        if not isinstance(pr, list) or len(pr) < 2:
            raise ValueError("%s: 压感曲线至少 2 个节点" % sid)
        last_t = -1.0
        for knob in pr:
            if len(knob) != 2:
                raise ValueError("%s: 压感节点必须为 [t, p]" % sid)
            t, p = knob
            if t < last_t or not (0.0 <= t <= 1.0) or not (0.0 <= p <= 1.2):
                raise ValueError("%s: 压感节点越界或未按 t 递增" % sid)
            last_t = t
        if not _HEX_RE.match(st["color"]):
            raise ValueError("%s: 颜色需为 #RRGGBB" % sid)
        if st["width"] < 0.0 or not (0.0 <= st["opacity"] <= 1.0):
            raise ValueError("%s: width/opacity 越界" % sid)
    opening = get_stroke(master, master["opening_id"])
    if not opening["closed"]:
        raise ValueError("眼框 sclera_wash 必须闭合")
    return True


def get_stroke(master, sid):
    for st in master["strokes"]:
        if st["id"] == sid:
            return st
    raise KeyError(sid)


def opening_points(master=MASTER):
    return [list(p) for p in get_stroke(master, master["opening_id"])["points"]]


def summary(master=MASTER):
    counts = {k: 0 for k in ALLOWED_LAYERS}
    for st in master["strokes"]:
        counts[st["layer"]] += 1
    return {"total": len(master["strokes"]), "by_layer": counts}


if __name__ == "__main__":
    validate_master()
    sm = summary()
    print("母版笔触总数:", sm["total"])
    print("按层统计:", sm["by_layer"])
