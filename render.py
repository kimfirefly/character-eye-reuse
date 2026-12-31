"""render.py -- 母版笔触 -> 环带投影 -> SVG / PNG。

SVG：纯文本写出，每条有宽度的笔触都按压感曲线切成多段、生成变宽轮廓 path。
PNG：Pillow 2x/4x 超采样后 LANCZOS 缩小抗锯齿；半透明形状用 RGBA 画笔混合。
禁止自动描边/自动填充美化：所有形状都由 master_eye.py 的显式控制点与压感驱动。
"""

from __future__ import annotations

import html
import math
import os
from typing import Iterable, Sequence

import eye_proj as ep
import master_eye as me

# ---------------------------------------------------------------- 画布
CANVAS_W = 960
CANVAS_H = 680
CX = 480.0
CY = 305.0
SCALE = 3.0
DEFAULT_SS = 4
BG = "#FBF8F2"
SIDES = (-1, 1)
SIDE_TAG = {-1: "m", 1: "p"}

GUIDE_COLOR = "#8B7B6E"
NOSE_FILL = BG
NOSE_WASH = "#EAC8BA"
SOFT_BROWN = "#6B4C42"


# ---------------------------------------------------------------- 采样
def _catmull(p0, p1, p2, p3, t):
    t2 = t * t
    t3 = t2 * t
    return (
        0.5 * ((2.0 * p1[0]) + (-p0[0] + p2[0]) * t
               + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
               + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3),
        0.5 * ((2.0 * p1[1]) + (-p0[1] + p2[1]) * t
               + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
               + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3),
    )


def sample_control_points(st: dict) -> list[tuple[float, float]]:
    pts = [(float(p[0]), float(p[1])) for p in st["points"]]
    kind = st["kind"]
    closed = bool(st["closed"])
    out: list[tuple[float, float]] = []
    if kind == "bezier":
        if closed:
            raise ValueError("bezier 不支持闭合: %s" % st["id"])
        nseg = (len(pts) - 1) // 3
        for si in range(nseg):
            a, b, c, d = pts[si * 3: si * 3 + 4]
            steps = 18
            for k in range(steps + (1 if si == nseg - 1 else 0)):
                t = k / steps
                mt = 1.0 - t
                x = mt ** 3 * a[0] + 3 * mt * mt * t * b[0] + 3 * mt * t * t * c[0] + t ** 3 * d[0]
                y = mt ** 3 * a[1] + 3 * mt * mt * t * b[1] + 3 * mt * t * t * c[1] + t ** 3 * d[1]
                out.append((x, y))
        return _dedupe(out)
    if kind == "polyline":
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            for k in range(4):
                t = k / 4.0
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        out.append(pts[-1])
        if closed:
            out.append(pts[0])
        return _dedupe(out)
    if kind == "spline":
        n = len(pts)
        if n < 2:
            return pts
        if closed:
            steps = 8
            for i in range(n):
                p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
                for k in range(steps):
                    out.append(_catmull(p0, p1, p2, p3, k / steps))
        else:
            steps = 10
            for i in range(n - 1):
                p0 = pts[max(i - 1, 0)]
                p1 = pts[i]
                p2 = pts[i + 1]
                p3 = pts[min(i + 2, n - 1)]
                for k in range(steps + (1 if i == n - 2 else 0)):
                    out.append(_catmull(p0, p1, p2, p3, k / steps))
        return _dedupe(out)
    raise ValueError("未知 kind: %r" % kind)


def _dedupe(points):
    out = []
    for p in points:
        if not out or abs(p[0] - out[-1][0]) > 1e-7 or abs(p[1] - out[-1][1]) > 1e-7:
            out.append((float(p[0]), float(p[1])))
    return out


def arc_params(points: Sequence[Sequence[float]]) -> list[float]:
    if len(points) == 1:
        return [0.0]
    cum = [0.0]
    for i in range(1, len(points)):
        cum.append(cum[-1] + math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]))
    total = cum[-1]
    if total <= 0.0:
        return [i / (len(points) - 1) for i in range(len(points))]
    return [c / total for c in cum]


def pressure_at(knots, t: float) -> float:
    """分段 smoothstep 压感插值；起笔轻 -> 行笔重 -> 收笔提由母版节点决定。"""
    if t <= knots[0][0]:
        return float(knots[0][1])
    for i in range(1, len(knots)):
        t0, p0 = knots[i - 1]
        t1, p1 = knots[i]
        if t <= t1:
            if t1 <= t0:
                return float(p1)
            u = (t - t0) / (t1 - t0)
            s = u * u * (3.0 - 2.0 * u)
            return float(p0 + (p1 - p0) * s)
    return float(knots[-1][1])


# ---------------------------------------------------------------- 几何换算
def to_px(x: float, y: float) -> tuple[float, float]:
    return (CX + x * SCALE, CY + y * SCALE)


def project_eye_local(side: int, u: float, v: float, params: dict):
    """母版眼局部 (u,v) -> (Xr,Yr,Z,px,py)，已含镜像、环带投影、roll。"""
    x = side * (ep.EYE_X + u)
    Xr, Yr, Z = ep.project_band(x, v, params["theta"], params["phi"], params["roll"])
    px, py = to_px(Xr, Yr)
    return (Xr, Yr, Z, px, py)


def project_iris_local(info: dict, a: float, b: float):
    """虹膜单位圆坐标 -> 画面像素（独立透视）。"""
    e1, e2 = info["e1_xy"], info["e2_xy"]
    X = info["center"][0] + ep.IRIS_RADIUS * (a * e1[0] + b * e2[0])
    Y = info["center"][1] + ep.IRIS_RADIUS * (a * e1[1] + b * e2[1])
    return to_px(X, Y)


def _base_width_px(st: dict) -> float:
    if st["space"] == "eye":
        return st["width"] * SCALE
    return st["width"] * ep.IRIS_RADIUS * SCALE


def _rgba(hex_color: str, opacity: float) -> tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(round(max(0.0, min(1.0, opacity)) * 255)))


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def ribbon_polygon(points: Sequence[Sequence[float]], widths: Sequence[float]) -> list[tuple[float, float]]:
    """把中心线 + 每点宽度变成变宽轮廓多边形（带宽度轮廓，不是等粗描边）。"""
    n = len(points)
    if n < 2:
        return []
    left: list[tuple[float, float]] = []
    right: list[tuple[float, float]] = []
    for i in range(n):
        if i == 0:
            tx, ty = points[1][0] - points[0][0], points[1][1] - points[0][1]
        elif i == n - 1:
            tx, ty = points[-1][0] - points[-2][0], points[-1][1] - points[-2][1]
        else:
            tx, ty = points[i + 1][0] - points[i - 1][0], points[i + 1][1] - points[i - 1][1]
        ln = math.hypot(tx, ty)
        if ln <= 1e-9:
            nx, ny = 0.0, 0.0
        else:
            nx, ny = -ty / ln, tx / ln
        hw = max(0.0, widths[i]) * 0.5
        left.append((points[i][0] + nx * hw, points[i][1] + ny * hw))
        right.append((points[i][0] - nx * hw, points[i][1] - ny * hw))
    return left + list(reversed(right))


def _run_ribbon(points, widths, ts, t_values) -> list[tuple[float, float]]:
    return ribbon_polygon(points, widths)


def _classify(st: dict) -> str:
    if st["role"] == "sclera":
        return "early"
    if st["role"] == "sclera_shadow":
        return "iris"
    if st["space"] == "eye" and st["layer"] == "iris":
        return "early"  # 未来的眼框类 eye 空间笔触仍先画
    if st["space"] == "eye" and st["layer"] in ("brow", "upper_lid", "lower_lid"):
        return "early"
    if st["space"] == "iris" and st["layer"] == "iris":
        return "iris"
    if st["layer"] == "pupil":
        return "pupil"
    if st["layer"] == "lash":
        return "lash"
    if st["layer"] == "highlight":
        return "highlight"
    raise ValueError("无法归类的笔触: %s" % st["id"])


def _split_visible(flags: Sequence[bool]):
    runs: list[list[int]] = []
    cur: list[int] = []
    for i, ok in enumerate(flags):
        if ok:
            cur.append(i)
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)
    return runs


# ---------------------------------------------------------------- 解析母版笔触
def _resolve_fill_eye(st, side, params):
    pts = sample_control_points(st)
    out = []
    for (u, v) in pts:
        _X, _Y, _Z, px, py = project_eye_local(side, u, v, params)
        out.append((px, py))
    return {
        "type": "fill", "points": out, "color": st["color"], "opacity": st["opacity"],
        "id": st["id"], "layer": st["layer"], "role": st["role"], "direction": st["direction"],
    }


def _resolve_fill_iris(st, info):
    pts = sample_control_points(st)
    out = [project_iris_local(info, a, b) for (a, b) in pts]
    return {
        "type": "fill", "points": out, "color": st["color"], "opacity": st["opacity"],
        "id": st["id"], "layer": st["layer"], "role": st["role"], "direction": st["direction"],
    }


def _resolve_ribbon_eye(st, side, params, nose_depth, split_visibility=True):
    local = sample_control_points(st)
    ts = arc_params(local)
    samples = []
    for i, (u, v) in enumerate(local):
        Xr, Yr, Z, px, py = project_eye_local(side, u, v, params)
        vis = True
        if split_visibility:
            # 遮挡按 Z 判定：鼻体在该屏幕位置的深度大于笔触点深度，才算被鼻梁挡住
            nd = nose_depth.depth_at(Xr, Yr) if nose_depth is not None else None
            vis = (Z > 0.0) and not (nd is not None and nd > Z + ep.OCCLUSION_MARGIN)
        samples.append({"px": px, "py": py, "t": ts[i], "vis": vis})
    runs = _split_visible([s["vis"] for s in samples]) if split_visibility else [list(range(len(samples)))]
    shapes = []
    base = _base_width_px(st)
    for ri, run in enumerate(runs):
        if len(run) < 2:
            continue
        pts = [(samples[i]["px"], samples[i]["py"]) for i in run]
        widths = [max(0.10, pressure_at(st["pressure"], samples[i]["t"]) * base) for i in run]
        poly = ribbon_polygon(pts, widths)
        shapes.append({
            "type": "ribbon", "polygon": poly, "color": st["color"], "opacity": st["opacity"],
            "id": st["id"] + ("" if len(runs) == 1 else "_r%d" % ri),
            "layer": st["layer"], "role": st["role"], "direction": st["direction"],
        })
    return shapes


def _resolve_ribbon_iris(st, info, clip_open=True):
    if info["P"][2] <= 0.0:
        return []
    local = sample_control_points(st)
    ts = arc_params(local)
    pts = [project_iris_local(info, a, b) for (a, b) in local]
    base = _base_width_px(st)
    widths = [max(0.10, pressure_at(st["pressure"], ts[i]) * base) for i in range(len(pts))]
    poly = ribbon_polygon(pts, widths)
    return [{
        "type": "ribbon", "polygon": poly, "color": st["color"], "opacity": st["opacity"],
        "id": st["id"], "layer": st["layer"], "role": st["role"], "direction": st["direction"],
    }]


def _resolve_stroke_for_eye(st, side, params, nose_depth, iris_info):
    group = _classify(st)
    if st["cls"] == "fill":
        if st["space"] == "iris":
            return [_resolve_fill_iris(st, iris_info)]
        return [_resolve_fill_eye(st, side, params)]
    if st["space"] == "iris":
        return _resolve_ribbon_iris(st, iris_info)
    return _resolve_ribbon_eye(st, side, params, nose_depth, split_visibility=True)


# ---------------------------------------------------------------- 辅助线 / 鼻梁 / 印章
def _project_head_point(x, y, z, params):
    Xr, Yr, _Z = ep.rotate_3d(x, y, z, params["theta"], params["phi"], params["roll"])
    return to_px(Xr, Yr)


def build_guides(params):
    guides = []
    # 颅球轮廓（正交投影下始终是半径 R 的圆）
    circle = []
    for i in range(72):
        a = 2.0 * math.pi * i / 72
        circle.append(to_px(ep.R * math.cos(a), ep.R * math.sin(a)))
    guides.append({"id": "skull_circle", "points": circle, "closed": True, "color": GUIDE_COLOR,
                   "opacity": 0.24, "width": 1.0, "dash": [4.0, 6.0]})
    # 眼高线：颅球纬线 y=Y0（正面半圈）
    r0 = math.sqrt(ep.R * ep.R - ep.Y0 * ep.Y0)
    pts = []
    for i in range(65):
        lam = math.radians(-86.0 + 172.0 * i / 64.0)
        pts.append(_project_head_point(r0 * math.sin(lam), ep.Y0, r0 * math.cos(lam), params))
    guides.append({"id": "eye_height_latitude", "points": pts, "closed": False, "color": GUIDE_COLOR,
                   "opacity": 0.26, "width": 1.1, "dash": [7.0, 6.0]})
    # 面中弧线（x=0 经线，正面可见部分）
    pts = []
    for i in range(57):
        vv = -72.0 + 144.0 * i / 56.0
        y = ep.Y0 + vv
        r = math.sqrt(max(ep.R * ep.R - y * y, 0.0))
        pts.append(_project_head_point(0.0, y, r, params))
    guides.append({"id": "face_mid_arc", "points": pts, "closed": False, "color": GUIDE_COLOR,
                   "opacity": 0.34, "width": 1.3, "dash": None})
    # 每只眼的上下眼框纬线 + 眼中心经线
    for side in SIDES:
        tag = SIDE_TAG[side]
        for vv, gid in ((-22.0, "eye_frame_top"), (18.5, "eye_frame_bottom")):
            pts = []
            for i in range(33):
                u = -23.5 + 50.0 * i / 32.0
                x = side * (ep.EYE_X + u)
                y = ep.Y0 + vv
                z = math.sqrt(max(ep.R * ep.R - x * x - y * y, 0.0))
                pts.append(_project_head_point(x, y, z, params))
            guides.append({"id": "%s_%s" % (gid, tag), "points": pts, "closed": False,
                           "color": GUIDE_COLOR, "opacity": 0.22, "width": 0.9, "dash": [2.5, 5.0]})
        pts = []
        for i in range(25):
            vv = -25.0 + 45.0 * i / 24.0
            x = side * ep.EYE_X
            y = ep.Y0 + vv
            z = math.sqrt(max(ep.R * ep.R - x * x - y * y, 0.0))
            pts.append(_project_head_point(x, y, z, params))
        guides.append({"id": "eye_meridian_%s" % tag, "points": pts, "closed": False,
                       "color": GUIDE_COLOR, "opacity": 0.22, "width": 0.9, "dash": None})
    return guides


def _nose_contour_ribbon(points_geom, widths_px, color=SOFT_BROWN, opacity=0.80, sid="nose_ridge"):
    pts = [to_px(x, y) for (x, y) in points_geom]
    if len(pts) < 2:
        return None
    widths = []
    for i in range(len(pts)):
        t = i / (len(pts) - 1)
        widths.append(max(0.2, pressure_at([[0.0, 0.22], [0.35, 0.88], [0.72, 0.78], [1.0, 0.16]], t) * widths_px))
    return {"type": "ribbon", "polygon": ribbon_polygon(pts, widths), "color": color,
            "opacity": opacity, "id": sid, "layer": "occlusion", "role": "nose_contour",
            "direction": "top→tip"}


def build_occlusion(params):
    nose = ep.nose_project(params["theta"], params["phi"], params["roll"])
    hull_px = [to_px(x, y) for (x, y) in nose["hull"]]
    contours = []
    ridge = _nose_contour_ribbon(nose["ridge"], 1.55, sid="nose_ridge")
    if ridge:
        contours.append(ridge)
    left = _nose_contour_ribbon(nose["wing_left"], 1.05, sid="nose_wing_m")
    right = _nose_contour_ribbon(nose["wing_right"], 1.05, sid="nose_wing_p")
    if left:
        left["opacity"] = 0.62
        contours.append(left)
    if right:
        right["opacity"] = 0.62
        contours.append(right)
    return {"hull": hull_px, "hull_geom": nose["hull"], "nose": nose, "contours": contours}


def seal_spec(enabled: bool = True):
    size = 42.0
    cx = CANVAS_W - 70.0
    cy = CANVAS_H - 64.0
    return {"cx": cx, "cy": cy, "size": size, "x0": cx - size / 2, "y0": cy - size / 2,
            "color": "#B23A2E", "glyph": "#FBF8F2", "enabled": bool(enabled)}


# ---------------------------------------------------------------- 场景构建
def build_scene(params, master=me.MASTER):
    """把母版解析成可渲染场景（所有坐标均为 1x 画布像素）。"""
    me.validate_master(master)
    theta, phi, roll = params["theta"], params["phi"], params["roll"]
    gx, gy = params.get("gaze_x", 0.0), params.get("gaze_y", 0.0)
    target = params.get("target")
    nose_hull = ep.nose_project(theta, phi, roll)["hull"]
    nose_depth = ep.NoseDepth(ep.nose_surface(theta, phi, roll))
    iris_infos = {
        side: ep.iris_projection(side, theta, phi, roll, gaze_x=gx, gaze_y=gy, target=target)
        for side in SIDES
    }
    strokes = sorted(master["strokes"], key=lambda s: (s["order"], s["id"]))
    early, iris, pupil, lash, highlight = [], {s: [] for s in SIDES}, {s: [] for s in SIDES}, [], {s: [] for s in SIDES}
    for st in strokes:
        st2 = dict(st)
        st2["cls"] = "fill" if (st["closed"] and st["width"] == 0.0) else "ribbon"
        group = _classify(st)
        if group == "early":
            for side in SIDES:
                for sh in _resolve_stroke_for_eye(st2, side, params, nose_depth, iris_infos[side]):
                    sh["order"] = st["order"]
                    sh["side"] = side
                    early.append(sh)
        elif group == "iris":
            for side in SIDES:
                for sh in _resolve_stroke_for_eye(st2, side, params, nose_depth, iris_infos[side]):
                    sh["order"] = st["order"]
                    sh["side"] = side
                    iris[side].append(sh)
        elif group == "pupil":
            for side in SIDES:
                for sh in _resolve_stroke_for_eye(st2, side, params, nose_depth, iris_infos[side]):
                    sh["order"] = st["order"]
                    sh["side"] = side
                    pupil[side].append(sh)
        elif group == "highlight":
            for side in SIDES:
                for sh in _resolve_stroke_for_eye(st2, side, params, nose_depth, iris_infos[side]):
                    sh["order"] = st["order"]
                    sh["side"] = side
                    highlight[side].append(sh)
        elif group == "lash":
            for side in SIDES:
                for sh in _resolve_stroke_for_eye(st2, side, params, nose_depth, iris_infos[side]):
                    sh["order"] = st["order"]
                    sh["side"] = side
                    lash.append(sh)
    early.sort(key=lambda s: (s["order"], s["side"], s["id"]))
    lash.sort(key=lambda s: (s["order"], s["side"], s["id"]))
    for side in SIDES:
        iris[side].sort(key=lambda s: (s["order"], s["id"]))
        pupil[side].sort(key=lambda s: (s["order"], s["id"]))
        highlight[side].sort(key=lambda s: (s["order"], s["id"]))

    # 眼框闭合裁剪路径
    opening = me.get_stroke(master, master["opening_id"])
    open_local = sample_control_points(opening)
    open_clip = {}
    for side in SIDES:
        poly = []
        for (u, v) in open_local:
            _X, _Y, _Z, px, py = project_eye_local(side, u, v, params)
            poly.append((px, py))
        open_clip[side] = poly

    # 按 Z 判遮挡：逐眼采样点比较“鼻体深度”与“笔触点深度”，得到被鼻体挡住的区域
    occluded: dict[int, list] = {}
    for side in SIDES:
        hit = []
        for (u, v) in open_local:
            Xr, Yr, Z, px, py = project_eye_local(side, u, v, params)
            nd = nose_depth.depth_at(Xr, Yr)
            if nd is not None and nd > Z + ep.OCCLUSION_MARGIN:
                hit.append((px, py))
        occluded[side] = list(ep._convex_hull(hit)) if len(hit) >= 3 else []
    occlusion = build_occlusion(params)
    return {
        "params": dict(params),
        "canvas": {"w": CANVAS_W, "h": CANVAS_H, "bg": BG},
        "guides": build_guides(params) if params.get("guides", True) else [],
        "early": early,
        "iris": iris,
        "pupil": pupil,
        "lash": lash,
        "highlight": highlight,
        "open_clip": open_clip,
        "occluded": occluded,
        "nose_hull": occlusion["hull"],
        "occlusion": occlusion,
        "iris_infos": iris_infos,
        "seal": seal_spec(params.get("seal", True)),
        "master_summary": me.summary(master),
    }


# ---------------------------------------------------------------- SVG
def _f(v: float) -> str:
    s = ("%.3f" % v).rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _path_d(points, closed=True) -> str:
    if not points:
        return ""
    s = "M" + "L".join("%s %s" % (_f(x), _f(y)) for x, y in points)
    return s + ("Z" if closed else "")


def _shape_svg(sh: dict) -> str:
    pts = sh["polygon"] if sh["type"] == "ribbon" else sh["points"]
    fill = sh["color"]
    op = _f(sh["opacity"])
    attrs = 'data-id="%s" data-direction="%s" data-layer="%s"' % (
        html.escape(sh["id"], quote=True),
        html.escape(sh.get("direction", ""), quote=True),
        html.escape(sh.get("layer", ""), quote=True),
    )
    return '<path %s d="%s" fill="%s" fill-opacity="%s" fill-rule="nonzero"/>' % (
        attrs, _path_d(pts, True), fill, op)


def _guide_svg(g: dict) -> str:
    d = _path_d(g["points"], False)
    dash = ""
    if g.get("dash"):
        dash = ' stroke-dasharray="%s"' % " ".join(_f(x) for x in g["dash"])
    return ('<path data-guide="%s" d="%s" fill="none" stroke="%s" stroke-opacity="%s" '
            'stroke-width="%s" stroke-linecap="round" stroke-linejoin="round"%s/>') % (
        html.escape(g["id"], quote=True), d, g["color"], _f(g["opacity"]), _f(g["width"]), dash)


def _seal_svg(seal: dict) -> str:
    x0, y0, s = seal["x0"], seal["y0"], seal["size"]
    cx, cy = seal["cx"], seal["cy"]
    lw = s * 0.070
    m = s * 0.27
    # 朱红方印 + 留白“目”形（四条横线 + 两条竖线，全部显式坐标）
    lines = []
    for yy in (y0 + m, cy - s * 0.08, cy + s * 0.08, y0 + s - m):
        lines.append("M%s %sL%s %s" % (_f(x0 + m), _f(yy), _f(x0 + s - m), _f(yy)))
    for xx in (x0 + m, x0 + s - m):
        lines.append("M%s %sL%s %s" % (_f(xx), _f(y0 + m), _f(xx), _f(y0 + s - m)))
    return (
        '<g id="seal" transform="rotate(-2 %s %s)">'
        '<rect x="%s" y="%s" width="%s" height="%s" rx="4" fill="%s" fill-opacity="0.92"/>'
        '<path d="%s" fill="none" stroke="%s" stroke-width="%s" stroke-linecap="round" stroke-linejoin="round"/>'
        '</g>'
    ) % (_f(cx), _f(cy), _f(x0), _f(y0), _f(s), _f(s), seal["color"], "".join(lines),
         seal["glyph"], _f(lw))


def scene_to_svg(scene: dict) -> str:
    p = scene["params"]
    w, h, bg = scene["canvas"]["w"], scene["canvas"]["h"], scene["canvas"]["bg"]
    open_clip = scene["open_clip"]
    nose_hull = scene["nose_hull"]
    out = []
    out.append('<?xml version="1.0" encoding="UTF-8"?>')
    out.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (w, h, w, h))
    out.append('<title>颅球环带投影 · 角色眼睛复用工具</title>')
    out.append('<desc>theta=%s phi=%s roll=%s gaze=(%s,%s)；逐笔显式控制点 + 压感变宽轮廓；几何单位 R=%s。</desc>' % (
        _f(p["theta"]), _f(p["phi"]), _f(p["roll"]), _f(p.get("gaze_x", 0.0)), _f(p.get("gaze_y", 0.0)), _f(ep.R)))
    out.append('<defs>')
    for side in SIDES:
        tag = SIDE_TAG[side]
        out.append('<clipPath id="open-%s"><path d="%s"/></clipPath>' % (tag, _path_d(open_clip[side], True)))
        occ = scene.get("occluded", {}).get(side, [])
        combined = _path_d(open_clip[side], True) + ((" " + _path_d(occ, True)) if len(occ) >= 3 else "")
        out.append('<clipPath id="detail-%s"><path d="%s" clip-rule="evenodd"/></clipPath>' % (tag, combined))
    out.append('</defs>')
    out.append('<rect x="0" y="0" width="%d" height="%d" fill="%s"/>' % (w, h, bg))

    out.append('<g id="aux-guides">')
    for g in scene["guides"]:
        out.append(_guide_svg(g))
    out.append('</g>')

    out.append('<g id="early-contours-and-washes">')
    for sh in scene["early"]:
        out.append(_shape_svg(sh))
    out.append('</g>')

    out.append('<g id="iris-layer">')
    for side in SIDES:
        tag = SIDE_TAG[side]
        out.append('<g id="iris-%s" clip-path="url(#open-%s)">' % (tag, tag))
        for sh in scene["iris"][side]:
            out.append(_shape_svg(sh))
        out.append('</g>')
    out.append('</g>')

    out.append('<g id="occlusion-nose">')
    # 鼻体只覆盖“鼻体在眼之前”的区域：把每只眼在鼻体前方的部分从鼻体形状里挖掉
    nose_d = _path_d(nose_hull, True)
    for side in SIDES:
        nose_d += " " + _path_d(scene["open_clip"][side], True)
        occ = scene.get("occluded", {}).get(side, [])
        if len(occ) >= 3:
            nose_d += " " + _path_d(occ, True)
    out.append('<path data-id="nose_fill" d="%s" fill="%s" fill-opacity="1" clip-rule="evenodd"/>' % (nose_d, NOSE_FILL))
    out.append('<path data-id="nose_wash" d="%s" fill="%s" fill-opacity="0.10" clip-rule="evenodd"/>' % (nose_d, NOSE_WASH))
    for sh in scene["occlusion"]["contours"]:
        out.append(_shape_svg(sh))
    out.append('</g>')

    out.append('<g id="pupil-layer">')
    for side in SIDES:
        tag = SIDE_TAG[side]
        out.append('<g id="pupil-%s" clip-path="url(#detail-%s)">' % (tag, tag))
        for sh in scene["pupil"][side]:
            out.append(_shape_svg(sh))
        out.append('</g>')
    out.append('</g>')

    out.append('<g id="lash-layer">')
    for sh in scene["lash"]:
        out.append(_shape_svg(sh))
    out.append('</g>')

    out.append('<g id="highlight-layer">')
    for side in SIDES:
        tag = SIDE_TAG[side]
        out.append('<g id="highlight-%s" clip-path="url(#detail-%s)">' % (tag, tag))
        for sh in scene["highlight"][side]:
            out.append(_shape_svg(sh))
        out.append('</g>')
    out.append('</g>')

    if scene["seal"].get("enabled", True):
        out.append(_seal_svg(scene["seal"]))
    out.append('</svg>')
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- PNG
def _dashed_line(draw, p0, p1, fill, width, dash):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist <= 0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    idx = 0
    on = True
    while pos < dist:
        seg = min(dash[idx % len(dash)], dist - pos)
        if on and seg > 0:
            a = (p0[0] + ux * pos, p0[1] + uy * pos)
            b = (p0[0] + ux * (pos + seg), p0[1] + uy * (pos + seg))
            draw.line([a, b], fill=fill, width=width)
        pos += seg
        idx += 1
        on = not on


def _scaled(points, ss):
    return [(x * ss, y * ss) for (x, y) in points]


def _draw_shape_png(draw, sh, ss):
    if sh["type"] == "ribbon":
        pts = sh["polygon"]
    else:
        pts = sh["points"]
    if len(pts) < 3:
        return
    draw.polygon(_scaled(pts, ss), fill=_rgba(sh["color"], sh["opacity"]))


def _draw_clipped(base, shape_lists, clip_polys, ss, subtract_poly=None):
    """把若干形状画到 base 的副本上，再用多边形 mask 贴回（保持半透明正确混合）。"""
    w, h = base.size
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    for poly in clip_polys:
        md.polygon(_scaled(poly, ss), fill=255)
    if subtract_poly:
        md.polygon(_scaled(subtract_poly, ss), fill=0)
    layer = base.copy()
    ld = ImageDraw.Draw(layer, "RGBA")
    for sh in shape_lists:
        _draw_shape_png(ld, sh, ss)
    base.paste(layer, (0, 0), mask)
    return base


def scene_to_png(scene: dict, path: str, ss: int = DEFAULT_SS):
    global Image, ImageDraw
    from PIL import Image as _Image, ImageDraw as _ImageDraw
    Image, ImageDraw = _Image, _ImageDraw
    if ss not in (2, 3, 4):
        raise ValueError("超采样倍数只支持 2/3/4")
    w, h, bg = scene["canvas"]["w"], scene["canvas"]["h"], scene["canvas"]["bg"]
    W, H = w * ss, h * ss
    base = Image.new("RGB", (W, H), _rgb(bg))
    draw = ImageDraw.Draw(base, "RGBA")

    # 辅助线
    for g in scene["guides"]:
        col = _rgba(g["color"], g["opacity"])
        lw = max(1, int(round(g["width"] * ss)))
        pts = _scaled(g["points"], ss)
        if g.get("dash"):
            dash = [d * ss for d in g["dash"]]
            seq = pts + ([pts[0]] if g.get("closed") else [])
            for i in range(len(seq) - 1):
                _dashed_line(draw, seq[i], seq[i + 1], col, lw, dash)
        else:
            seq = pts + ([pts[0]] if g.get("closed") else [])
            draw.line(seq, fill=col, width=lw, joint="curve")

    # 早期淡彩与眉眼轮廓
    for sh in scene["early"]:
        _draw_shape_png(draw, sh, ss)

    # 灰虹膜（裁剪到眼框）
    for side in SIDES:
        base = _draw_clipped(base, scene["iris"][side], [scene["open_clip"][side]], ss)
    draw = ImageDraw.Draw(base, "RGBA")

    # 鼻梁遮挡（不透明纸色先盖住虹膜，再叠极淡肤色与轮廓）
    hull = scene["nose_hull"]
    if len(hull) >= 3:
        from PIL import ImageChops
        hull_mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(hull_mask).polygon(_scaled(hull, ss), fill=255)
        fg = Image.new("L", (W, H), 0)
        fg_draw = ImageDraw.Draw(fg)
        for side in SIDES:
            eye = scene["open_clip"][side]
            occ = scene.get("occluded", {}).get(side, [])
            if len(eye) >= 3:
                fg_draw.polygon(_scaled(eye, ss), fill=255)
            if len(occ) >= 3:
                fg_draw.polygon(_scaled(occ, ss), fill=0)
        keep = ImageChops.darker(hull_mask, ImageChops.invert(fg))
        base.paste(_rgb(NOSE_FILL) + (255,), (0, 0), keep)
        base.paste(_rgb(NOSE_WASH) + (255,), (0, 0), keep.point(lambda v: int(v * 0.10)))
        draw = ImageDraw.Draw(base, "RGBA")
    for sh in scene["occlusion"]["contours"]:
        _draw_shape_png(draw, sh, ss)

    # 瞳孔（眼框 - 鼻梁）
    for side in SIDES:
        base = _draw_clipped(base, scene["pupil"][side], [scene["open_clip"][side]], ss,
                             subtract_poly=scene.get("occluded", {}).get(side, []))
    # 睫毛（已在场景阶段按鼻梁/背面拆成可见段）
    draw = ImageDraw.Draw(base, "RGBA")
    for sh in scene["lash"]:
        _draw_shape_png(draw, sh, ss)
    # 高光（眼框 - 鼻梁）
    for side in SIDES:
        base = _draw_clipped(base, scene["highlight"][side], [scene["open_clip"][side]], ss,
                             subtract_poly=scene.get("occluded", {}).get(side, []))

    # 朱红方印
    seal = scene["seal"]
    if seal.get("enabled", True):
        draw = ImageDraw.Draw(base, "RGBA")
        x0, y0, size = seal["x0"] * ss, seal["y0"] * ss, seal["size"] * ss
        draw.rounded_rectangle([x0, y0, x0 + size, y0 + size], radius=4 * ss,
                               fill=_rgba(seal["color"], 0.92))
        lw = max(1, int(round(size * 0.070)))
        m = size * 0.27
        col = _rgba(seal["glyph"], 0.95)
        cx, cy = seal["cx"] * ss, seal["cy"] * ss
        for yy in (y0 + m, cy - size * 0.08, cy + size * 0.08, y0 + size - m):
            draw.line([(x0 + m, yy), (x0 + size - m, yy)], fill=col, width=lw)
        for xx in (x0 + m, x0 + size - m):
            draw.line([(xx, y0 + m), (xx, y0 + size - m)], fill=col, width=lw)
        for xx, yy in ((x0 + m, y0 + m), (x0 + size - m, y0 + m), (x0 + m, y0 + size - m), (x0 + size - m, y0 + size - m)):
            r = lw * 0.5
            draw.ellipse([xx - r, yy - r, xx + r, yy + r], fill=col)

    out = base.resize((w, h), Image.Resampling.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    out.save(path, format="PNG", optimize=True)
    return path


# ---------------------------------------------------------------- 对外入口
def render_files(scene: dict, out_base: str, fmt: str = "both", ss: int = DEFAULT_SS):
    """out_base 不带扩展名；根据 fmt 写 .svg / .png，返回路径列表。"""
    fmt = fmt.lower()
    if fmt not in ("svg", "png", "both"):
        raise ValueError("format 只能是 svg | png | both")
    written = []
    base, ext = os.path.splitext(out_base)
    if ext.lower() in (".svg", ".png"):
        out_base = base
    folder = os.path.dirname(os.path.abspath(out_base))
    if folder:
        os.makedirs(folder, exist_ok=True)
    if fmt in ("svg", "both"):
        p = out_base + ".svg"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(scene_to_svg(scene))
        written.append(p)
    if fmt in ("png", "both"):
        p = out_base + ".png"
        scene_to_png(scene, p, ss=ss)
        written.append(p)
    return written


if __name__ == "__main__":
    demo = build_scene({"theta": 30.0, "phi": 0.0, "roll": 0.0, "gaze_x": 0.0, "gaze_y": 0.0})
    print("scene strokes: early=%d lash=%d iris(p)=%d pupil(p)=%d highlight(p)=%d" % (
        len(demo["early"]), len(demo["lash"]), len(demo["iris"][1]),
        len(demo["pupil"][1]), len(demo["highlight"][1])))
