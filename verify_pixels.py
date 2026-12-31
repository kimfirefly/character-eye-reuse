"""客观核验三层：像素统计 / 鼻梁遮挡占比 / 视线偏移像素证据。
只输出数字，不打印像素明文。纯 numpy + Pillow。
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

VERMILLION = (0xB2, 0x3A, 0x2E)


def _load(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.int16)
    return a, im.size


def analyze(path):
    a, (w, h) = _load(path)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    total = float(w * h)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    vm = (np.abs(r - VERMILLION[0]) < 26) & (np.abs(g - VERMILLION[1]) < 26) & (np.abs(b - VERMILLION[2]) < 26)
    # 宽松朱红判据（内眼角点缀是低透明度混色，纯色匹配会漏）
    red_loose = ((r - g) > 40) & ((r - b) > 40) & (r > 120)
    gm = ((mx - mn) < 18) & (mx >= 70) & (mx <= 185)
    dark = mx < 150
    nb = np.zeros_like(dark, dtype=np.int16)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb += np.roll(np.roll(dark, dy, axis=0), dx, axis=1)
    speck = int((dark & (nb <= 1)).sum())
    runs = []
    for y in range(h):
        row = dark[y].view(np.int8)
        idx = np.flatnonzero(np.diff(np.concatenate(([0], row, [0]))))
        for i in range(0, len(idx) - 1, 2):
            runs.append(int(idx[i + 1] - idx[i]))
    ra = np.array(runs) if runs else np.array([0])
    solid = ra[ra >= 2]
    p50 = float(np.percentile(solid, 50)) if solid.size else 0.0
    p95 = float(np.percentile(solid, 95)) if solid.size else 0.0
    wmin = float(solid.min()) if solid.size else 0.0
    wmax = float(solid.max()) if solid.size else 0.0
    print("== %s  (%dx%d)" % (os.path.basename(path), w, h))
    print("   朱红(纯色±26) %d px (%.4f%%)   朱红(宽松 r-g>40) %d px (%.4f%%)" % (
        int(vm.sum()), 100.0 * int(vm.sum()) / total,
        int(red_loose.sum()), 100.0 * int(red_loose.sum()) / total))
    print("   灰色系 %d px (%.2f%%)   孤立暗像素(做旧斑点代理) %d (%.5f%%)" % (
        int(gm.sum()), 100.0 * int(gm.sum()) / total, speck, 100.0 * speck / total))
    print("   笔触游程宽度 min=%.1f p50=%.1f p95=%.1f max=%.1f (max/min=%.1f -> 起收笔变细)" % (
        wmin, p50, p95, wmax, (wmax / wmin) if wmin else 0.0))


def occlusion_report():
    import eye_proj as ep
    import master_eye as me
    from render import sample_control_points
    opening = me.get_stroke(me.MASTER, me.MASTER["opening_id"])
    local = sample_control_points(opening)
    print("按 Z 判遮挡：同屏幕位置比较“鼻体前表面深度”与“眼笔触深度”")
    print("  θ(°)      近眼 side=-1          远眼 side=+1")
    for th in (0.0, 15.0, 30.0, 45.0):
        depth = ep.NoseDepth(ep.nose_surface(th, 0.0, 0.0))
        row = []
        for side in (-1, 1):
            tot = occ = 0
            for (u, v) in local:
                X, Y, Z = ep.project_point(side * (ep.EYE_X + u), v, th, 0.0)
                tot += 1
                nd = depth.depth_at(X, Y)
                if nd is not None and nd > Z + ep.OCCLUSION_MARGIN:
                    occ += 1
            row.append((occ, tot))
        print("  %5.1f   %3d/%3d = %5.1f%%    %3d/%3d = %5.1f%%" % (
            th, row[0][0], row[0][1], 100.0 * row[0][0] / row[0][1],
            row[1][0], row[1][1], 100.0 * row[1][0] / row[1][1]))
    print("  期望：近眼除 θ=0 时内眼角尖端 2 个共面点外恒为 0%（近眼在镜头前，不该被鼻梁盖）；")
    print("        远眼 15° 起 >0%（鼻梁压住远眼内眼角），45° 约 1/3。" + chr(10) +
          "        深度余量 %.1f 用来把“眼内角与鼻侧共面”的边缘情形排除掉。" % ep.OCCLUSION_MARGIN)


def _iris_centroid(path, half):
    a, (w, h) = _load(path)
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    gm = ((mx - mn) < 18) & (mx >= 70) & (mx <= 185)
    xs = np.arange(w)[None, :]
    ys = np.arange(h)[:, None]
    if half == "L":
        gm = gm & (xs < w / 2)
    else:
        gm = gm & (xs >= w / 2)
    yy, xx = np.nonzero(gm)
    if xx.size == 0:
        return None
    return float(xx.mean()), float(yy.mean()), int(xx.size)


def gaze_shift(base_path, moved_path):
    print("视线偏移像素证据：灰度虹膜质心位移（应两眼同向且等量）")
    out = {}
    for half, lab in (("L", "近/左眼"), ("R", "远/右眼")):
        a = _iris_centroid(base_path, half)
        b = _iris_centroid(moved_path, half)
        d = (b[0] - a[0], b[1] - a[1])
        out[half] = d
        print("  %s: 基准质心 (%.2f, %.2f) px  偏移后 (%.2f, %.2f) px  位移 Δx=%+.2f Δy=%+.2f (n=%d)" % (
            lab, a[0], a[1], b[0], b[1], d[0], d[1], b[2]))
    dl, dr = out["L"], out["R"]
    same_dir = (dl[0] * dr[0] + dl[1] * dr[1]) > 0.0
    diff = (abs(dl[0] - dr[0]), abs(dl[1] - dr[1]))
    print("  两眼同向=%s   两眼等量偏差 |Δx差|=%.2f px |Δy差|=%.2f px" % (same_dir, diff[0], diff[1]))
    return same_dir and diff[0] < 2.0 and diff[1] < 2.0


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "--occlusion":
        occlusion_report()
        return 0
    if len(argv) >= 3 and argv[0] == "--gaze-shift":
        return 0 if gaze_shift(argv[1], argv[2]) else 1
    for p in (argv or sorted(glob.glob("out/*.png"))):
        analyze(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())