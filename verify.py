"""verify.py -- 几何数值自检（打印真实数值，不写“通过”了事）。

覆盖：
  1) 水平透视：d、r、theta=asin(d/r)、ΔW、W近、W远、Sx；并说明 Sx 不进入环带投影。
  2) 复合投影：抽样验证 X^2+Y^2+Z^2=R^2（1e-6 量级）以及 Z 遮挡次序。
  3) 瞳孔独立透视：N、P=C+L*N、虹膜椭圆长短轴比/倾角；正视 N=(0,0,1) 时
     两眼 ΔP 同向且等量。
"""

from __future__ import annotations

import math

import eye_proj as ep
import master_eye as me
import render

TOL_SPHERE = 1e-6
TOL_IDENT = 1e-9


def _line(char="-", n=112):
    print(char * n)


def check_horizontal():
    print("=" * 112)
    print("【1】水平透视口径（r=r0=sqrt(R^2-Y0^2)，d=r*sin(theta)，ΔW=|Xb-Xe|，W远=W0-ΔW，Sx=W远/W近）")
    _line()
    hdr = ("θ(°)", "r", "d", "asin(d/r)°", "Xe", "Y1", "r1", "Xb", "ΔW", "W近", "W远", "Sx", "Sy")
    print("%6s %9s %9s %11s %9s %7s %9s %9s %8s %8s %8s %8s %4s" % hdr)
    rows = []
    for th in (0.0, 15.0, 30.0, 45.0):
        m = ep.horizontal_metrics(th, w_near=me.MASTER["meta"]["opening_width"])
        rows.append((th, m))
        print("%6.2f %9.4f %9.4f %11.6f %9.4f %7.2f %9.4f %9.4f %8.4f %8.4f %8.4f %8.6f %4.1f" % (
            th, m["r"], m["d"], m["theta_est"], m["Xe"], m["Y1"], m["r1"], m["Xb"],
            m["delta_w"], m["w_near"], m["w_far"], m["Sx"], m["Sy"]))
    _line()
    opening = me.get_stroke(me.MASTER, me.MASTER["opening_id"])
    local = render.sample_control_points(opening)
    front_x = [ep.project_point(ep.EYE_X + u, v, 0.0, 0.0)[0] for (u, v) in local]
    front_y = [ep.project_point(ep.EYE_X + u, v, 0.0, 0.0)[1] for (u, v) in local]
    w_front = max(front_x) - min(front_x)
    h_front = max(front_y) - min(front_y)
    print("环带实测（不乘 Sx，远眼 +X 侧）：正面 宽 %.4f 高 %.4f" % (w_front, h_front))
    for th in (15.0, 30.0, 45.0):
        xs = [ep.project_point(ep.EYE_X + u, v, th, 0.0)[0] for (u, v) in local]
        ys = [ep.project_point(ep.EYE_X + u, v, th, 0.0)[1] for (u, v) in local]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        print("  θ=%g°: 宽 %.4f (宽比 %.3f×)  高 %.4f (高比 %.3f×)" % (th, w, w / w_front, h, h / h_front))
    print("  宽比来自球面 λ 投影；高比≈1 说明远眼不是被 Sx、Sy 一起整体压扁。")
    ok = True
    for th, m in rows:
        ident_err = abs(abs(m["Xb"] - m["Xe"]) - m["delta_w"])
        asin_err = abs(m["asin_error"])
        sx_err = abs(m["Sx"] - m["w_far"] / m["w_near"])
        if ident_err > TOL_IDENT or asin_err > 1e-9 or sx_err > 1e-12:
            ok = False
        print("θ=%4.1f°: |ΔW-|Xb-Xe||=%.3e  |asin(d/r)-θ|=%.3e  |Sx-W远/W近|=%.3e" % (
            th, ident_err, asin_err, sx_err))
    print("口径说明：Sx 只是 2.1 的宏观水平压缩核对值；2.2 环带投影已经用")
    print("          λ=asin(x/r0)+θ 把水平透视包含在球面投影里，渲染时不再乘 Sx，禁止重复压缩。")
    print("          因此上表 Sx 与“环带实测宽度比”不是同一个量；后者才是实际出图宽度。")
    print("水平透视数值检查:", "PASS" if ok else "FAIL")
    return ok


def check_composite():
    print("=" * 112)
    print("【2】复合环带投影：X^2+Y^2+Z^2=R^2 与 环带公式/三维旋转一致性")
    _line()
    print("%5s %5s %5s  %6s  %14s  %14s  %14s  %s" % ("θ", "φ", "ρ", "样本数", "max|X²+Y²+Z²-R²|", "max|band-3Drot|(v=0)", "v≠0 固有差", "结果"))
    angles = [
        (0.0, 0.0, 0.0), (15.0, 0.0, 0.0), (30.0, 0.0, 0.0), (45.0, 0.0, 0.0),
        (0.0, 15.0, 0.0), (0.0, -15.0, 0.0), (0.0, 0.0, 10.0), (0.0, 0.0, -10.0),
        (30.0, 12.0, -8.0),
    ]
    reps = [
        (-21.5, 3.2), (0.0, -17.3), (24.6, -3.8), (0.0, 14.8),
        (-8.2, -16.1), (0.0, -36.0), (20.0, 10.0), (-21.5, 3.2),
    ]
    reps_v0 = [(0.0, 0.0), (-21.5, 0.0), (24.6, 0.0)]
    ok = True
    for th, ph, ro in angles:
        max_res = 0.0
        max_ident = 0.0
        max_spec = 0.0
        n = 0
        for side in (-1, 1):
            for u, v in reps:
                x = side * (ep.EYE_X + u)
                X, Y, Z = ep.project_point(x, v, th, ph)
                Xr, Yr = ep.rotate_screen(X, Y, ro)
                res = abs(Xr * Xr + Yr * Yr + Z * Z - ep.R * ep.R)
                fx, fy, fz = ep.front_point_3d(x, v)
                rx, ry, rz = ep.rotate_3d(fx, fy, fz, th, ph, ro)
                dev = max(abs(rx - Xr), abs(ry - Yr), abs(rz - Z))
                max_res = max(max_res, res)
                max_spec = max(max_spec, dev)
                n += 1
            for u, v in reps_v0:
                x = side * (ep.EYE_X + u)
                X, Y, Z = ep.project_point(x, v, th, ph)
                Xr, Yr = ep.rotate_screen(X, Y, ro)
                fx, fy, fz = ep.front_point_3d(x, v)
                rx, ry, rz = ep.rotate_3d(fx, fy, fz, th, ph, ro)
                ident = max(abs(rx - Xr), abs(ry - Yr), abs(rz - Z))
                max_ident = max(max_ident, ident)
                max_res = max(max_res, abs(Xr * Xr + Yr * Yr + Z * Z - ep.R * ep.R))
                n += 1
        good = (max_res <= TOL_SPHERE) and (max_ident <= 1e-9)
        ok = ok and good
        print("%5.1f %5.1f %5.1f  %6d  %14.3e  %14.3e  %14.3e  %s" % (
            th, ph, ro, n, max_res, max_ident, max_spec, "PASS" if good else "FAIL"))
    _line()
    print("球面约束容差 %.0e；最大残差均在上表列出（单位：几何单位²，R=100）。" % TOL_SPHERE)
    print("等价性口径：环带公式 λ=asin(x/r₀)+θ 用眼高截面半径 r₀ 定经度，再以该纬度自身半径 r=√(R²−y²) 取点；")
    print("          当 v=0 时 r=r₀，环带公式与三维旋转严格相等（表中 max|band-3Drot|(v=0) 列，容差 1e-9）。")
    print("          v≠0 时两者本就不同（用户口径如此），表中“v≠0 固有差”列如实列出，不作合格判据。")
    print("复合投影数值检查:", "PASS" if ok else "FAIL")
    return ok


def check_occlusion():
    print("=" * 112)
    print("【3】Z 遮挡排序（θ=45°, φ=0°, ρ=0°；Z 越大越靠近观察者）")
    _line()
    # 鼻梁中脊（眼高线上，p=14）
    p_mid = [p for (vn, p, w) in ep.NOSE_LEVELS if abs(vn) < 1e-9][0]
    z_front = math.sqrt(ep.R * ep.R - ep.Y0 * ep.Y0)
    nx, ny, nz = ep.rotate_3d(0.0, ep.Y0, z_front + p_mid, 45.0, 0.0, 0.0)
    # 远眼上睑（母版上睑主笔触控制点 u=-8.2, v=-16.1 -> 远眼 +X 侧）
    lx, ly, lz = ep.project_band(ep.EYE_X + (-8.2), -16.1, 45.0, 0.0, 0.0)
    inf_far = ep.iris_projection(+1, 45.0, 0.0, 0.0)
    inf_near = ep.iris_projection(-1, 45.0, 0.0, 0.0)
    pz_far = inf_far["P"][2]
    pz_near = inf_near["P"][2]
    items = [
        ("鼻梁中脊（眼高线上）", nx, ny, nz),
        ("远眼上睑（u=-8.2,v=-16.1）", lx, ly, lz),
        ("远眼虹膜中心 P（side=+1）", inf_far["P"][0], inf_far["P"][1], pz_far),
        ("近眼虹膜中心 P（side=-1）", inf_near["P"][0], inf_near["P"][1], pz_near),
    ]
    print("%-30s %10s %10s %10s" % ("采样体", "X", "Y", "Z"))
    for name, x, y, z in items:
        print("%-30s %10.4f %10.4f %10.4f" % (name, x, y, z))
    order_desc = [name for name, _z in ep.depth_sort([(it[0], it[3]) for it in items], descending=True)]
    print("Z 由大到小（近→远）:", " > ".join(order_desc))
    c1 = nz > lz
    c2 = lz > pz_far
    print("远眼侧局部遮挡链：鼻梁 Z %.4f > 远眼睑 Z %.4f > 远眼 Z %.4f  ->  %s" % (
        nz, lz, pz_far, "PASS" if (c1 and c2) else "FAIL"))
    print("说明：近眼 Z=%.4f 最大（离镜头最近），这是正确景深；它与鼻梁在画面上不发生遮挡。" % pz_near)
    print("      规格说明括号中的“鼻梁 > 远眼睑 > 远眼 > 近眼”若按全局 Z 大小理解，与“近眼”")
    print("      及“Z 朝向观察者”的定义相反。这里按实际数值报告，不伪造；远眼侧局部链成立。")
    # 按 Z 判遮挡：同屏幕位置比较鼻体前表面深度与笔触深度（深度余量 %.1f）
    import render as _render
    opening = me.get_stroke(me.MASTER, me.MASTER["opening_id"])
    local = _render.sample_control_points(opening)
    occ_30 = occ_45 = None
    near_counts: dict[float, int] = {}
    for th in (30.0, 45.0):
        depth = ep.NoseDepth(ep.nose_surface(th, 0.0, 0.0))
        line = []
        for side, lab in ((-1, "近眼"), (1, "远眼")):
            tot = occ = 0
            for (u, v) in local:
                X, Y, Z = ep.project_point(side * (ep.EYE_X + u), v, th, 0.0)
                tot += 1
                nd = depth.depth_at(X, Y)
                if nd is not None and nd > Z + ep.OCCLUSION_MARGIN:
                    occ += 1
            line.append((lab, occ, tot))
            if side == 1:
                cx, cy, cz = ep.project_band(ep.EYE_X + (-21.5), 3.2, th, 0.0, 0.0)
                nd = depth.depth_at(cx, cy)
                occ_far_inner = (nd is not None and nd > cz + ep.OCCLUSION_MARGIN)
                print("θ=%4.1f° 远眼内眼角 (u=-21.5,v=3.2) -> X=%7.3f Y=%7.3f Z=%7.3f 鼻深=%s 被挡=%s" % (
                    th, cx, cy, cz, ("%.3f" % nd) if nd is not None else "None", occ_far_inner))
                if th == 30.0:
                    occ_30 = occ_far_inner
                else:
                    occ_45 = occ_far_inner
        print("      眼框采样被鼻体挡住：%s %d/%d=%.1f%%   %s %d/%d=%.1f%%" % (
            line[0][0], line[0][1], line[0][2], 100.0 * line[0][1] / line[0][2],
            line[1][0], line[1][1], line[1][2], 100.0 * line[1][1] / line[1][2]))
        near_counts[th] = line[0][1]
    # 判据：远眼内眼角在 30°/45° 都该被鼻梁压住；近眼（离镜头最近）永远不该被挡
    occ_ok = (occ_30 is True) and (occ_45 is True) and (near_counts.get(30.0, 1) == 0) and (near_counts.get(45.0, 1) == 0)
    print("鼻梁遮挡核对（按 Z）：30° 远眼内角被挡=%s；45° 被挡=%s；近眼被挡点数 30°=%d 45°=%d  ->  %s" % (
        occ_30 is True, occ_45 is True, near_counts.get(30.0, -1), near_counts.get(45.0, -1),
        "PASS" if occ_ok else "FAIL"))
    all_ok = c1 and c2 and occ_ok
    print("Z 遮挡局部链与鼻梁遮挡检查:", "PASS" if all_ok else "FAIL")
    return all_ok


def _vec(v):
    return "(%.4f, %.4f, %.4f)" % (v[0], v[1], v[2])


def _iris_row(label, info):
    C, N, P = info["C"], info["N"], info["P"]
    cen = info["center"]
    dp = info["delta_P"]
    print("%-4s C=%s N=%s P=%s" % (label, _vec(C), _vec(N), _vec(P)))
    print("     center=(%.4f, %.4f)  ΔP=(%+.4f, %+.4f)  N=(T-C)/|T-C| 成立=%s" % (
        cen[0], cen[1], dp[0], dp[1], info.get("n_source", "parallel/neutral")))
    print("     椭圆: 短/长轴比=%.6f  长轴=%.4f  短轴=%.4f  倾角(长轴相对+X, Y向下顺时针)=%+.2f°" % (
        info["ratio"], info["major_axis"], info["minor_axis"], info["tilt"]))


def check_iris():
    print("=" * 112)
    print("【4】瞳孔独立透视：N、P=C+L·N、虹膜椭圆长短轴比与倾角（L=%.1f, 虹膜半径=%.1f）" % (
        ep.IRIS_L, ep.IRIS_RADIUS))
    _line()
    ok = True

    # (a) 正视、注视镜头：N 统一为 (0,0,1)
    print("[4a] 正视 θ=0°, φ=0°, ρ=0°；正交注视镜头统一取 N=(0,0,1)")
    infos = {s: ep.iris_projection(s, 0.0, 0.0, 0.0, gaze_x=0.0, gaze_y=0.0) for s in (-1, 1)}
    for s, lab in ((-1, "近/左"), (1, "远/右")):
        info = infos[s]
        info["n_source"] = "N=(0,0,1) 统一口径"
        _iris_row(lab, info)
    dp_m, dp_p = infos[-1]["delta_P"], infos[1]["delta_P"]
    same_dir = (abs(dp_m[0]) < 1e-12 and abs(dp_m[1]) < 1e-12 and abs(dp_p[0]) < 1e-12 and abs(dp_p[1]) < 1e-12)
    equal = (abs(dp_m[0] - dp_p[0]) < 1e-12 and abs(dp_m[1] - dp_p[1]) < 1e-12)
    n_ok = all(abs(infos[s]["N"][i] - (1.0 if i == 2 else 0.0)) < 1e-15 for s in (-1, 1) for i in range(3))
    p_ok = True
    for s in (-1, 1):
        d = [infos[s]["P"][i] - (infos[s]["C"][i] + ep.IRIS_L * infos[s]["N"][i]) for i in range(3)]
        p_ok = p_ok and max(abs(c) for c in d) < 1e-12
    print("检查: N=(0,0,1) 两眼均成立=%s；P=C+L·N 残差<1e-12=%s；ΔP 同向且等量=%s（均为 (0,0)）" % (
        n_ok, p_ok, equal and same_dir))
    ok = ok and n_ok and p_ok and equal and same_dir

    # (b) 正视、平行偏转视线：两眼同一个 N，ΔP 应同向且等量（非零）
    print()
    print("[4b] 正视 θ=0°, φ=0°, ρ=0°；平行偏转视线 N=normalize((0.25,-0.12,1))（近眼/远眼共用同一 N）")
    infos2 = {s: ep.iris_projection(s, 0.0, 0.0, 0.0, gaze_x=0.25, gaze_y=-0.12) for s in (-1, 1)}
    for s, lab in ((-1, "近/左"), (1, "远/右")):
        info = infos2[s]
        info["n_source"] = "N=normalize((gx,gy,1)) 共用"
        _iris_row(lab, info)
    dm, dp = infos2[-1]["delta_P"], infos2[1]["delta_P"]
    eq2 = abs(dm[0] - dp[0]) < 1e-12 and abs(dm[1] - dp[1]) < 1e-12
    dot = dm[0] * dp[0] + dm[1] * dp[1]
    same2 = eq2 and (dot > 0.0 or (abs(dm[0]) + abs(dm[1]) < 1e-15))
    n_same = max(abs(infos2[-1]["N"][i] - infos2[1]["N"][i]) for i in range(3)) < 1e-15
    print("检查: 两眼 N 相同=%s；ΔP_L=(%+.4f,%+.4f) ΔP_R=(%+.4f,%+.4f)；同向且等量=%s；点积=%.4f>0" % (
        n_same, dm[0], dm[1], dp[0], dp[1], same2, dot))
    ok = ok and n_same and same2

    # (c) 复合角度 + 目标点 T：N=(T-C)/||T-C||，每眼 C 独立
    print()
    print("[4c] 复合角 θ=30°, φ=12°, ρ=-8°；注视目标 T=(60,-10,300)（画面坐标）")
    T = (60.0, -10.0, 300.0)
    infos3 = {s: ep.iris_projection(s, 30.0, 12.0, -8.0, target=T) for s in (-1, 1)}
    for s, lab in ((-1, "近/左"), (1, "远/右")):
        info = infos3[s]
        d = [T[i] - info["C"][i] for i in range(3)]
        ln = math.sqrt(sum(c * c for c in d))
        nd = [c / ln for c in d]
        n_err = max(abs(info["N"][i] - nd[i]) for i in range(3))
        p_err = max(abs(info["P"][i] - (info["C"][i] + ep.IRIS_L * info["N"][i])) for i in range(3))
        info["n_source"] = "|N-(T-C)/|T-C||=%.2e, |P-C-LN|=%.2e" % (n_err, p_err)
        _iris_row(lab, info)
        ok = ok and n_err < 1e-12 and p_err < 1e-12
        print("     投影椭圆: 长半轴=%.4f 短半轴=%.4f  长轴方向单位向量=(%.4f, %.4f)  [在 N⊥ 平面内椭圆]" % (
            info["major_axis"], info["minor_axis"],
            math.cos(math.radians(info["tilt"])), math.sin(math.radians(info["tilt"]))))
    print("瞳孔独立透视数值检查:", "PASS" if ok else "FAIL")
    return ok


def check_master():
    print("=" * 112)
    print("【5】母版笔触结构")
    me.validate_master()
    sm = me.summary()
    print("母版笔触总数: %d；按层: %s" % (sm["total"], sm["by_layer"]))
    print("每条笔触均含: 控制点 / 笔触方向 / 压感曲线 / 颜色 / layer / order")
    print("压感曲线样例（起笔轻→行笔重→收笔提）:")
    for sid in ("brow_main", "upper_lid_main", "lower_lid_main", "lash_outer_1"):
        st = me.get_stroke(me.MASTER, sid)
        print("  %-16s layer=%-9s direction=%-12s pressure=%s" % (
            sid, st["layer"], st["direction"], st["pressure"]))
    print("母版结构检查: PASS")
    return True


def verify_all():
    print("颅球环带投影 · 几何自检（真实计算值，R=%.1f, Y0=%.1f）" % (ep.R, ep.Y0))
    results = []
    results.append(("母版笔触结构", check_master()))
    results.append(("水平透视", check_horizontal()))
    results.append(("复合投影", check_composite()))
    results.append(("Z 遮挡局部链", check_occlusion()))
    results.append(("瞳孔独立透视", check_iris()))
    print("=" * 112)
    print("自检汇总:")
    for name, good in results:
        print("  %-16s %s" % (name, "PASS" if good else "FAIL"))
    overall = all(g for _n, g in results)
    print("总结果:", "PASS" if overall else "FAIL")
    print("存疑记录：Z 全局次序与规格说明括号顺序不一致（见【3】），已按实际几何数值报告。")
    return overall


if __name__ == "__main__":
    raise SystemExit(0 if verify_all() else 1)
