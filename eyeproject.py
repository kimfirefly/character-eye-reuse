"""eyeproject.py -- 角色眼睛复用工具 CLI 入口。

示例：
  python eyeproject.py --help
  python eyeproject.py --verify
  python eyeproject.py --theta 30 --format both --out out/
  python eyeproject.py --batch batch_angles.csv --format both --out out/
  python eyeproject.py --batch                 # 使用内置角度表
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

import eye_proj as ep
import master_eye as me
import render
import verify


BUILTIN_BATCH = [
    {"name": "front", "theta": 0.0, "phi": 0.0, "roll": 0.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "turn15", "theta": 15.0, "phi": 0.0, "roll": 0.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "turn30", "theta": 30.0, "phi": 0.0, "roll": 0.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "turn45", "theta": 45.0, "phi": 0.0, "roll": 0.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "pitch_down15", "theta": 0.0, "phi": 15.0, "roll": 0.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "pitch_up15", "theta": 0.0, "phi": -15.0, "roll": 0.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "roll_cw10", "theta": 0.0, "phi": 0.0, "roll": 10.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "roll_ccw10", "theta": 0.0, "phi": 0.0, "roll": -10.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "compound", "theta": 35.0, "phi": 12.0, "roll": -8.0, "gaze_x": 0.0, "gaze_y": 0.0},
    {"name": "compound_gaze", "theta": 35.0, "phi": 12.0, "roll": -8.0, "gaze_x": 0.25, "gaze_y": -0.12},
]


def _safe_name(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", str(name)).strip("_")
    return s or "sample"


def _num_tag(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        n = int(round(v))
        return str(n) if n >= 0 else "m%d" % abs(n)
    return ("%g" % v).replace("-", "m").replace(".", "p")


def _auto_name(theta, phi, roll, gaze_x=0.0, gaze_y=0.0):
    s = "eye_theta%s_phi%s_roll%s" % (_num_tag(theta), _num_tag(phi), _num_tag(roll))
    if abs(gaze_x) > 1e-12 or abs(gaze_y) > 1e-12:
        s += "_gaze%s_%s" % (_num_tag(gaze_x), _num_tag(gaze_y))
    return s


def _to_float(v, what, default=0.0):
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError("%s 不是数值: %r" % (what, v))
    if not math.isfinite(x):
        raise ValueError("%s 必须是有限数: %r" % (what, v))
    return x


def _entry_from_parts(parts, fallback_name="angle"):
    parts = [p.strip() for p in parts if str(p).strip() != ""]
    if not parts:
        raise ValueError("空角度行")
    name = None
    try:
        float(parts[0])
        nums = parts
    except ValueError:
        name = parts[0]
        nums = parts[1:]
    if len(nums) < 1:
        raise ValueError("缺少 theta: %r" % (parts,))
    theta = _to_float(nums[0], "theta")
    phi = _to_float(nums[1] if len(nums) > 1 else 0.0, "phi")
    roll = _to_float(nums[2] if len(nums) > 2 else 0.0, "roll")
    gx = _to_float(nums[3] if len(nums) > 3 else 0.0, "gaze_x")
    gy = _to_float(nums[4] if len(nums) > 4 else 0.0, "gaze_y")
    return {
        "name": name or ("%s_%s" % (fallback_name, _auto_name(theta, phi, roll, gx, gy))),
        "theta": theta, "phi": phi, "roll": roll, "gaze_x": gx, "gaze_y": gy,
    }


def _normalize_entry(item, idx=0):
    if isinstance(item, dict):
        name = item.get("name") or item.get("id") or ("sample_%02d" % (idx + 1))
        return {
            "name": _safe_name(name),
            "theta": _to_float(item.get("theta"), "theta"),
            "phi": _to_float(item.get("phi"), "phi"),
            "roll": _to_float(item.get("roll"), "roll"),
            "gaze_x": _to_float(item.get("gaze_x", item.get("gaze", 0.0)), "gaze_x"),
            "gaze_y": _to_float(item.get("gaze_y", 0.0), "gaze_y"),
        }
    if isinstance(item, (list, tuple)):
        vals = list(item)
        name = None
        if vals and not isinstance(vals[0], (int, float)):
            name = vals.pop(0)
        e = _entry_from_parts(vals, "sample_%02d" % (idx + 1))
        if name:
            e["name"] = _safe_name(name)
        return e
    raise ValueError("无法识别的批量条目: %r" % (item,))


def _load_batch_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for key in ("batch", "angles", "items", "samples"):
                if key in data:
                    data = data[key]
                    break
        if isinstance(data, dict):
            data = [dict(v, name=v.get("name", k)) if isinstance(v, dict) else [k] + list(v) for k, v in data.items()]
        if not isinstance(data, list):
            raise ValueError("批量 JSON 必须是列表或 {name: 参数} 对象")
        return [_normalize_entry(it, i) for i, it in enumerate(data)]
    # CSV / TSV / TXT
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        lines = [ln for ln in sample.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if not lines:
            return []
        delim = "\t" if ("\t" in lines[0] and "," not in lines[0]) else ","
        first = [c.strip().lower() for c in lines[0].split(delim)]
        has_header = ("theta" in first) or (len(first) >= 2 and any(k in first for k in ("name", "phi", "roll", "gaze_x", "gaze_y")))
        out = []
        if has_header:
            reader = csv.DictReader(f, delimiter=delim)
            for i, row in enumerate(reader):
                row = {(k or "").strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
                if not any((v or "").strip() for v in row.values()):
                    continue
                out.append(_normalize_entry(row, i))
        else:
            for i, row in enumerate(csv.reader(f, delimiter=delim)):
                if not row or not any(c.strip() for c in row) or row[0].lstrip().startswith("#"):
                    continue
                out.append(_entry_from_parts(row, "sample_%02d" % (i + 1)))
        return out


def parse_batch(spec):
    if spec is None:
        return []
    s = str(spec).strip()
    if s.lower() in ("", "builtin", "all", "presets", "__builtin__"):
        return [dict(e) for e in BUILTIN_BATCH]
    if os.path.isfile(s):
        entries = _load_batch_file(s)
    else:
        entries = []
        for i, row in enumerate(s.split(";")):
            if not row.strip():
                continue
            parts = [p for p in re.split(r"[:,]", row) if p.strip() != ""]
            entries.append(_entry_from_parts(parts, "sample_%02d" % (i + 1)))
    for e in entries:
        e["name"] = _safe_name(e["name"])
    if not entries:
        raise ValueError("批量角度表为空")
    return entries


def _parse_target(text):
    if text is None:
        return None
    parts = [p.strip() for p in text.replace("，", ",").split(",")]
    if len(parts) != 3:
        raise ValueError("--target 需要三个数：x,y,z")
    vals = tuple(_to_float(p, "target") for p in parts)
    return vals


def _base_for_single(out, theta, phi, roll, gx, gy, suffix=""):
    ext = os.path.splitext(out)[1].lower()
    if ext in (".svg", ".png"):
        return out[:-4] + suffix
    # 目录（无论是否存在）
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, _auto_name(theta, phi, roll, gx, gy) + suffix)


def _params_for(entry, target=None):
    return {
        "theta": entry["theta"], "phi": entry["phi"], "roll": entry["roll"],
        "gaze_x": entry["gaze_x"], "gaze_y": entry["gaze_y"],
        "target": target,
    }


def build_parser():
    p = argparse.ArgumentParser(
        prog="eyeproject.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="角色眼睛复用工具：正面单眼母版 + 颅球环带投影 -> 带笔触方向与压感的 SVG/PNG。",
        epilog=(
            "示例:\n"
            "  python eyeproject.py --verify\n"
            "  python eyeproject.py --theta 30 --format both --out out/\n"
            "  python eyeproject.py --theta 35 --phi 12 --roll -8 --gaze-x 0.25 --gaze-y -0.12 --out out/compound_custom\n"
            "  python eyeproject.py --batch batch_angles.csv --format both --out out/\n"
            "  python eyeproject.py --batch            # 内置 10 个角度（含正面/15/30/45/俯仰±15/侧倾±10/复合）\n"
            "  python eyeproject.py --batch \"front:0:0:0;turn30:30:0:0;turn45:45:0:0\" --out out/inline/\n"
            "\n"
            "参数口径: theta 向右转为正；phi 低头为正；roll 画面内顺时针为正；gaze_x/gaze_y 是\n"
            "平行视线方向 N=normalize((gaze_x, gaze_y, 1))，默认 (0,0) 即 N=(0,0,1) 注视镜头。\n"
            "--out 在单角度模式下若无 .svg/.png 后缀视为输出目录（文件名自动生成）；\n"
            "批量模式下 --out 始终视为目录，文件名取角度表里的 name。\n"
        ),
    )
    p.add_argument("--theta", type=float, default=None, help="水平转角（度），右转为正；默认 0（仅未给 --batch/--verify 时）")
    p.add_argument("--phi", type=float, default=0.0, help="俯仰角（度），低头为正；默认 0")
    p.add_argument("--roll", type=float, default=0.0, help="侧倾角（度），画面顺时针为正；默认 0")
    p.add_argument("--gaze-x", type=float, default=0.0, help="平行视线 N 的 x 分量分子，N=normalize((gx,gy,1))；默认 0")
    p.add_argument("--gaze-y", type=float, default=0.0, help="平行视线 N 的 y 分量分子；默认 0")
    p.add_argument("--target", default=None, help="可选：复合角目标点 T=x,y,z（画面坐标），传入后按 N=(T-C)/|T-C| 独立计算每眼")
    p.add_argument("--out", default="out", help="输出目录（或带 .svg/.png 后缀的单文件基名）；默认 out")
    p.add_argument("--format", choices=("svg", "png", "both"), default="both", help="输出格式；默认 both")
    p.add_argument("--ss", type=int, choices=(2, 3, 4), default=render.DEFAULT_SS, help="PNG 超采样倍数 2/3/4；默认 4")
    p.add_argument("--batch", nargs="?", const="__builtin__", default=None,
                   help="批量角度表：可省略参数用内置表；或 CSV/JSON/分号行内表（name:theta:phi:roll:gx:gy）")
    p.add_argument("--guides", choices=("on", "off"), default="on",
                   help="辅助线（颅球/眼高线/眼框）是否出图；默认 on")
    p.add_argument("--seal", choices=("on", "off"), default="on",
                   help="朱红方印是否出图；默认 on")
    p.add_argument("--verify", action="store_true", help="运行几何数值自检并打印数值表（可与出图同时使用）")
    p.add_argument("--list-presets", action="store_true", help="打印内置批量角度表后退出")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for e in BUILTIN_BATCH:
            print("%-16s theta=%6.2f phi=%6.2f roll=%6.2f gaze=(%.2f,%.2f)" % (
                e["name"], e["theta"], e["phi"], e["roll"], e["gaze_x"], e["gaze_y"]))
        return 0

    do_verify = bool(args.verify)
    has_batch = args.batch is not None
    has_single = (args.theta is not None)
    if not do_verify and not has_batch and not has_single:
        # 默认给正面，避免空跑
        has_single = True
        args.theta = 0.0
    if not do_verify and not has_batch and not has_single:
        parser.print_help()
        return 0

    if do_verify:
        ok = verify.verify_all()
        if not ok:
            print("自检失败，停止出图。", file=sys.stderr)
            return 1
        if not has_batch and not has_single:
            return 0

    try:
        target = _parse_target(args.target)
        if has_single and not has_batch:
            entry = {
                "name": (_auto_name(args.theta, args.phi, args.roll, args.gaze_x, args.gaze_y)
                         + ("" if args.guides == "on" else "_noguide")
                         + ("" if args.seal == "on" else "_noseal")),
                "theta": _to_float(args.theta, "theta"),
                "phi": _to_float(args.phi, "phi"),
                "roll": _to_float(args.roll, "roll"),
                "gaze_x": _to_float(args.gaze_x, "gaze_x"),
                "gaze_y": _to_float(args.gaze_y, "gaze_y"),
            }
            entries = [entry]
        else:
            entries = parse_batch(args.batch)
            for e in entries:
                if args.out and os.path.splitext(args.out)[1].lower() in (".svg", ".png"):
                    raise ValueError("批量模式的 --out 必须是目录，不能带 .svg/.png 后缀")
    except Exception as exc:
        parser.error(str(exc))

    written_all = []
    for i, entry in enumerate(entries):
        params = _params_for(entry, target=target)
        params["guides"] = (args.guides == "on")
        params["seal"] = (args.seal == "on")
        try:
            scene = render.build_scene(params)
        except Exception as exc:
            print("构建场景失败 [%s]: %s" % (entry["name"], exc), file=sys.stderr)
            return 2
        if has_batch and not has_single:
            out_dir = args.out
            os.makedirs(out_dir, exist_ok=True)
            base = os.path.join(out_dir, _safe_name(entry["name"]))
        else:
            base = _base_for_single(args.out, entry["theta"], entry["phi"], entry["roll"], entry["gaze_x"], entry["gaze_y"],
                                  suffix=("" if args.guides == "on" else "_noguide")
                                        + ("" if args.seal == "on" else "_noseal"))
        try:
            written = render.render_files(scene, base, fmt=args.format, ss=args.ss)
        except Exception as exc:
            print("写出失败 [%s]: %s" % (entry["name"], exc), file=sys.stderr)
            return 3
        written_all.extend(written)
        print("WROTE [%s] %s" % (entry["name"], ", ".join(written)))

    print("完成: %d 个样张，共 %d 个文件；theta=%.2f phi=%.2f roll=%.2f gaze=(%.3f,%.3f)" % (
        len(entries), len(written_all), args.theta if (has_single and not has_batch) else 0.0,
        args.phi if (has_single and not has_batch) else 0.0,
        args.roll if (has_single and not has_batch) else 0.0,
        args.gaze_x if (has_single and not has_batch) else 0.0,
        args.gaze_y if (has_single and not has_batch) else 0.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
