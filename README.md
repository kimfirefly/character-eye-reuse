# Character Eye Reuse (cranium-band projection)

Reuse one hand-drawn front-facing eye across head rotations, pitches and rolls.

A single "master eye" stroke set is projected onto a unified cranium sphere as a **band**
(the band between the front eye and the far eye on that sphere), so both eyes stay geometrically
consistent at any angle. Output is SVG or PNG with stroke direction and pressure preserved.

**No AI image generation, no auto-tracing, no auto-beautify, no network calls.**
Every stroke is an explicit set of control points, direction and pressure curve in `master_eye.py`.

Chinese version: [README.zh.md](README.zh.md)

## Files

| File | Role |
|---|---|
| `eye_proj.py` | Projection core (pure standard library): cranium sphere, band sampling, lambda/phi projection, roll, Z ordering, independent pupil projection, nose front-surface depth map |
| `master_eye.py` | The procedurally hand-written master eye stroke set (51 strokes: control points, direction, pressure curve, colour, layer, order) |
| `render.py` | Scene parsing and rendering: SVG written as plain text; PNG via Pillow 4x supersampling + LANCZOS downscale |
| `eyeproject.py` | CLI: single angle / batch / self-check |
| `verify.py` | Numeric self-check: horizontal perspective, compound sphere constraint, Z occlusion, independent pupil projection, master structure |
| `verify_pixels.py` | Pixel-level verification: colour statistics, ageing-spot proxy, stroke pressure, nose occlusion ratio, gaze-shift centroid |
| `batch_angles.csv` | Batch table with 10 sample angles |

## Requirements

- Python 3.9+ (developed and verified on 3.12)
- **Standard library only** for geometry, SVG output and every self-check
- **Pillow** is needed only for PNG output (imported lazily); SVG output needs no third-party package

## Usage

```bash
python eyeproject.py --theta 30 --out out/eye30
python eyeproject.py --batch batch_angles.csv --out out
python eyeproject.py --verify          # numeric self-check, exit code 0 on success
```

`--guides off` hides the helper lines, `--seal off` hides the red seal; generated file names then
carry the `_noguide_noseal` suffix.

## Verification summary

`python eyeproject.py --verify` runs five numeric checks and exits 0 when all of them pass:

| Check | Result |
|---|---|
| Master stroke structure | PASS |
| Horizontal perspective | PASS |
| Compound projection | PASS |
| Z-order local occlusion chain | PASS |
| Independent pupil perspective | PASS |

Measured numbers from the verification run:

- Occlusion is decided by **depth at the same screen position**, not by the screen-space convex hull:
  the near eye is 0% occluded at 15°/30°/45°; the far eye is occluded 8.3% (15°), 13.2% (30°), 34.0% (45°).
- A parallel gaze shift moves both irises in the same direction (delta x = +7.22 / +7.44 px,
  delta y = -3.06 px); the two eyes differ by only 0.21 px in |delta x|, i.e. no mirroring.
- Reproducibility: two runs with identical parameters produce identical SVG and PNG
  (SHA-256 prefix `79274912a9d31b3a` / `5fd099ba2146ed6d`).
- Pixel statistics at 960x680: red 0.186% (seal) plus the inner-corner red dot; grey tones 0.79%-1.08%;
  isolated dark pixels 0.0092%-0.0100% (no ageing spots); stroke run width min 2 / p50 6 / max 82-87.

Sample renders for 10 angles (front, +/-15°, 30°, 45°, +/-15° pitch, +/-10° roll, compound, compound + gaze)
are generated locally into `out/` (git-ignored) and are not shipped in this repository.

## Known issues

- The global Z ordering contradicts the wording of the original internal spec; the tool reports real
  geometric numbers instead of assuming an order. See section 5.4 of the Chinese README.
- At 45° the far eye narrows naturally (the band width is about 0.44x the frontal width); vertical
  curvature follows the latitude line.
- Beyond roughly +/-60° of head turn, back-facing band points appear; the sample set covers 45° only.
- The nose placeholder is a hand-authored vertical profile (`NOSE_LEVELS`) used for reproducible
  occlusion, not an anatomical mesh.
- Not implemented: pupil zoom/focus, per-eye gaze targets, texture maps. This tool does geometry reuse
  and per-stroke rendering only.
- `eye_proj.py` was once overwritten by a mistargeted write and rebuilt from the numeric self-check
  output of the pre-incident run; the rebuilt module matches the earlier measured values to 4 decimal places.

## License

MIT
