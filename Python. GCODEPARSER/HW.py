from gcodeparser import GcodeParser
from pathlib import Path
import numpy as np, cv2 as cv
import re

LAYER_RE = re.compile(r'\bLAYER\s*:\s*(\d+)', re.IGNORECASE)
TYPE_RE  = re.compile(r'\bTYPE\s*:\s*(.+)', re.IGNORECASE)


def rasterize_layer(segments, bed_w=220.0, bed_h=220.0, scale=8.0, nozzle=0.4, out_png=None):
    img = np.zeros((int(bed_h*scale), int(bed_w*scale)), np.uint8)
    line_w = max(1, int(round(nozzle*scale)))
    def to_px(pt):
        x_mm, y_mm = pt
        return (int(round(x_mm*scale)), int(round((bed_h - y_mm)*scale)))
    for (p0, p1) in segments:
        # clamp to bed
        x0,y0 = max(0,min(p0[0],bed_w)), max(0,min(p0[1],bed_h))
        x1,y1 = max(0,min(p1[0],bed_w)), max(0,min(p1[1],bed_h))
        cv.line(img, to_px((x0,y0)), to_px((x1,y1)), 255, line_w, cv.LINE_8)
    if out_png: cv.imwrite(out_png, img)
    return img

def _extract_words_and_comment(line):
    """
    Return (words, comment) for:
      - gcodeparser GcodeLine (command/params/comment),
      - gcodeparser Line (words/comment), or
      - plain string.
    words => dict like {'G':90,'X':50.0,'Y':25.0,'E':0.8,...}
    """
    # Case A: gcodeparser GcodeLine (has .command/.params/.comment)
    if hasattr(line, "command") and hasattr(line, "params"):
        words = {}
        # command is a tuple like ('G', 90) or ('M', 82), or None for pure-comment lines
        cmd = getattr(line, "command", None)
        if cmd and len(cmd) == 2:
            letter, val = cmd
            try:
                words[str(letter).upper()] = float(val)
            except (TypeError, ValueError):
                pass
        # params is a dict like {'X': 100.0, 'Y': 5.0, 'Z': 0.5, 'E': 10.0, 'F': 2000.0}
        for k, v in (getattr(line, "params", {}) or {}).items():
            try:
                words[str(k).upper()] = float(v)
            except (TypeError, ValueError):
                pass
        comment = (getattr(line, "comment", "") or "").strip()
        return words, comment

    # Case B: gcodeparser Line (has .words/.comment)
    if hasattr(line, "words"):
        words = {}
        for w in (line.words or []):
            letter = getattr(w, "letter", None)
            value  = getattr(w, "value", None)
            if letter is None:
                continue
            try:
                words[str(letter).upper()] = float(value)
            except (TypeError, ValueError):
                pass
        comment = (getattr(line, "comment", "") or "").strip()
        return words, comment

    # Case C: plain string
    s = str(line).strip()
    comment = ""
    if ";" in s:
        s, comment = s.split(";", 1)
        comment = comment.strip()
    words = {}
    for tok in s.split():
        if not tok:
            continue
        letter, val = tok[0].upper(), tok[1:]
        if letter.isalpha() and val:
            try:
                words[letter] = float(val)
            except ValueError:
                pass
    return words, comment
def walk_lines(lines):
    x = y = z = e = 0.0
    abs_xy = True  # G90
    abs_e  = True  # M82
    for line in lines:
        words, comment = _extract_words_and_comment(line)

        gcode = f"G{int(words['G'])}" if "G" in words else ""
        mcode = f"M{int(words['M'])}" if "M" in words else ""

        # Mode toggles
        if gcode == "G90": abs_xy = True
        if gcode == "G91": abs_xy = False
        if mcode == "M82": abs_e  = True
        if mcode == "M83": abs_e  = False

        # Previous state (for segment start)
        prev_x, prev_y, prev_e = x, y, e

        # Sticky coords update
        if "X" in words: x = words["X"] if abs_xy else x + words["X"]
        if "Y" in words: y = words["Y"] if abs_xy else y + words["Y"]
        if "Z" in words: z = words["Z"] if abs_xy else z + words["Z"]
        if "E" in words: e = words["E"] if abs_e  else e + words["E"]

        yield line, (prev_x, prev_y, prev_e), (x, y, z, e), comment, gcode, mcode
def segments_per_layer_from_lines(
    lines,
    use_z_fallback=True,
    outer_walls_only=False,
    z_eps=1e-4
):
    """
    Returns {layer_idx: [ ((x0,y0),(x1,y1)), ... ] }
    Splits on ';LAYER:n' when present; otherwise (optionally) splits on Z increases
    UNTIL the first explicit LAYER marker shows up.
    """
    layers = {}
    layer_idx = None
    last_layer_z = None
    cur_type = None
    seen_explicit_layer = False

    for line, (px, py, pe), (x, y, z, e), comment, gcode, mcode in walk_lines(lines):
        if comment:
            m = LAYER_RE.search(comment)  
            if m:
                layer_idx = int(m.group(1))
                seen_explicit_layer = True
                layers.setdefault(layer_idx, [])
                last_layer_z = z
                continue

            t = TYPE_RE.search(comment)
            if t:
                cur_type = t.group(1).strip().upper()

        #  Z fallback
        if use_z_fallback and not seen_explicit_layer:
            words, _ = _extract_words_and_comment(line)
            if "Z" in words:
                if last_layer_z is None or (z - last_layer_z) > z_eps:
                    layer_idx = 0 if layer_idx is None else layer_idx + 1
                    layers.setdefault(layer_idx, [])
                    last_layer_z = z

        if layer_idx is None:
            continue

        #  Collect extruding segments
        if gcode in ("G0", "G1"):
            extruding = (e is not None and pe is not None and e > pe)
            if extruding:
                if outer_walls_only and not (cur_type and "WALL-OUTER" in cur_type):
                    continue
                layers[layer_idx].append(((px, py), (x, y)))

    return layers
#MAIN
if __name__ == "__main__":
    text = Path("screw.gcode").read_text(encoding="utf-8", errors="ignore")
    parser = GcodeParser(text)
    layers = segments_per_layer_from_lines(parser.lines, use_z_fallback=True)

    print("layers parsed:", len(layers))
    # brief summary of the first few layers
    for li in sorted(layers)[:5]:
        print(f"layer {li}: {len(layers[li])} segments")
for li in [0, 1, 10]:
    segs = layers.get(li, [])
    print(f"Layer {li}: {len(segs)} segments → saving PNG…")
    rasterize_layer(segs, scale=8.0, nozzle=0.4, out_png=f"layer_{li:03d}.png")