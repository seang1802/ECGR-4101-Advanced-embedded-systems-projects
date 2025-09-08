import re
from gcodeparser import GcodeParser
from pathlib import Path
LAYER_RE = re.compile(r'\bLAYER\s*:\s*(\d+)', re.IGNORECASE)

text = Path("screw.gcode").read_text(encoding="utf-8", errors="ignore")
layer_indices = [int(m.group(1)) for m in LAYER_RE.finditer(text)]
print("Cura wrote", len(layer_indices), "layer markers.")
print("Min layer:", min(layer_indices), "Max layer:", max(layer_indices))
