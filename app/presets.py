"""Preset library: built-in looks, saved looks, and Lightroom .xmp in and out."""
import json
import re
import threading
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

from .develop import BANDS, SLIDERS, clean
from .masks import portable

STORE = Path(__file__).resolve().parent.parent / "presets.json"
_lock = threading.Lock()



BUILTIN = {
    "Golden hour": dict(exposure=.15, temp=28, tint=4, highlights=-25, shadows=18, vibrance=18, high_hue=42, high_sat=28, shadow_hue=20, shadow_sat=10, lum_orange=12),
    "Teal & orange": dict(contrast=18, highlights=-20, shadows=12, shadow_hue=190, shadow_sat=42, high_hue=34, high_sat=34, sat_orange=14, sat_green=-35, hue_blue=-30, vibrance=8),
    "Faded film": dict(fade=62, contrast=-14, saturation=-18, temp=8, shadow_hue=165, shadow_sat=16, high_hue=48, high_sat=14, grain=22),
    "Portra warmth": dict(exposure=.25, contrast=-8, highlights=-22, shadows=20, temp=10, fade=14, sat_green=-28, hue_green=-22, lum_orange=14, sat_orange=-8, high_hue=44, high_sat=14, grain=10),
    "Chrome slide": dict(contrast=30, blacks=-28, saturation=16, vibrance=12, sat_blue=22, lum_blue=-20, clarity=16),
    "Moody forest": dict(exposure=-.45, contrast=12, highlights=-40, blacks=-15, temp=-8, hue_green=35, sat_green=-42, lum_green=-28, sat_yellow=-38, hue_yellow=20, shadow_hue=170, shadow_sat=22, vignette=-28),
    "Nordic cool": dict(exposure=.12, temp=-26, tint=-3, contrast=8, saturation=-22, highlights=-12, high_hue=205, high_sat=12, sat_blue=-10),
    "Midnight blue": dict(exposure=-.6, temp=-42, contrast=18, shadow_hue=225, shadow_sat=52, saturation=-10, highlights=-15, vignette=-32),
    "Bleach bypass": dict(contrast=42, saturation=-55, clarity=30, highlights=8, blacks=-20, texture=12),
    "Bright & airy": dict(exposure=.65, contrast=-16, highlights=-30, shadows=42, whites=14, vibrance=10, saturation=-8, lum_green=18, sat_green=-18, temp=4),
    "Pastel": dict(exposure=.35, contrast=-28, shadows=30, fade=34, saturation=-12, vibrance=24, high_hue=335, high_sat=20, shadow_hue=250, shadow_sat=18),
    "Desert dust": dict(temp=34, tint=8, contrast=-6, saturation=-24, fade=24, sat_blue=-50, high_hue=36, high_sat=26, lum_yellow=10),
    "Cyberpunk": dict(contrast=26, temp=-18, tint=30, shadow_hue=205, shadow_sat=58, high_hue=318, high_sat=42, vibrance=30, hue_blue=18, blacks=-10),
    "Cross process": dict(contrast=26, shadow_hue=215, shadow_sat=36, high_hue=68, high_sat=44, saturation=14, tint=-14),
    "Matte brown": dict(fade=48, temp=16, saturation=-34, contrast=6, shadow_hue=24, shadow_sat=34, high_hue=40, high_sat=12),
    "Vivid landscape": dict(contrast=14, highlights=-45, shadows=34, vibrance=42, clarity=20, dehaze=16, sat_blue=12, sat_green=10),
    "Silver mono": dict(bw=True, contrast=14, clarity=14, highlights=-10, grain=12),
    "Noir": dict(bw=True, exposure=-.25, contrast=52, blacks=-35, highlights=12, vignette=-42, grain=24),
    "Sepia print": dict(bw=True, fade=22, contrast=6, shadow_hue=30, shadow_sat=34, mid_hue=36, mid_sat=34, high_hue=44, high_sat=24),
}


def _load():
    if STORE.exists():
        return json.loads(STORE.read_text("utf-8"))
    return []


def library():
    built = [{"id": "b-" + re.sub(r"\W+", "-", n.lower()).strip("-"), "name": n, "params": clean(p), "builtin": True} for n, p in BUILTIN.items()]
    return [{**p, "builtin": False} for p in _load()] + built


def get(pid):
    return next((p for p in library() if p["id"] == pid), None)


def settings(params):
    """What a preset keeps: sliders, curves, and the masks that can adapt to other photos."""
    ms = portable((params or {}).get("masks"))
    return {**clean(params), **({"masks": ms} if ms else {})}


def save(name, params):
    item = {"id": "u-" + uuid.uuid4().hex[:10], "name": (name or "").strip()[:60] or "Untitled look", "params": settings(params)}
    with _lock:
        _write([item] + _load())
    return {**item, "builtin": False}


def delete(pid):
    with _lock:
        old = _load()
        new = [p for p in old if p["id"] != pid]
        _write(new)
    return len(new) != len(old)


def _write(items):
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=1), "utf-8")
    tmp.replace(STORE)


# ------------------------------------------------------------ Lightroom XMP
CRS = "http://ns.adobe.com/camera-raw-settings/1.0/"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_DIRECT = {
    "Exposure2012": "exposure", "Contrast2012": "contrast", "Highlights2012": "highlights", "Shadows2012": "shadows",
    "Whites2012": "whites", "Blacks2012": "blacks", "Vibrance": "vibrance", "Saturation": "saturation",
    "Texture": "texture", "Clarity2012": "clarity", "Dehaze": "dehaze", "IncrementalTemperature": "temp", "IncrementalTint": "tint",
    "GrainAmount": "grain", "PostCropVignetteAmount": "vignette", "LuminanceSmoothing": "denoise",
    "SplitToningShadowHue": "shadow_hue", "SplitToningShadowSaturation": "shadow_sat",
    "SplitToningHighlightHue": "high_hue", "SplitToningHighlightSaturation": "high_sat", "SplitToningBalance": "balance",
    "ColorGradeMidtoneHue": "mid_hue", "ColorGradeMidtoneSat": "mid_sat",
    **{f"{a}Adjustment{b.title()}": f"{k}_{b}" for a, k in (("Hue", "hue"), ("Saturation", "sat"), ("Luminance", "lum")) for b in BANDS},
}
_CURVE = {"ToneCurvePV2012": "curve", "ToneCurvePV2012Red": "curve_r", "ToneCurvePV2012Green": "curve_g", "ToneCurvePV2012Blue": "curve_b"}


def parse_xmp(text):
    """Lightroom/Camera Raw settings -> (name, params). Empty params when there are none."""
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("This file contains XML features that presets never use.")
    m = re.search(r"<x:xmpmeta.*?</x:xmpmeta>|<rdf:RDF.*?</rdf:RDF>", text, re.S)
    try:
        root = ET.fromstring(m.group(0) if m else text)
    except ET.ParseError as e:
        raise ValueError("This is not a readable .xmp preset.") from e
    raw, params, name = {}, {}, ""
    for d in root.iter(f"{{{RDF}}}Description"):
        for k, v in d.attrib.items():
            if k.startswith(f"{{{CRS}}}"):
                raw.setdefault(k.split("}")[1], v)
        for c in d:
            if not c.tag.startswith(f"{{{CRS}}}"):
                continue
            tag, items = c.tag.split("}")[1], [li.text or "" for li in c.iter(f"{{{RDF}}}li")]
            if tag == "Name" and items:
                name = name or items[0]
            elif tag in _CURVE and items:
                try:
                    params.setdefault(_CURVE[tag], [[float(n) for n in p.split(",")] for p in items])
                except ValueError:
                    pass
            elif c.text and c.text.strip():
                raw.setdefault(tag, c.text.strip())
    for k, ours in _DIRECT.items():
        try:
            params[ours] = float(raw[k])
        except (KeyError, ValueError):
            pass
    try:
        params["sharpen"] = max(0.0, float(raw["Sharpness"]) - 40) / 1.1     # 40 is Lightroom's RAW default, not a look
    except (KeyError, ValueError):
        pass
    try:                                                                       # absolute white balance (Kelvin)
        if "temp" not in params and raw.get("WhiteBalance") == "Custom":
            params["temp"] = max(-100.0, min(100.0, (float(raw["Temperature"]) - 5500) / 45))
    except (KeyError, ValueError):
        pass
    if raw.get("ConvertToGrayscale", "").lower() == "true" or raw.get("Treatment") == "Black & White" or "Monochrome" in raw.get("CameraProfile", ""):
        params["bw"] = True
    name = name or raw.get("Name", "")
    return "" if name.startswith("Adobe ") else name, clean(params)           # "Adobe Color" is a camera profile, not a preset


_UNSUPPORTED = {r"Parametric(Shadows|Darks|Lights|Highlights)$": "parametric curve", r"ColorGrade\w+Lum$|ColorGradeGlobal\w+$": "colour grading brightness",
                r"MaskGroupBasedCorrections|LocalExposure2012": "masks", r"(Red|Green|Blue)(Hue|Saturation)$": "camera calibration"}


def unsupported(text):
    """Lightroom settings present in the file that this editor has no match for."""
    used = {k for k, v in re.findall(r'crs:(\w+)="([^"]*)"', text) if v.strip("+-0. ")} | set(re.findall(r"<crs:(\w+)>\s*<rdf:Seq", text))
    return sorted({label for pat, label in _UNSUPPORTED.items() for k in used if re.match(pat, k)})


def to_xmp(name, params):
    p = clean(params)
    fade = p.get("fade", 0) / 100
    curve = p.get("curve") or [[0, 0], [255, 255]]
    if fade:                                     # Lightroom has no fade slider; it is a lifted tone curve
        from .develop import curve_lut
        lut = curve_lut(curve)
        curve = [[x, round(255 * (lut[x] + fade * .22 * (1 - lut[x]) ** 2))] for x in (0, 32, 64, 128, 192, 255)]
    attrs = {"PresetType": "Normal", "Version": "15.0", "ProcessVersion": "11.0", "HasSettings": "True",
             "UUID": uuid.uuid4().hex.upper(), "SupportsAmount": "True"}
    for lr, ours in _DIRECT.items():
        if ours in p:
            v = p[ours]
            attrs[lr] = f"{v:+.2f}" if ours == "exposure" else str(round(v))
    if "sharpen" in p:
        attrs["Sharpness"] = str(round(min(150, 40 + p["sharpen"] * 1.1)))
    if p.get("bw"):
        attrs["ConvertToGrayscale"] = "True"
    body = "\n".join(f'   crs:{k}="{escape(v)}"' for k, v in attrs.items())
    curves = ""
    for tag, key in _CURVE.items():
        pts = curve if key == "curve" else p.get(key)
        if pts and pts != [[0, 0], [255, 255]]:
            li = "".join(f"<rdf:li>{round(x)}, {round(y)}</rdf:li>" for x, y in pts)
            curves += f"\n   <crs:{tag}><rdf:Seq>{li}</rdf:Seq></crs:{tag}>"
    return f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="{RDF}">
  <rdf:Description rdf:about="" xmlns:crs="{CRS}"
{body}>
   <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">{escape(name)}</rdf:li></rdf:Alt></crs:Name>{curves}
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def embedded(data: bytes):
    """Settings Lightroom left inside an exported JPEG/TIFF/DNG. Empty params mean it was exported unedited."""
    i = data.find(b"<x:xmpmeta")
    while i >= 0:
        j = data.find(b"</x:xmpmeta>", i)
        if j < 0:
            return None
        text = data[i:j + 12].decode("utf-8", "replace")
        if "ProcessVersion" in text and CRS in text:
            try:
                name, params = parse_xmp(text)
                return {"name": name, "params": params, "skipped": unsupported(text)}
            except ValueError:
                pass
        i = data.find(b"<x:xmpmeta", j)
    return None
