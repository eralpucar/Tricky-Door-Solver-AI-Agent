"""
Yüksek Çözünürlüklü (1600px) Doğal `box_2d` Algı, İkon-Özeti ve İpucu Bankası (perception.py)
- ÖNEMLİ İYİLEŞTİRME: VLM'e gönderilen görüntünün üst %84 oyun sahnesine HİÇBİR ızgara çizgisi veya siyah
  etiket kutusu çizilmez! Böylece karanlık köşelerdeki anahtarlar, mum, ahşap sap, süpürge ve maske gözündeki
  yakut %100 net görünür ve Gemini'nin doğal `box_2d: [ymin, xmin, ymax, xmax]` (0..1000) koordinatıyla
  tam piksel merkezinden vurulur!
- Her envanter slotunun görsel `dHash` imzası (`icon_hash`) çıkarılır; böylece aynı eşyaya farklı turlarda
  farklı isim verilmesi (`knife` vs `dagger`, `recipe_scroll` vs `clue_scroll`) kökünden engellenir.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Optional
from PIL import Image, ImageDraw, ImageFilter
from schemas import AgentAction, DetectedObject, SceneObservation, ScenePercept
from vlm_client import GeminiVLMClient

GRID_COLS = 10  # A .. J
GRID_ROWS = 8   # 1 .. 8
SCENE_HEIGHT_RATIO = 0.84  # Üst %84 sahne, alt %16 envanter barı
INV_SLOTS = 7   # Tricky Doors kahverengi envanter tepsisindeki TAM 7 görünür yuva!

SCENE_SYSTEM_PROMPT = """You are the high-precision visual perception sensor of an escape-room AI agent.
You receive a clean, high-resolution screenshot where ONLY the bottom inventory tray slots (INV_1..INV_7),
scroll arrows (INV_LEFT / INV_RIGHT), and BACK button are outlined at the bottom.
The playable scene (y = 0..840 in 0..1000 coordinates) is completely unobstructed!

MANDATORY ESCAPE-ROOM SCANNING RULES:
1. EXHAUSTIVE LOOSE-ITEM & PAPER SWEEP (`category='pickup'` or `'zoom_zone'`):
   Before listing big furniture, scan EVERY corner, floorboard, stool, hearth interior, mantle, tabletop,
   container front, wall hook, and decoration socket!
   CRITICAL HIDDEN-OBJECT GAME RULES:
   - Tied bundles of straw/twigs, cloth dolls, sticks/handles, cleaning brushes, candles, blades, containers, and keys are COLLECTIBLE ITEMS (`pickup`) — NEVER ignore them as background props!
   - Folded or blank papers/notes lying on tables or shelves OFTEN HIDE KEYS OR CLUES UNDERNEATH THEM when clicked! Always list every separate paper/sheet on a desk (`pickup` or `clue`)!
   - Give each item a tight `box_2d: [ymin, xmin, ymax, xmax]` in `0..1000` scale right on the clickable item!

2. CLOSEUP & ITEM-INSPECT GRANULARITY:
   - When `scene_type == 'closeup'`, NEVER return just 1 object! A closeup table/workbench/shelf has 4 to 8 distinct foreground items (left, center, right). List EVERY distinct object on the closeup surface that does NOT already have a purple `DONE` tag on it!
   - VISUAL INHIBITION OF RETURN: Any spot stamped with a purple `[DONE]` badge on the image has ALREADY been clicked by the player. DO NOT output objects centered under `[DONE]` — focus your attention on all OTHER unmarked items on the screen!
   - Set `scene_type = 'item_inspect'` ONLY when a single inventory item floats in a centered square popup over a darkened background.

3. STRICT ID CONTINUITY & DISTINCT ITEMS:
   - Reuse exact `location_id` from `known_locations` if this is the same room or closeup.
   - Reuse exact `id` from `known_inventory` for items in INV_1..INV_7.
   - IMPORTANT: Every distinct key or component in INV_1..INV_7 MUST have a UNIQUE `id` (e.g., `key_1`, `key_2`, `key_3`, `key_4`)! Never give two slots the same `id`!

4. OBSTACLES vs ZOOM ZONES:
   - `obstacle`: blocked/dirty surfaces (`needs cleaning tool`), hanging cords/wires (`needs cutting tool`), multi-key locks (`needs N keys`),
     unlit heat sources, blocked paths, creatures/hazards, puzzle locks (`missing piece`). Always set `requirement_hint`!
   - `zoom_zone`: areas that zoom in when clicked (tables, masks, fireplaces, chests, doors, paths).
   - NEVER target the red NO-CLICK or NO-HINT boxes at the bottom!
"""


@dataclass
class ClueRecord:
    location_id: str
    summary: str
    notes: list[str]
    image: Image.Image
    image_path: Optional[str] = None


class ClueBank:
    """Sahneler arası görsel + metinsel ipucu hafızası."""

    def __init__(self, save_dir: Optional[Path] = None):
        self.records: list[ClueRecord] = []
        self.text_notes: list[str] = []
        self.save_dir = save_dir
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def add_clue(self, obs: SceneObservation, raw_image: Image.Image) -> None:
        new_notes = [n.strip() for n in obs.clue_notes if n.strip() and n.strip() not in self.text_notes]
        if not obs.is_important_clue and not new_notes:
            return
        for n in new_notes:
            self.text_notes.append(n)
        for rec in self.records:
            if rec.location_id == obs.location_id:
                for n in new_notes:
                    if n not in rec.notes:
                        rec.append_note = n  # type: ignore[attr-defined]
                        rec.notes.append(n)
                return

        saved_path: Optional[str] = None
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            p = self.save_dir / f"clue_{len(self.records) + 1:02d}_{obs.location_id}.jpg"
            raw_image.convert("RGB").save(p, format="JPEG", quality=88)
            saved_path = str(p)

        self.records.append(
            ClueRecord(
                location_id=obs.location_id,
                summary=obs.scene_summary,
                notes=list(obs.clue_notes),
                image=raw_image.copy(),
                image_path=saved_path,
            )
        )

    def as_vlm_images(self, max_images: int = 4) -> list[tuple[str, Image.Image]]:
        selected = self.records[-max_images:]
        return [
            (f"Clue from {r.location_id}: {'; '.join(r.notes) or r.summary}", r.image)
            for r in selected
        ]


def auto_detect_game_window(app_keyword: str = "Tricky") -> Optional[dict[str, int]]:
    jxa = f"""
    ObjC.import("CoreGraphics");
    var list = ObjC.castRefToObject($.CGWindowListCopyWindowInfo($.kCGWindowListOptionAll, $.kCGNullWindowID));
    var result = null;
    var bestScore = -1;
    for (var i = 0; i < list.count; i++) {{
      var w = list.objectAtIndex(i);
      var owner = ObjC.unwrap(w.objectForKey("kCGWindowOwnerName")) || "";
      var layer = ObjC.unwrap(w.objectForKey("kCGWindowLayer"));
      var onscreen = ObjC.unwrap(w.objectForKey("kCGWindowIsOnscreen")) ? 1 : 0;
      var b = ObjC.deepUnwrap(w.objectForKey("kCGWindowBounds"));
      if (layer === 0 && owner.indexOf("{app_keyword}") !== -1 && b && b.Width >= 700 && b.Height >= 450) {{
        var score = (onscreen * 100000000) + ((b.Y > 0 ? 1 : 0) * 10000000) + (b.Width * b.Height);
        if (score > bestScore) {{
          bestScore = score;
          result = {{
            window_id: ObjC.unwrap(w.objectForKey("kCGWindowNumber")),
            left: Math.round(b.X),
            top: Math.round(b.Y),
            width: Math.round(b.Width),
            height: Math.round(b.Height)
          }};
        }}
      }}
    }}
    result ? JSON.stringify(result) : "";
    """
    try:
        res = subprocess.run(
            ["/usr/bin/osascript", "-l", "JavaScript", "-e", jxa],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        line = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        if line.startswith("{"):
            data = json.loads(line)
            title_bar = 32 if data["top"] > 0 and data["height"] > 400 else 0
            return {
                "window_id": int(data["window_id"]),
                "left": int(data["left"]),
                "top": int(data["top"]) + title_bar,
                "width": int(data["width"]),
                "height": int(data["height"]) - title_bar,
                "raw_height": int(data["height"]),
                "title_bar": title_bar,
            }
    except Exception:
        return None
    return None


def parse_game_region(region_str: Optional[str] = None) -> dict[str, int]:
    if region_str and region_str.strip().lower() != "auto":
        left, top, width, height = [int(x.strip()) for x in region_str.split(",")]
        return {"left": left, "top": top, "width": width, "height": height}
    detected = auto_detect_game_window()
    if detected is not None:
        return detected
    raw = os.getenv("GAME_WINDOW_REGION", "0,65,1366,786")
    left, top, width, height = [int(x.strip()) for x in raw.split(",")]
    return {"left": left, "top": top, "width": width, "height": height}


def capture_game_window(region: Optional[dict[str, int]] = None) -> Image.Image:
    live_win = auto_detect_game_window()
    if live_win and "window_id" in live_win and (region is None or "window_id" in region):
        wid = live_win["window_id"]
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        proc = subprocess.run(
            ["/usr/sbin/screencapture", "-x", "-o", "-l", str(wid), tmp_path],
            timeout=4.0,
            check=False,
        )
        if proc.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            img = Image.open(tmp_path).convert("RGB")
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raw_h = live_win.get("raw_height", 818)
            tbar = live_win.get("title_bar", 32)
            if raw_h > 0 and tbar > 0:
                crop_top = int(round(img.height * (tbar / float(raw_h))))
                img = img.crop((0, crop_top, img.width, img.height))
            return img

    target = region or live_win or parse_game_region()
    try:
        import mss  # type: ignore

        rect_mss = {
            "left": target["left"],
            "top": target["top"],
            "width": target["width"],
            "height": target["height"],
        }
        with mss.mss() as sct:
            shot = sct.grab(rect_mss)
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    except ImportError:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        rect = f"{target['left']},{target['top']},{target['width']},{target['height']}"
        subprocess.run(["/usr/sbin/screencapture", "-x", "-R", rect, tmp_path], timeout=4.0, check=True)
        img = Image.open(tmp_path).convert("RGB")
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return img


def _flat_pixels(img: Image.Image) -> list:
    if hasattr(img, "get_flattened_data"):
        return list(img.get_flattened_data())
    return list(img.getdata())


def compute_center_dhash(image: Image.Image) -> str:
    """
    Ekranın orta %50 yakın çekim penceresinin (`x=0.26..0.74, y=0.11..0.76`) dHash özetini çıkarır.
    Böylece arkada aynı oda görünse bile her yakın çekim (şömine içi, maske, kapak) ana odadan %100 ayrılır!
    """
    w, h = image.size
    crop = image.convert("RGB").crop((int(w * 0.26), int(h * 0.11), int(w * 0.74), int(h * 0.76)))
    return compute_dhash(crop)


def compute_dhash(image: Image.Image) -> str:
    blurred = image.convert("L").filter(ImageFilter.GaussianBlur(radius=2)).resize((9, 8), Image.Resampling.BILINEAR)
    px = _flat_pixels(blurred)
    bits: list[str] = []
    for r in range(8):
        row_offset = r * 9
        for c in range(8):
            bits.append("1" if px[row_offset + c] > px[row_offset + c + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def hamming_distance(h1: str, h2: str) -> int:
    if not h1 or not h2:
        return 64
    try:
        return bin(int(h1, 16) ^ int(h2, 16)).count("1")
    except ValueError:
        return 64 if h1 != h2 else 0


def box_2d_to_cell_and_center(box_2d: list[int]) -> tuple[str, tuple[int, int]]:
    """`[ymin, xmin, ymax, xmax]` (0..1000) kutusunun merkezini (cy, cx) ve A1..J8 etiketini döndürür."""
    if len(box_2d) != 4:
        return "E5", (500, 420)
    ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in box_2d]
    cx = (xmin + xmax) // 2
    cy = (ymin + ymax) // 2
    scene_max_y = int(1000 * SCENE_HEIGHT_RATIO)
    col = min(GRID_COLS - 1, max(0, int(cx / (1000.0 / GRID_COLS))))
    row = min(GRID_ROWS - 1, max(0, int(min(cy, scene_max_y - 1) / (scene_max_y / float(GRID_ROWS)))))
    return f"{chr(ord('A') + col)}{row + 1}", (cx, cy)


def cell_to_box_2d(cell: str) -> Optional[list[int]]:
    """Yalnız hücre kodu verildiğinde (`E5` vb.) 0..1000 ölçeğinde kutuya çevirir."""
    c = cell.strip().upper()
    if len(c) >= 2 and "A" <= c[0] <= chr(ord("A") + GRID_COLS - 1):
        try:
            col = ord(c[0]) - ord("A")
            row = int(c[1:]) - 1
            if 0 <= col < GRID_COLS and 0 <= row < GRID_ROWS:
                cw = 1000.0 / GRID_COLS
                ch = (1000.0 * SCENE_HEIGHT_RATIO) / GRID_ROWS
                return [int(row * ch), int(col * cw), int((row + 1) * ch), int((col + 1) * cw)]
        except ValueError:
            return None
    return None


def cell_to_pixel_box(cell: str, width: int, height: int) -> Optional[tuple[int, int, int, int]]:
    c = cell.strip().upper()
    scene_h = int(height * SCENE_HEIGHT_RATIO)
    tray_left = int(width * 0.255)
    tray_right = int(width * 0.745)

    if c == "BACK":
        return (int(width * 0.910), scene_h + 8, int(width * 0.985), height - 8)
    if c == "INV_LEFT":
        return (int(width * 0.222), scene_h + 12, tray_left - 3, height - 10)
    if c == "INV_RIGHT":
        return (tray_right + 3, scene_h + 12, int(width * 0.778), height - 10)

    if c.startswith("INV_"):
        try:
            idx = int(c.split("_")[1]) - 1
            if 0 <= idx < INV_SLOTS:
                usable_w = tray_right - tray_left
                slot_w = usable_w / INV_SLOTS
                x1 = int(tray_left + idx * slot_w)
                x2 = int(tray_left + (idx + 1) * slot_w)
                return (x1, scene_h + 8, x2, height - 8)
        except (IndexError, ValueError):
            return None

    b2d = cell_to_box_2d(c)
    if b2d:
        ymin, xmin, ymax, xmax = b2d
        return (
            int(xmin * width / 1000.0),
            int(ymin * height / 1000.0),
            int(xmax * width / 1000.0),
            int(ymax * height / 1000.0),
        )
    return None


def compute_inventory_slot_sig(raw_image: Image.Image, slot: str) -> list[int]:
    """
    Envanter yuvasının 3x3 renkli RGB ortalamasını (27 tamsayı) çıkarır.
    Gri-tonlamalı dHash'in aksine kırmızı yakut ile gri anahtarı ASLA birbirine karıştırmaz!
    """
    box = cell_to_pixel_box(slot, raw_image.width, raw_image.height)
    if not box:
        return []
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * 0.16)
    pad_y = int((y2 - y1) * 0.18)
    inner = raw_image.convert("RGB").crop(
        (x1 + pad_x, y1 + pad_y, max(x1 + pad_x + 6, x2 - pad_x), max(y1 + pad_y + 6, y2 - pad_y))
    )
    tiny = inner.resize((3, 3), Image.Resampling.BILINEAR)
    out: list[int] = []
    for r, g, b in _flat_pixels(tiny):
        out.extend([int(r), int(g), int(b)])
    return out


def detect_active_scroll_arrows(raw_image: Image.Image) -> tuple[bool, bool]:
    """Sol (`INV_LEFT`) ve Sağ (`INV_RIGHT`) mavi üçgen kaydırma oklarının aktif olup olmadığını pikselden ölçer."""
    from PIL import ImageStat

    w, h = raw_image.size
    if w < 200 or h < 200:
        return False, False
    sh = int(h * SCENE_HEIGHT_RATIO)
    l_crop = raw_image.convert("RGB").crop((int(w * 0.226), sh + 18, int(w * 0.250), max(sh + 24, h - 18)))
    r_crop = raw_image.convert("RGB").crop((int(w * 0.750), sh + 18, int(w * 0.774), max(sh + 24, h - 18)))
    l_rgb = ImageStat.Stat(l_crop).mean
    r_rgb = ImageStat.Stat(r_crop).mean
    # Aktif mavi okta Mavi kanal ~55+, pasif arka planda ~8 civarındadır
    left_active = l_rgb[2] > 26.0 and (l_rgb[2] - l_rgb[0]) > 8.0
    right_active = r_rgb[2] > 26.0 and (r_rgb[2] - r_rgb[0]) > 8.0
    return left_active, right_active


def local_target_rms_diff(
    before: Image.Image,
    after: Image.Image,
    target_cell: Optional[str],
    target_box_2d: Optional[list[int]] = None,
) -> float:
    if before.size != after.size:
        return 0.0
    w, h = before.size
    box: Optional[tuple[int, int, int, int]] = None
    if target_box_2d and len(target_box_2d) == 4:
        ymin, xmin, ymax, xmax = target_box_2d
        box = (
            max(0, int(xmin * w / 1000.0) - 16),
            max(0, int(ymin * h / 1000.0) - 16),
            min(w, int(xmax * w / 1000.0) + 16),
            min(h, int(ymax * h / 1000.0) + 16),
        )
    elif target_cell:
        box = cell_to_pixel_box(target_cell, w, h)
    if not box or box[2] <= box[0] or box[3] <= box[1]:
        return 0.0

    b_crop = before.convert("RGB").crop(box).filter(ImageFilter.GaussianBlur(radius=1.5))
    a_crop = after.convert("RGB").crop(box).filter(ImageFilter.GaussianBlur(radius=1.5))
    bp = _flat_pixels(b_crop)
    ap = _flat_pixels(a_crop)
    if not bp:
        return 0.0
    sq = 0.0
    for (r1, g1, b1), (r2, g2, b2) in zip(bp, ap):
        sq += ((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2) / 3.0
    return math.sqrt(sq / len(bp))


def draw_clean_vlm_input(
    image: Image.Image,
    done_points_norm: Optional[list[tuple[int, int]]] = None,
) -> Image.Image:
    """
    VLM'e gönderilecek görüntü:
    - Üst %84 sahnede ızgara çizgisi YOKTUR; yalnız daha önce tıklanıp tüketilmiş noktaların üzerine
      küçük mor `[DONE]` etiketi konur (Visual Inhibition of Return — VLM'in dikkatini tıklanmamış
      bebek, kağıt altı anahtar vb. nesnelere zorlar!).
    - Alt %16 barda INV_1..INV_7, BACK ve NO-HINT kutuları işaretlenir.
    """
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    scene_h = int(h * SCENE_HEIGHT_RATIO)

    if done_points_norm:
        for cx_n, cy_n in done_points_norm:
            px = int(cx_n * w / 1000.0)
            py = int(cy_n * h / 1000.0)
            if py < scene_h - 10:
                draw.rectangle([px - 22, py - 9, px + 22, py + 9], fill=(95, 25, 130), outline=(230, 180, 255), width=2)
                draw.text((px - 17, py - 6), "DONE", fill=(255, 255, 255))

    for special, color in (("BACK", (255, 130, 200)), ("INV_LEFT", (0, 210, 255)), ("INV_RIGHT", (0, 210, 255))):
        box = cell_to_pixel_box(special, w, h)
        if box:
            draw.rectangle(box, outline=color, width=2)
            draw.rectangle([box[0] + 1, box[1] + 1, min(box[2] - 1, box[0] + 58), box[1] + 15], fill=(0, 0, 0))
            draw.text((box[0] + 3, box[1] + 2), special, fill=color)

    for idx in range(1, INV_SLOTS + 1):
        slot = f"INV_{idx}"
        box = cell_to_pixel_box(slot, w, h)
        if box:
            draw.rectangle(box, outline=(0, 210, 255), width=2)
            draw.rectangle([box[0] + 2, box[1] + 2, box[0] + 42, box[1] + 16], fill=(0, 0, 0))
            draw.text((box[0] + 4, box[1] + 3), slot, fill=(0, 240, 255))

    dz_x1, dz_x2 = int(w * 0.47), int(w * 0.53)
    draw.rectangle([dz_x1, scene_h - 14, dz_x2, scene_h + 11], fill=(180, 0, 0), outline=(255, 90, 90), width=2)
    draw.text((dz_x1 + 4, scene_h - 11), "NO-CLICK", fill=(255, 255, 255))

    hint_x1, hint_x2 = int(w * 0.795), int(w * 0.895)
    draw.rectangle([hint_x1, scene_h + 10, hint_x2, h - 10], fill=(160, 0, 0), outline=(255, 90, 90), width=2)
    draw.text((hint_x1 + 6, scene_h + 24), "NO-HINT", fill=(255, 255, 255))
    return vis


def draw_som_grid(image: Image.Image) -> Image.Image:
    """Mini-bulmaca ve operatör referansı için hafif 10x8 ızgaralı görünüm."""
    vis = draw_clean_vlm_input(image)
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    scene_h = int(h * SCENE_HEIGHT_RATIO)
    cw = w / GRID_COLS
    ch = scene_h / GRID_ROWS

    for col in range(GRID_COLS):
        for row in range(GRID_ROWS):
            x1, y1 = int(col * cw), int(row * ch)
            x2, y2 = int((col + 1) * cw), int((row + 1) * ch)
            draw.rectangle([x1, y1, x2, y2], outline=(190, 175, 40), width=1)
            tag = f"{chr(ord('A') + col)}{row + 1}"
            draw.rectangle([x1 + 1, y1 + 1, x1 + 21, y1 + 14], fill=(0, 0, 0))
            draw.text((x1 + 3, y1 + 1), tag, fill=(245, 230, 60))
    return vis


def draw_action_overlay(base_image: Image.Image, action: AgentAction) -> Image.Image:
    """Operatöre gösterilen görüntüde TAM NESNE MERKEZİNE (`target_box_2d`) parlak yeşil nişangah çizer."""
    vis = draw_som_grid(base_image)
    draw = ImageDraw.Draw(vis)
    w, h = vis.size

    for slot in ([action.item_slot] if action.item_slot else []) + list(action.secondary_slots):
        box = cell_to_pixel_box(slot, w, h)
        if box:
            draw.rectangle(box, outline=(255, 145, 0), width=6)

    t_box: Optional[tuple[int, int, int, int]] = None
    if action.target_box_2d and len(action.target_box_2d) == 4:
        ymin, xmin, ymax, xmax = action.target_box_2d
        t_box = (
            int(xmin * w / 1000.0),
            int(ymin * h / 1000.0),
            int(xmax * w / 1000.0),
            int(ymax * h / 1000.0),
        )
    elif action.target_cell:
        t_box = cell_to_pixel_box(action.target_cell, w, h)

    if t_box:
        cx, cy = (t_box[0] + t_box[2]) // 2, (t_box[1] + t_box[3]) // 2
        rad = max(22, min(56, max(t_box[2] - t_box[0], t_box[3] - t_box[1]) // 2))
        draw.rectangle(t_box, outline=(0, 255, 90), width=4)
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(0, 255, 90), width=5)
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(255, 50, 50), outline=(255, 255, 255), width=2)
        draw.line([cx - rad - 12, cy, cx + rad + 12, cy], fill=(0, 255, 90), width=3)
        draw.line([cx, cy - rad - 12, cx, cy + rad + 12], fill=(0, 255, 90), width=3)

    for order, cell, _ in action.sequence_cells:
        box = cell_to_pixel_box(cell, w, h)
        if box:
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(0, 200, 70), outline=(0, 0, 0), width=2)
            draw.text((cx - 5, cy - 6), str(order), fill=(255, 255, 255))

    return vis


def crop_quadrant(image: Image.Image, quadrant_idx: int, upscale: int = 2) -> tuple[str, tuple[int, int, int, int], Image.Image]:
    """Çeyrek bölgeyi temiz olarak büyütür ve tam görüntüye geri dönüştürmek için (x0, y0, x1, y1) sınırını döndürür."""
    w, h = image.size
    scene_h = int(h * SCENE_HEIGHT_RATIO)
    mx, my = w // 2, scene_h // 2
    boxes = [
        ("Top-Left", (0, 0, mx, my)),
        ("Top-Right", (mx, 0, w, my)),
        ("Bottom-Left", (0, my, mx, scene_h)),
        ("Bottom-Right", (mx, my, w, scene_h)),
    ]
    label, b = boxes[quadrant_idx % 4]
    sub = image.convert("RGB").crop(b)
    zoomed = sub.resize((sub.width * upscale, sub.height * upscale), Image.Resampling.LANCZOS)
    return label, b, zoomed


def normalize_detected_object(obj: DetectedObject) -> DetectedObject:
    """
    1) `box_2d` ile `cell` alanlarını tutarlı hale getirir.
    2) ÖNEMLİ: Eğer nesnenin `requirement_hint` alanı doluysa (örn: bir engelin arkasında kalmış ve önce araç gerektiren nesne),
       çıplak elle tıklamaya çalışmaması için kategorisini otomatik `obstacle` yapar!
    """
    if obj.box_2d and len(obj.box_2d) == 4 and obj.box_2d != [450, 450, 550, 550]:
        derived_cell, _ = box_2d_to_cell_and_center(obj.box_2d)
        obj.cell = derived_cell
    else:
        fallback_box = cell_to_box_2d(obj.cell)
        if fallback_box:
            obj.box_2d = fallback_box

    if obj.category == "pickup" and obj.requirement_hint and obj.requirement_hint.strip().lower() not in ("none", ""):
        obj.category = "obstacle"
    return obj


def perceive_scene(
    raw_image: Image.Image,
    vlm_client: GeminiVLMClient,
    known_locations: Optional[dict[str, str]] = None,
    known_inventory_names: Optional[dict[str, str]] = None,
    done_points_norm: Optional[list[tuple[int, int]]] = None,
    save_path: Optional[str] = None,
) -> tuple[SceneObservation, Image.Image]:
    """Temiz yüksek çözünürlüklü görüntüden (+ DONE işaretlerinden) hassas `box_2d` nesneleri üretir."""
    dhash = compute_dhash(raw_image)
    vlm_img = draw_clean_vlm_input(raw_image, done_points_norm=done_points_norm)

    loc_context = "\n".join(f"- {lid}: {desc}" for lid, desc in (known_locations or {}).items()) or "None yet."
    inv_context = (
        "\n".join(f"- {iid}: {lbl}" for iid, lbl in (known_inventory_names or {}).items()) or "None yet."
    )

    prompt = (
        f"Known visited locations (reuse exact location_id if same view):\n{loc_context}\n\n"
        f"Known inventory item IDs (MUST reuse exact id for already-held items):\n{inv_context}\n\n"
        "Scan EVERY unmarked object in the scene (especially in closeups: list ALL straw/cloth items, folded/blank papers on corners, books, stands, keys, and slots)! "
        "Skip anything directly under a purple `DONE` badge."
    )

    percept = vlm_client.ask_structured(
        prompt=prompt,
        schema_cls=ScenePercept,
        images=[("Clean High-Res Game Screen", vlm_img)],
        use_reasoning=False,
        system_instruction=SCENE_SYSTEM_PROMPT,
    )

    percept.objects = [normalize_detected_object(o) for o in percept.objects]
    for item in percept.inventory:
        item.icon_sig = compute_inventory_slot_sig(raw_image, item.slot)

    l_act, r_act = detect_active_scroll_arrows(raw_image)
    percept.has_more_inventory_left = percept.has_more_inventory_left or l_act
    percept.has_more_inventory_right = percept.has_more_inventory_right or r_act

    obs = SceneObservation(**percept.model_dump(), image_hash=dhash, screenshot_path=save_path)
    return obs, vlm_img
