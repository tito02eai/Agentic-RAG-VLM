"""
IROS 2026 Supplementary Video — VTK (vedo) High-Quality 3D Rendering

Generates a 1-minute, ≤10 MB IROS supplementary video using VTK offscreen
rendering via vedo.  Demonstrates a SINGLE complex long-horizon task that
showcases every key contribution:

  * HAA-RAG affordance retrieval
  * Scene-graph constraint reasoning (collision avoidance near glass vase)
  * Self-reflective failure recovery (SLIP → L1 parameter tuning → success)
  * Episodic memory transfer across sub-goals

Scenario: "Clear a cluttered table with spatial constraints"
  Objects: ceramic cup (near fragile glass vase), apple, wood cube, bottle
  Task:  Grasp each object in sequence, handling constraints & recovering
         from a failure — all in one continuous demo.

Output: 1280×720 H.264 MP4 @ 30 fps, ~60 s, ≤10 MB

Requirements: vedo, numpy, Pillow, opencv-python, imageio, imageio-ffmpeg

Usage:
    python robot_grasp_rag/scripts/generate_iros_vtk_video.py
"""

from __future__ import annotations
import os, sys, math, time, argparse, io, subprocess, tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

# ── vedo (VTK) ──────────────────────────────────────────────
import vedo
vedo.settings.default_backend = "vtk"

from vedo import (
    Plotter, Mesh, Cylinder, Sphere, Box, Cone, Line, Circle,
    Text2D, merge, Assembly
)

# ── constants ───────────────────────────────────────────────
W, H, FPS = 1280, 720, 30
TABLE_Z   = 0.62          # table-top height
TABLE_LEN = 0.80          # X
TABLE_WID = 0.60          # Y

# colour palette
C_BG       = "#191924"
C_TABLE    = "#B8860B"
C_TABLE_LP = "#a07310"
C_FLOOR    = "#2a2a3a"
C_ARM      = "#666666"
C_JOINT    = "#888888"
C_GRIPPER  = "#bbbbbb"
C_SUCCESS  = "#28c864"
C_FAIL     = "#ff4646"
C_INFO     = "#00a0ff"
C_WARN     = "#ffc832"
C_LINK_DK  = "#555555"

# Duration multiplier — increase to fill ~60s
DUR_MULT = 1.0

# ── Font helper (Windows) ──────────────────────────────────
def _font(size=24, bold=False):
    paths = (["C:/Windows/Fonts/arialbd.ttf",
              "C:/Windows/Fonts/calibrib.ttf"] if bold else []) + \
            ["C:/Windows/Fonts/arial.ttf",
             "C:/Windows/Fonts/calibri.ttf"]
    for p in paths:
        try: return ImageFont.truetype(p, size)
        except (OSError, IOError): pass
    return ImageFont.load_default()


# ════════════════════════════════════════════════════════════
#  VTK SCENE BUILDER
# ════════════════════════════════════════════════════════════

class VTKScene:
    """Manages a vedo offscreen plotter with table, robot arm, objects."""

    def __init__(self):
        self.plt = Plotter(offscreen=True, size=(W, H), bg=C_BG)
        self._build_floor()
        self._build_table()
        self._arm_meshes: list[Mesh] = []
        self._gripper_meshes: list[Mesh] = []
        self._obj_meshes: dict[str, list[Mesh]] = {}
        self._extra: list[Mesh] = []
        self._annotations: list = []

    # ── static furniture ────────────────────────────────────
    def _build_floor(self):
        self.floor = Box(pos=(0.4, 0.0, -0.005), length=2.0, width=1.5, height=0.01
                         ).color(C_FLOOR).alpha(0.4).lighting("default")

    def _build_table(self):
        top = Box(pos=(0.45, 0.0, TABLE_Z - 0.015),
                  length=TABLE_LEN, width=TABLE_WID, height=0.03
                  ).color(C_TABLE).lighting("default")
        legs = []
        for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            lx = 0.45 + dx * (TABLE_LEN / 2 - 0.03)
            ly = dy * (TABLE_WID / 2 - 0.03)
            legs.append(Cylinder(pos=(lx, ly, TABLE_Z / 2 - 0.015),
                                 r=0.018, height=TABLE_Z - 0.03, axis=(0, 0, 1),
                                 ).color(C_TABLE_LP).lighting("default"))
        self.table = [top] + legs

    # ── robot arm (Franka-like) ─────────────────────────────
    def build_arm(self, ee_pos, grip_open=True):
        """Return list of meshes representing a 7-DOF arm reaching ee_pos."""
        meshes: list[Mesh] = []
        ex, ey, ez = ee_pos

        # Joints path: base → shoulder → elbow → wrist → EE
        joints = [
            (0.0, 0.0, 0.0),            # base
            (0.0, 0.0, 0.15),           # pedestal top
            (0.0, 0.0, 0.33),           # shoulder
            (ex * 0.35, ey * 0.25, max(0.50, ez + 0.18)),  # elbow
            (ex * 0.70, ey * 0.65, ez + 0.12),              # wrist
            (ex, ey, ez + 0.04),         # pre-EE
            (ex, ey, ez),               # EE
        ]

        # Base pedestal
        meshes.append(Cylinder(pos=(0, 0, 0.075), r=0.065, height=0.15,
                               axis=(0, 0, 1)).color("#444444").lighting("default"))

        # Links
        link_colors = ["#555555", "#666666", "#777777", "#888888", "#999999", "#aaaaaa"]
        link_radii  = [0.042, 0.038, 0.035, 0.032, 0.028, 0.024]
        for i in range(len(joints) - 1):
            p1 = np.array(joints[i])
            p2 = np.array(joints[i + 1])
            mid = ((p1 + p2) / 2).tolist()
            h = float(np.linalg.norm(p2 - p1))
            axis = (p2 - p1).tolist()
            if h < 1e-6:
                continue
            r = link_radii[min(i, len(link_radii) - 1)]
            c = link_colors[min(i, len(link_colors) - 1)]
            meshes.append(Cylinder(pos=mid, r=r, height=h, axis=axis
                                   ).color(c).lighting("default"))

        # Joint spheres
        for i, j in enumerate(joints[1:-1]):
            r = 0.048 - i * 0.004
            meshes.append(Sphere(pos=j, r=max(r, 0.025)).color(C_JOINT).lighting("default"))

        # Gripper
        gw = 0.030 if grip_open else 0.006
        # Mount
        meshes.append(Cylinder(pos=(ex, ey, ez), r=0.022, height=0.03,
                               axis=(0, 0, 1)).color(C_GRIPPER).lighting("default"))
        # Fingers
        finger_len = 0.055
        for sign in [-1, 1]:
            fx = ex + sign * gw
            fz = ez - finger_len / 2
            meshes.append(Box(pos=(fx, ey, fz), length=0.012, width=0.018,
                              height=finger_len).color("#cccccc").lighting("default"))
            # Finger tips
            meshes.append(Sphere(pos=(fx, ey, ez - finger_len),
                                 r=0.008).color("#dddddd").lighting("default"))

        self._arm_meshes = meshes
        return meshes

    # ── object primitives ───────────────────────────────────
    def add_object(self, name: str, obj_type: str, pos: tuple,
                   color: str, scale: float = 1.0, alpha: float = 1.0,
                   label: str | None = None) -> list[Mesh]:
        """Create realistic-looking object meshes at pos (on table)."""
        meshes: list[Mesh] = []
        x, y, z = pos

        if obj_type in ("cup", "mug"):
            r, h = 0.038 * scale, 0.09 * scale
            # Body (hollow cylinder look via outer + inner)
            meshes.append(Cylinder(pos=(x, y, z + h / 2), r=r, height=h,
                                   axis=(0, 0, 1), res=36).color(color).alpha(alpha).lighting("default"))
            # Rim
            meshes.append(Circle(pos=(x, y, z + h), r=r, res=36
                                 ).color(color).alpha(alpha * 0.6))
            # Handle
            torus_pts = []
            for a in np.linspace(-0.6, 0.6, 20):
                torus_pts.append([x + r + 0.018 * scale * math.cos(a),
                                  y,
                                  z + h * 0.42 + 0.022 * scale * math.sin(a)])
            meshes.append(Line(torus_pts).lw(5).color(color).alpha(alpha))

        elif obj_type == "apple":
            r = 0.04 * scale
            meshes.append(Sphere(pos=(x, y, z + r), r=r, res=24
                                 ).color(color).alpha(alpha).lighting("glossy"))
            # Small stem
            meshes.append(Cylinder(pos=(x, y, z + 2 * r + 0.005 * scale),
                                   r=0.003 * scale, height=0.015 * scale,
                                   axis=(0.1, 0, 1)).color("#5b3a1a").alpha(alpha))

        elif obj_type == "bottle":
            r_b, r_t, h = 0.032 * scale, 0.014 * scale, 0.21 * scale
            body_h = h * 0.60
            neck_h = h * 0.40
            meshes.append(Cylinder(pos=(x, y, z + body_h / 2), r=r_b,
                                   height=body_h, axis=(0, 0, 1), res=36
                                   ).color(color).alpha(alpha))
            meshes.append(Cone(pos=(x, y, z + body_h + neck_h * 0.3),
                               r=r_b, height=neck_h * 0.6, axis=(0, 0, 1), res=36
                               ).color(color).alpha(alpha * 0.9))
            meshes.append(Cylinder(pos=(x, y, z + body_h + neck_h * 0.75),
                                   r=r_t, height=neck_h * 0.5, axis=(0, 0, 1), res=36
                                   ).color(color).alpha(alpha * 0.85))

        elif obj_type == "vase":
            r, h = 0.035 * scale, 0.14 * scale
            # Vase profile with bulge
            for frac in np.linspace(0, 1, 8):
                rf = r * (0.7 + 0.5 * math.sin(frac * math.pi))
                zf = z + h * frac
                meshes.append(Circle(pos=(x, y, zf), r=rf, res=36
                                     ).color(color).alpha(alpha * 0.3))
            # Solid approximation
            meshes.append(Cylinder(pos=(x, y, z + h * 0.35), r=r * 1.15,
                                   height=h * 0.5, axis=(0, 0, 1), res=36
                                   ).color(color).alpha(alpha * 0.45).lighting("glossy"))
            meshes.append(Cylinder(pos=(x, y, z + h * 0.8), r=r * 0.55,
                                   height=h * 0.3, axis=(0, 0, 1), res=36
                                   ).color(color).alpha(alpha * 0.4).lighting("glossy"))
            meshes.append(Cylinder(pos=(x, y, z + h * 0.1), r=r * 0.8,
                                   height=h * 0.2, axis=(0, 0, 1), res=36
                                   ).color(color).alpha(alpha * 0.5).lighting("glossy"))

        elif obj_type == "cube":
            s = 0.05 * scale / 2
            meshes.append(Box(pos=(x, y, z + s), length=s * 2, width=s * 2,
                              height=s * 2).color(color).alpha(alpha).lighting("default"))

        elif obj_type == "bowl":
            r, h = 0.055 * scale, 0.04 * scale
            meshes.append(Cylinder(pos=(x, y, z + h / 2), r=r,
                                   height=h, axis=(0, 0, 1), res=36
                                   ).color(color).alpha(alpha))
            # Hollow look: inner darker disc on top
            meshes.append(Circle(pos=(x, y, z + h), r=r * 0.85, res=36
                                 ).color("#333333").alpha(alpha * 0.4))

        elif obj_type == "wine_glass":
            # Base
            meshes.append(Cylinder(pos=(x, y, z + 0.003), r=0.028 * scale,
                                   height=0.006, axis=(0, 0, 1), res=24
                                   ).color(color).alpha(alpha * 0.5))
            # Stem
            meshes.append(Cylinder(pos=(x, y, z + 0.06 * scale), r=0.004 * scale,
                                   height=0.11 * scale, axis=(0, 0, 1), res=12
                                   ).color(color).alpha(alpha * 0.3))
            # Bowl
            meshes.append(Cone(pos=(x, y, z + 0.14 * scale), r=0.03 * scale,
                               height=0.06 * scale, axis=(0, 0, -1), res=24
                               ).color(color).alpha(alpha * 0.25).lighting("glossy"))

        else:  # generic box
            s = 0.03 * scale
            meshes.append(Box(pos=(x, y, z + s), length=s * 2, width=s * 2,
                              height=s * 2).color(color).alpha(alpha))

        if label:
            txt = Text2D(label, pos="top-center", s=0.8, c="white", bg="black",
                         alpha=0.5, font="Calco")
            self._annotations.append(txt)

        self._obj_meshes[name] = meshes
        return meshes

    def remove_object(self, name: str):
        """Remove an object from the scene dict."""
        self._obj_meshes.pop(name, None)

    def move_object(self, name: str, dz: float):
        """Translate meshes of named object along Z (for lifting)."""
        for m in self._obj_meshes.get(name, []):
            m.pos(m.pos() + np.array([0, 0, dz]))

    def add_danger_zone(self, cx, cy, radius, z=None):
        """Dashed-circle danger zone on table."""
        z = z or (TABLE_Z + 0.002)
        pts = [(cx + radius * math.cos(a), cy + radius * math.sin(a), z)
               for a in np.linspace(0, 2 * math.pi, 80)]
        self._extra.append(Line(pts).color("red").alpha(0.55).lw(2))

    def clear_extras(self):
        self._extra.clear()

    # ── render a frame ──────────────────────────────────────
    def render(self, cam_pos=(1.0, 0.9, 0.75), cam_focal=(0.4, 0.0, 0.35),
               cam_up=(0, 0, 1)) -> np.ndarray:
        """Render current scene to numpy RGB array (H, W, 3)."""
        actors = [self.floor] + self.table + self._arm_meshes + self._extra
        for obj_meshes in self._obj_meshes.values():
            actors += obj_meshes

        self.plt.clear()
        self.plt.show(*actors, resetcam=False, interactive=False)
        self.plt.camera.SetPosition(*cam_pos)
        self.plt.camera.SetFocalPoint(*cam_focal)
        self.plt.camera.SetViewUp(*cam_up)
        self.plt.render()

        img = self.plt.screenshot(asarray=True)   # (H, W, 3) uint8
        if img.shape[:2] != (H, W):
            img = np.array(Image.fromarray(img).resize((W, H), Image.LANCZOS))
        return img

    def close(self):
        self.plt.close()


# ════════════════════════════════════════════════════════════
#  2-D OVERLAY HELPERS  (PIL on top of rendered frame)
# ════════════════════════════════════════════════════════════

def overlay_text(frame: np.ndarray, text: str, pos=(20, 20),
                 color=(255, 255, 255), sz=20, bg=(0, 0, 0, 180)) -> np.ndarray:
    pil = Image.fromarray(frame.copy())
    d = ImageDraw.Draw(pil, "RGBA")
    f = _font(sz)
    x, y = pos
    for line in text.split("\n"):
        if not line.strip():
            y += sz + 2
            continue
        bx = d.textbbox((x, y), line, font=f)
        d.rectangle([bx[0] - 4, bx[1] - 2, bx[2] + 4, bx[3] + 2], fill=bg)
        d.text((x, y), line, fill=color, font=f)
        y += sz + 4
    return np.array(pil)


def status_bar(frame: np.ndarray, text: str, tag: str = "RUNNING",
               step: str = "") -> np.ndarray:
    r = frame.copy()
    hf = r.shape[0]
    r[hf - 40:hf, :] = (30, 30, 42)
    pil = Image.fromarray(r)
    d = ImageDraw.Draw(pil)
    f = _font(16)
    cmap = {"RUNNING": (0, 160, 255), "SUCCESS": (40, 200, 100), "FAILED": (255, 70, 70)}
    c = cmap.get(tag, (200, 200, 200))
    d.text((20, hf - 33), f"[{tag}]  {text}", fill=c, font=f)
    if step:
        bx = d.textbbox((0, 0), step, font=f)
        d.text((W - (bx[2] - bx[0]) - 20, hf - 33), step, fill=(150, 150, 160), font=f)
    return np.array(pil)


def glow_border(frame: np.ndarray, color, t=3):
    r = frame.copy()
    hf, wf = r.shape[:2]
    for i in range(t):
        a = max(0.2, 0.9 - i * 0.3)
        c = tuple(int(v * a) for v in color)
        r[i, i:wf - i] = c; r[hf - 1 - i, i:wf - i] = c
        r[i:hf - i, i] = c; r[i:hf - i, wf - 1 - i] = c
    return r


def make_slide(title, subtitle="", body="", bg=(25, 25, 35)):
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    tf = _font(40, True); sf = _font(23); bf = _font(18)
    y = H // 6 if body else H // 4
    for i, line in enumerate(title.split("\n")):
        f2, c = (tf, (255, 255, 255)) if i == 0 else (sf, (0, 160, 255))
        bx = d.textbbox((0, 0), line, font=f2)
        d.text(((W - bx[2] + bx[0]) // 2, y), line, fill=c, font=f2)
        y += 48
    if subtitle:
        y += 8
        for line in subtitle.split("\n"):
            bx = d.textbbox((0, 0), line, font=sf)
            d.text(((W - bx[2] + bx[0]) // 2, y), line, fill=(0, 160, 255), font=sf)
            y += 32
    if body:
        y += 10
        for line in body.split("\n"):
            bx = d.textbbox((0, 0), line, font=bf)
            is_highlight = line.strip().startswith(">>")
            c = (255, 200, 50) if is_highlight else (160, 160, 170)
            d.text(((W - bx[2] + bx[0]) // 2, y), line, fill=c, font=bf)
            y += 26
    return np.array(img)


# ════════════════════════════════════════════════════════════
#  ANIMATION HELPERS
# ════════════════════════════════════════════════════════════

def lerp(a, b, t):
    return tuple(v1 + (v2 - v1) * t for v1, v2 in zip(a, b))


def ease(t):
    if t < 0.5:
        return 2 * t * t
    return 1 - (-2 * t + 2) ** 2 / 2


def hold(frame, dur):
    return [frame] * max(1, int(dur * FPS))


def fade_in(frame, dur=0.4):
    n = max(1, int(dur * FPS))
    f32 = frame.astype(np.float32)
    return [(f32 * i / n).astype(np.uint8) for i in range(n)]


def fade_out(frame, dur=0.4):
    n = max(1, int(dur * FPS))
    f32 = frame.astype(np.float32)
    return [(f32 * (1 - i / n)).astype(np.uint8) for i in range(n)]


def crossfade(a, b, n=12):
    af, bf = a.astype(np.float32), b.astype(np.float32)
    return [(af * (1 - i / n) + bf * (i / n)).astype(np.uint8) for i in range(n)]


# ════════════════════════════════════════════════════════════
#  GRASP ANIMATION (renders intermediate frames via VTK)
# ════════════════════════════════════════════════════════════

def animate_grasp(scene: VTKScene, target_pos: tuple, target_name: str,
                  cam, n_approach=8, n_descend=6, n_close=3, n_lift=6,
                  info_text="", fail_at_lift=False) -> list[np.ndarray]:
    """Animate approach→descend→close→lift.  If fail_at_lift, show SLIP."""
    frames = []
    home = (0.20, 0.0, 0.85)
    pre = (target_pos[0], target_pos[1], target_pos[2] + 0.20)
    grasp = (target_pos[0], target_pos[1], target_pos[2] + 0.06)
    lift = (target_pos[0], target_pos[1], target_pos[2] + 0.28)

    # Phase 1 — approach
    for i in range(n_approach):
        t = ease(i / max(1, n_approach - 1))
        pos = lerp(home, pre, t)
        scene.build_arm(pos, grip_open=True)
        f = scene.render(*cam)
        f = overlay_text(f, info_text, sz=17) if info_text else f
        f = status_bar(f, "Approaching target", "RUNNING", "Approach")
        frames.append(f)

    # Phase 2 — descend
    for i in range(n_descend):
        t = ease(i / max(1, n_descend - 1))
        pos = lerp(pre, grasp, t)
        scene.build_arm(pos, grip_open=True)
        f = scene.render(*cam)
        f = overlay_text(f, info_text, sz=17) if info_text else f
        f = status_bar(f, "Descending to grasp point", "RUNNING", "Descend")
        frames.append(f)

    # Phase 3 — close gripper
    for i in range(n_close):
        t = i / max(1, n_close - 1)
        scene.build_arm(grasp, grip_open=(t < 0.3))
        f = scene.render(*cam)
        f = status_bar(f, "Closing gripper", "RUNNING", "Grasp")
        frames.append(f)

    # Phase 4 — lift (or fail)
    if fail_at_lift:
        # Show brief lift then SLIP
        for i in range(4):
            t = ease(i / 3)
            pos = lerp(grasp, (grasp[0], grasp[1], grasp[2] + 0.08), t)
            scene.build_arm(pos, grip_open=False)
            f = scene.render(*cam)
            f = status_bar(f, "Lifting...", "RUNNING", "Lift")
            frames.append(f)
        # Object falls back — open gripper
        scene.build_arm((grasp[0], grasp[1], grasp[2] + 0.10), grip_open=True)
        f = scene.render(*cam)
        f = overlay_text(f, "FAILURE: SLIP detected!\nObject slipped during lift\nRoot cause: insufficient grip force (30N)",
                         color=(255, 70, 70), sz=19)
        f = status_bar(f, "SLIP — entering self-reflection", "FAILED", "Recovery")
        f = glow_border(f, (255, 70, 70), 3)
        frames.extend(hold(f, 2.2))
        return frames

    # Normal lift with object
    for i in range(n_lift):
        t = ease(i / max(1, n_lift - 1))
        pos = lerp(grasp, lift, t)
        scene.build_arm(pos, grip_open=False)
        # Move object
        dz = (lift[2] - grasp[2]) * t / max(1, n_lift - 1) if i > 0 else 0
        scene.move_object(target_name, dz)
        f = scene.render(*cam)
        if i == n_lift - 1:
            f = status_bar(f, "Grasp successful!", "SUCCESS", "Complete")
            f = glow_border(f, (40, 200, 100), 3)
        else:
            f = status_bar(f, "Lifting object", "RUNNING", "Lift")
        frames.append(f)

    return frames


# ════════════════════════════════════════════════════════════
#  RESULT TABLE SLIDE
# ════════════════════════════════════════════════════════════

def render_results_slide():
    img = Image.new("RGB", (W, H), (25, 25, 35))
    d = ImageDraw.Draw(img)
    hf = _font(28, True); sf = _font(19); bf = _font(17)

    d.text((W // 2 - 180, 18), "Experimental Results", fill=(255, 255, 255), font=hf)
    d.text((W // 2 - 250, 55), "12-task benchmark | 360 trials | Franka Panda 7-DoF",
           fill=(0, 160, 255), font=_font(17))

    # Mini table
    heads = ["Config", "SG(%)", "IT(%)", "LH(%)", "Overall(%)"]
    rows = [
        ("Ours (Full)", "91.7", "64.2", "66.7", "78.3"),
        ("w/o Recovery", "63.3", "33.3", "23.3", "46.7"),
        ("w/o Scene Graph", "91.7", "25.0", "66.7", "65.3"),
        ("w/o HAA-RAG", "50.0", "0.0", "0.0", "25.0"),
    ]
    cx = [70, 320, 460, 580, 700]
    y0 = 100
    for i, h in enumerate(heads):
        d.text((cx[i], y0), h, fill=(0, 160, 255), font=bf)
    d.line([(60, y0 + 24), (W - 200, y0 + 24)], fill=(60, 60, 80), width=1)
    for r, row in enumerate(rows):
        y = y0 + 32 + r * 32
        is_ours = r == 0
        if is_ours:
            d.rectangle([(60, y - 2), (W - 200, y + 26)], fill=(0, 35, 75))
        for c, v in enumerate(row):
            col = (40, 200, 100) if is_ours else ((255, 70, 70) if c >= 1 and not is_ours and float(v) < 50 else (220, 220, 220))
            d.text((cx[c], y), v, fill=col, font=bf)

    # Key insights (right side)
    y_ins = 100
    insights = [
        ("Key Contributions:", (255, 255, 255)),
        ("HAA-RAG: +53.3% vs no-RAG", (40, 200, 100)),
        ("Recovery: +31.6% improvement", (40, 200, 100)),
        ("Scene Graph: +39.2% on IT", (40, 200, 100)),
        ("", (0, 0, 0)),
        ("Deployment:", (255, 255, 255)),
        ("INT4+FP8: 155.5 tok/s", (255, 200, 50)),
        ("6.7 GB VRAM (-61%)", (255, 200, 50)),
        ("RTX 5090 single GPU", (160, 160, 170)),
    ]
    for txt, col in insights:
        if txt:
            d.text((850, y_ins), txt, fill=col, font=_font(16))
        y_ins += 24

    # Bottom bar
    d.text((70, H - 80), "78.7 ± 1.8% over 5 seeds  |  95% CI: [76.4, 81.0]",
           fill=(160, 160, 170), font=_font(16))
    d.text((70, H - 55), "github.com/anonymous/Agentic-RAG-VLM  |  IROS 2026",
           fill=(100, 100, 120), font=_font(14))

    return np.array(img)


# ════════════════════════════════════════════════════════════
#  MAIN COMPOSITION
# ════════════════════════════════════════════════════════════

def compose_video(output_path: str):
    t0 = time.time()
    print("=" * 60)
    print("  IROS 2026 — VTK Simulation Video (1 min, ≤10 MB)")
    print("=" * 60)

    frames: list[np.ndarray] = []

    def add(flist):
        frames.extend(flist)

    def slide(t, sub="", body="", dur=3.0):
        f = make_slide(t, sub, body)
        add(fade_in(f, 0.25)); add(hold(f, dur)); add(fade_out(f, 0.25))

    # Default camera
    cam_default = ((1.05, 0.85, 0.72), (0.40, 0.0, 0.35), (0, 0, 1))
    cam_close   = ((0.85, 0.55, 0.78), (0.45, -0.02, 0.45), (0, 0, 1))
    cam_top     = ((0.45, 0.0, 1.40), (0.45, 0.0, 0.35), (0, -1, 0))

    scene = VTKScene()

    # ── SECTION 1: Title (0-5s) ─────────────────────────────
    print("[1/6] Title...")
    f = make_slide(
        "Agentic RAG-VLM",
        "Affordance-Aware Retrieval-Augmented Generation\n"
        "with Self-Reflective Planning for Robotic Grasping",
        "IROS 2026  |  Supplementary Experiment Video")
    f = glow_border(f, (0, 160, 255), 3)
    add(fade_in(f, 0.6)); add(hold(f, 4.0)); add(fade_out(f, 0.5))

    # ── SECTION 2: Scene setup + overview (5-12s) ───────────
    print("[2/6] Scene overview...")
    # Place all objects
    scene.add_object("cup", "cup", (0.38, -0.12, TABLE_Z), "#cc5533", 1.1)
    scene.add_object("vase", "vase", (0.38, 0.10, TABLE_Z), "#8888ff", 1.1, alpha=0.55)
    scene.add_object("apple", "apple", (0.58, 0.12, TABLE_Z), "#cc2222", 1.0)
    scene.add_object("cube", "cube", (0.55, -0.05, TABLE_Z), "#3355cc", 0.9)
    scene.add_object("bottle", "bottle", (0.70, 0.0, TABLE_Z), "#2266bb", 0.9)
    scene.add_danger_zone(0.38, 0.10, 0.12)

    # Show scene from different cameras
    scene.build_arm((0.20, 0.0, 0.85), grip_open=True)

    # Wide shot
    f = scene.render(*cam_default)
    f = overlay_text(f,
        "Task: Clear cluttered table (Long-Horizon)\n"
        "5 objects | Scene-graph constraints | 4 sub-goals\n"
        "Ceramic cup adjacent to fragile glass vase (δ=0.22m)", sz=17)
    f = status_bar(f, "Scene loaded — planning grasp sequence", "RUNNING", "HAA-RAG Retrieval")
    add(fade_in(f, 0.3)); add(hold(f, 3.5))

    # Top-down view showing spatial layout
    f2 = scene.render(*cam_top)
    f2 = overlay_text(f2,
        "Scene Graph Analysis:\n"
        "  ADJACENT_TO(cup, vase) → Collision Avoidance\n"
        "  dist(cup, vase) = 0.22m < δ_check (0.15m)\n"
        "  → Force × 0.8 | Approach bias -30mm from vase\n"
        "  Order: cup → cube → apple → bottle", sz=16)
    f2 = status_bar(f2, "Scene graph: 4 spatial relations, 1 constraint", "RUNNING", "Scene Graph")
    add(crossfade(f, f2, 10)); add(hold(f2, 4.0))
    add(crossfade(f2, scene.render(*cam_default), 8))

    # Camera orbit to showcase 3D scene
    print("  Camera orbit...")
    n_orbit = 90  # 3.0 seconds
    base_az = 40  # start azimuth in degrees
    for i in range(n_orbit):
        angle = math.radians(base_az + i * (80 / n_orbit))  # sweep 80 degrees
        r_cam = 1.3
        cx = 0.40 + r_cam * math.cos(angle)
        cy = r_cam * math.sin(angle)
        cz = 0.70 + 0.05 * math.sin(i / n_orbit * math.pi)
        orb_f = scene.render((cx, cy, cz), (0.45, 0.0, 0.38), (0, 0, 1))
        orb_f = status_bar(orb_f, "3D scene inspection", "RUNNING", "Overview")
        frames.append(orb_f)

    # ── SECTION 3: Grasp cup (fail then recover) (12-30s) ──
    print("[3/6] Cup grasp with failure & recovery...")

    # Sub-task info
    cup_info = ("Sub-goal 1/4: Grasp Ceramic Cup\n"
                "HAA-RAG: GRASPABLE_HANDLE | Ceramic | Fragility=0.3\n"
                "Constraint: Collision Avoidance (vase at 0.22m)")

    # Attempt 1 — SLIP failure
    fail_frames = animate_grasp(
        scene, (0.38, -0.12, TABLE_Z), "cup", cam_close,
        n_approach=10, n_descend=7, n_close=3, n_lift=0,
        info_text=cup_info, fail_at_lift=True)
    add(fail_frames)

    # Self-reflection slide
    slide("Self-Reflective Recovery",
          "Failure: SLIP (Post-Grasp) | Level 1 Retry",
          "14-type failure taxonomy → Root cause: Force insufficient\n"
          "Ceramic surface friction requires f' = 1.2 × 30N = 36N\n"
          ">> Action: +20% grip force | Same strategy | Same approach\n"
          "Recovery mechanism lifts success 46.7% → 78.3% (+31.6%)", dur=4.5)

    # Attempt 2 — success with corrected params
    print("  Attempt 2: Corrected force → success")
    cup_info2 = ("RETRY 1/4: Cup (corrected: 36N, +20%)\n"
                 "L1 Parameter Tuning | Constraint: active")
    retry_frames = animate_grasp(
        scene, (0.38, -0.12, TABLE_Z), "cup", cam_close,
        n_approach=8, n_descend=6, n_close=3, n_lift=8,
        info_text=cup_info2)
    add(retry_frames)

    # Success hold
    sf = retry_frames[-1] if retry_frames else scene.render(*cam_close)
    sf = overlay_text(sf, "Cup grasped! Recovery: SLIP → L1 → SUCCESS\n"
                         "Vase untouched (constraint satisfied)\n"
                         "Params stored in episodic memory", color=(40, 200, 100), sz=18)
    sf = glow_border(sf, (40, 200, 100), 3)
    add(hold(sf, 2.0)); add(fade_out(sf, 0.2))

    # Remove cup from scene
    scene.remove_object("cup")

    # ── SECTION 4: Grasp cube + apple (30-42s) ─────────────
    print("[4/6] Cube & apple grasps with episodic memory...")

    # Reset arm to home
    scene.build_arm((0.20, 0.0, 0.85), grip_open=True)

    # Cube — straightforward but show RAG
    cube_info = ("Sub-goal 2/4: Grasp Wood Cube\n"
                 "HAA-RAG: GRASPABLE_BODY | Wood | Fragility=0.0\n"
                 "Episodic Memory: reuse force calibration from cup trial")
    # Show planning phase
    plan_f = scene.render(*cam_default)
    plan_f = overlay_text(plan_f, cube_info, sz=18)
    plan_f = status_bar(plan_f, "Planning sub-goal 2/4", "RUNNING", "HAA-RAG + Memory")
    add(hold(plan_f, 1.8))

    cube_frames = animate_grasp(
        scene, (0.55, -0.05, TABLE_Z), "cube", cam_default,
        n_approach=7, n_descend=5, n_close=3, n_lift=6,
        info_text=cube_info)
    add(cube_frames)
    if cube_frames:
        sf2 = overlay_text(cube_frames[-1], "Cube cleared! Memory HIT: 0 re-exploration needed",
                           color=(40, 200, 100), sz=17)
        add(hold(sf2, 1.2))
    scene.remove_object("cube")

    # Reset arm
    scene.build_arm((0.20, 0.0, 0.85), grip_open=True)

    # Apple
    apple_info = ("Sub-goal 3/4: Grasp Apple\n"
                  "HAA-RAG: WRAPPABLE | Organic | Fragility=0.1\n"
                  "Memory: adapted force from cup (ceramic→organic)")    # Show planning phase
    plan_f2 = scene.render(*cam_default)
    plan_f2 = overlay_text(plan_f2, apple_info, sz=18)
    plan_f2 = status_bar(plan_f2, "Planning sub-goal 3/4", "RUNNING", "Episodic Transfer")
    add(hold(plan_f2, 1.8))
    apple_frames = animate_grasp(
        scene, (0.58, 0.12, TABLE_Z), "apple", cam_default,
        n_approach=7, n_descend=5, n_close=3, n_lift=6,
        info_text=apple_info)
    add(apple_frames)
    if apple_frames:
        sf3 = overlay_text(apple_frames[-1],
                           "Apple cleared! Episodic transfer: ceramic→organic mapping",
                           color=(40, 200, 100), sz=17)
        add(hold(sf3, 1.2))
    scene.remove_object("apple")

    # ── SECTION 5: Grasp bottle (42-50s) ────────────────────
    print("[5/6] Bottle grasp — final sub-goal...")
    scene.build_arm((0.20, 0.0, 0.85), grip_open=True)
    scene.clear_extras()  # remove danger zone as vase is still there but no constraint

    bottle_info = ("Sub-goal 4/4: Grasp Plastic Bottle\n"
                   "HAA-RAG: GRASPABLE_BODY | Plastic | Fragility=0.1\n"
                   "Memory HIT: all parameters pre-calibrated")
    # Show planning phase
    plan_f3 = scene.render(*cam_default)
    plan_f3 = overlay_text(plan_f3, bottle_info, sz=18)
    plan_f3 = status_bar(plan_f3, "Planning sub-goal 4/4 (final)", "RUNNING", "Memory HIT")
    add(hold(plan_f3, 1.5))

    bottle_frames = animate_grasp(
        scene, (0.70, 0.0, TABLE_Z), "bottle", cam_default,
        n_approach=7, n_descend=5, n_close=3, n_lift=6,
        info_text=bottle_info)
    add(bottle_frames)

    # Success hold for bottle
    if bottle_frames:
        bf_succ = overlay_text(bottle_frames[-1],
                               "Bottle cleared! 4/4 sub-goals complete",
                               color=(40, 200, 100), sz=17)
        bf_succ = glow_border(bf_succ, (40, 200, 100), 3)
        add(hold(bf_succ, 1.5))

    # Task complete
    scene.remove_object("bottle")
    scene.build_arm((0.20, 0.0, 0.85), grip_open=True)
    clear_f = scene.render(*cam_default)
    clear_f = overlay_text(clear_f,
        "LONG-HORIZON TASK COMPLETE\n"
        "4/4 objects cleared | 1 recovery (SLIP→L1)\n"
        "Episodic memory: 3 parameter transfers\n"
        "Total time: ~37s (avg for LH tasks)", color=(40, 200, 100), sz=19)
    clear_f = glow_border(clear_f, (40, 200, 100), 3)
    add(hold(clear_f, 3.5)); add(fade_out(clear_f, 0.3))

    # ── SECTION 6: Results (50-60s) ─────────────────────
    print("[6/6] Results summary...")
    rf = render_results_slide()
    add(fade_in(rf, 0.3)); add(hold(rf, 8.0)); add(fade_out(rf, 0.3))

    # End card
    ef = make_slide("Agentic RAG-VLM", "IROS 2026  |  Anonymous Submission\n",
                    "Code & data upon acceptance\n"
                    "https://anonymous.4open.science/r/Agentic-RAG-VLM-C1C7")
    ef = glow_border(ef, (0, 160, 255), 3)
    add(fade_in(ef, 0.3)); add(hold(ef, 3.5)); add(fade_out(ef, 0.8))

    scene.close()

    # ── WRITE VIDEO ─────────────────────────────────────────
    total_frames = len(frames)
    dur = total_frames / FPS
    print(f"\nTotal: {total_frames} frames ({dur:.1f} s)")

    # If > 60 s, trim proportionally by dropping hold frames
    max_frames = 60 * FPS
    if total_frames > max_frames:
        # Simple uniform sampling to fit 60 s
        idx = np.linspace(0, total_frames - 1, max_frames, dtype=int)
        frames = [frames[i] for i in idx]
        total_frames = len(frames)
        dur = total_frames / FPS
        print(f"Trimmed to {total_frames} frames ({dur:.1f} s)")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Step 1: Write raw MP4 with OpenCV
    raw_path = output_path.replace(".mp4", "_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_path, fourcc, FPS, (W, H))
    print(f"Writing raw frames to {raw_path}...")
    for i, fr in enumerate(frames):
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{total_frames} ({(i + 1) / total_frames * 100:.0f}%)")
    writer.release()
    raw_mb = os.path.getsize(raw_path) / 1024 / 1024
    print(f"Raw MP4: {raw_mb:.1f} MB")

    # Step 2: Re-encode with H.264 via ffmpeg for ≤10 MB
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg_exe = "ffmpeg"

    # Target ~2 Mbps to maximize quality within 10 MB at ~60s
    target_br = "2000k"
    cmd = [
        ffmpeg_exe, "-y",
        "-i", raw_path,
        "-c:v", "libx264",
        "-preset", "slow",
        "-b:v", target_br,
        "-maxrate", "1500k",
        "-bufsize", "2000k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path,
    ]
    print(f"Re-encoding with H.264 (target {target_br})...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        print(f"ffmpeg stderr: {result.stderr[-500:]}")
        print("Falling back to raw MP4")
        import shutil
        shutil.move(raw_path, output_path)
    else:
        final_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"Final H.264 MP4: {final_mb:.1f} MB")
        # Clean up raw
        try:
            os.remove(raw_path)
        except OSError:
            pass

        # If still > 10 MB, re-encode at lower bitrate
        if final_mb > 10.0:
            print(f"Still {final_mb:.1f} MB > 10 MB, re-encoding at lower bitrate...")
            br2 = int(9.5 * 8 * 1024 / dur)  # kbps for 9.5MB
            cmd2 = [
                ffmpeg_exe, "-y", "-i", output_path,
                "-c:v", "libx264", "-preset", "slow",
                "-b:v", f"{br2}k", "-maxrate", f"{int(br2*1.3)}k",
                "-bufsize", f"{int(br2*2)}k",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                output_path + ".tmp.mp4"]
            subprocess.run(cmd2, capture_output=True, timeout=300)
            import shutil
            shutil.move(output_path + ".tmp.mp4", output_path)
            final_mb = os.path.getsize(output_path) / 1024 / 1024
            print(f"Re-encoded: {final_mb:.1f} MB")

    elapsed = time.time() - t0
    final_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"\n{'=' * 60}")
    print(f"  Output:     {output_path}")
    print(f"  Resolution: {W}×{H}")
    print(f"  FPS:        {FPS}")
    print(f"  Duration:   {dur:.1f} s")
    print(f"  Size:       {final_size:.1f} MB")
    print(f"  Render:     {elapsed:.1f} s")
    print(f"{'=' * 60}")
    return output_path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="IROS 2026 VTK Simulation Video")
    p.add_argument("--output", default="results/iros2026/videos/iros2026_vtk_sim.mp4")
    args = p.parse_args()
    compose_video(args.output)
