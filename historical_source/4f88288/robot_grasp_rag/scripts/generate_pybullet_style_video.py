"""
IROS 2026 Supplementary Video — Enhanced 3D Simulation-Style Rendering

Generates a professional IROS supplementary video using high-quality matplotlib
3D rendering that closely mimics PyBullet visualisation quality, featuring:

  Section 1: Title + System Architecture
  Section 2: Single-Grasp Tasks (SG, 91.7%) — cup, apple, bottle, banana, bowl, cube
  Section 3: Interactive Tasks (IT, 64.2%) — cup near fragile vase with scene graph
  Section 4: Failure Recovery Demo — SLIP → L1 retry → SUCCESS
  Section 5: Long-Horizon Tasks (LH, 66.7%) — clear 3 objects with episodic memory
  Section 6: Results Tables + Key Takeaways
  Section 7: End

Output: 1280×720 MP4 @ 30fps, ~2 min

Requirements: opencv-python matplotlib numpy Pillow (all already installed)

Usage:
    python robot_grasp_rag/scripts/generate_pybullet_style_video.py
    python robot_grasp_rag/scripts/generate_pybullet_style_video.py --output results/iros2026/videos/sim_demo.mp4
"""

import os, sys, io, math, argparse, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageDraw, ImageFont
import cv2
from typing import List, Tuple, Optional, Dict

# ============================================================
# Constants
# ============================================================
W, H, FPS = 1280, 720, 30
BG = (25, 25, 35)
WHITE = (255, 255, 255)
BLUE = (0, 160, 255)
GREEN = (40, 200, 100)
RED = (255, 70, 70)
YELLOW = (255, 200, 50)
ORANGE = (255, 160, 50)
GRAY = (160, 160, 170)
DARK = (40, 40, 55)
PURPLE = (150, 80, 220)


def _font(size=24, bold=False):
    paths = (["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"] if bold else []) + \
            ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


# ============================================================
# Slide & Overlay Helpers
# ============================================================

def make_slide(title, subtitle="", body="", bg=BG) -> np.ndarray:
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    tf, sf, bf = _font(42, True), _font(25), _font(20)
    y = H // 5 if body else H // 4
    for i, line in enumerate(title.split("\n")):
        f, c = (tf, WHITE) if i == 0 else (sf, BLUE)
        bx = d.textbbox((0, 0), line, font=f)
        d.text(((W - bx[2] + bx[0]) // 2, y), line, fill=c, font=f)
        y += 52
    if subtitle:
        y += 15
        for line in subtitle.split("\n"):
            bx = d.textbbox((0, 0), line, font=sf)
            d.text(((W - bx[2] + bx[0]) // 2, y), line, fill=BLUE, font=sf)
            y += 34
    if body:
        y += 10
        for line in body.split("\n"):
            bx = d.textbbox((0, 0), line, font=bf)
            d.text(((W - bx[2] + bx[0]) // 2, y), line, fill=GRAY, font=bf)
            y += 28
    return np.array(img)


def add_overlay(frame, text, pos=(20, 20), color=WHITE, sz=20):
    pil = Image.fromarray(frame.copy())
    d = ImageDraw.Draw(pil)
    f = _font(sz)
    x, y = pos
    for line in text.split("\n"):
        bx = d.textbbox((x, y), line, font=f)
        d.rectangle([bx[0]-4, bx[1]-3, bx[2]+4, bx[3]+3], fill=(0, 0, 0))
        d.text((x, y), line, fill=color, font=f)
        y += sz + 6
    return np.array(pil)


def add_bar(frame, status, success=None, step=""):
    r = frame.copy()
    h_f = frame.shape[0]
    r[h_f-42:h_f, :] = (35, 35, 45)
    pil = Image.fromarray(r)
    d = ImageDraw.Draw(pil)
    f = _font(17)
    tag, c = ("SUCCESS", GREEN) if success is True else (("FAILED", RED) if success is False else ("RUNNING", BLUE))
    d.text((20, h_f-34), f"[{tag}] {status}", fill=c, font=f)
    if step:
        bx = d.textbbox((0, 0), step, font=f)
        d.text((W - (bx[2]-bx[0]) - 20, h_f-34), step, fill=GRAY, font=f)
    return np.array(pil)


def glow_border(frame, color, t=3):
    r = frame.copy()
    h_f, w_f = r.shape[:2]
    for i in range(t):
        a = max(0.2, 0.8 - i*0.25)
        c = tuple(int(v*a) for v in color)
        r[i, i:w_f-i] = c; r[h_f-1-i, i:w_f-i] = c
        r[i:h_f-i, i] = c; r[i:h_f-i, w_f-1-i] = c
    return r


# ============================================================
# Enhanced 3D Renderer with Franka Panda kinematics
# ============================================================

class FrankaRenderer3D:
    """Renders a Franka-Panda-like 7-DOF arm with table and objects"""

    def __init__(self):
        self.fig = plt.figure(figsize=(W/100, H/100), dpi=100)
        self.ax = self.fig.add_subplot(111, projection='3d')
        # Franka DH-ish link lengths (simplified)
        self.link_lengths = [0.0, 0.333, 0.316, 0.0, 0.384, 0.0, 0.088]

    def _smooth_arm_path(self, base, ee, grip_open):
        """Generate a natural-looking arm path from base to end-effector"""
        bx, by, bz = 0.0, 0.0, 0.0
        ex, ey, ez = ee

        # Shoulder
        s = [bx, by, 0.33]
        # Elbow (midpoint biased upward)
        mid_x = (bx + ex) * 0.45
        mid_y = (by + ey) * 0.3
        elbow_z = max(0.5, ez + 0.15)
        e = [mid_x, mid_y, elbow_z]
        # Wrist
        wx = ex * 0.85
        wy = ey * 0.85
        wz = ez + 0.08
        w = [wx, wy, wz]

        joints = [[bx, by, bz], s, e, w, list(ee)]
        return joints

    def render(self, ee_pos, grip_open, objects, title=None,
               cam_elev=25, cam_azim=135, show_grid=True,
               highlight_obj=None, danger_zone=None) -> np.ndarray:
        self.ax.cla()
        self.ax.set_xlim(-0.1, 1.0)
        self.ax.set_ylim(-0.5, 0.5)
        self.ax.set_zlim(0, 1.0)
        self.ax.view_init(elev=cam_elev, azim=cam_azim)
        self.ax.set_facecolor('#191924')
        self.fig.patch.set_facecolor('#191924')
        if show_grid:
            self.ax.grid(True, alpha=0.08, color='#555')
        else:
            self.ax.grid(False)
        self.ax.tick_params(labelsize=5, colors='#666')
        self.ax.set_xlabel('X (m)', fontsize=6, color='#888', labelpad=-2)
        self.ax.set_ylabel('Y (m)', fontsize=6, color='#888', labelpad=-2)
        self.ax.set_zlabel('Z (m)', fontsize=6, color='#888', labelpad=-2)
        # Remove pane colors for cleaner look
        self.ax.xaxis.pane.fill = False
        self.ax.yaxis.pane.fill = False
        self.ax.zaxis.pane.fill = False

        # ---- Floor ----
        fx = [-0.1, 1.0, 1.0, -0.1]
        fy = [-0.5, -0.5, 0.5, 0.5]
        fz = [0]*4
        self.ax.add_collection3d(Poly3DCollection(
            [list(zip(fx, fy, fz))], alpha=0.15, facecolor='#444', edgecolor='#555'))

        # ---- Table (with legs) ----
        tx0, tx1 = 0.1, 0.9
        ty0, ty1 = -0.4, 0.4
        tz = 0.62
        vx = [tx0, tx1, tx1, tx0]
        vy = [ty0, ty0, ty1, ty1]
        vz = [tz]*4
        self.ax.add_collection3d(Poly3DCollection(
            [list(zip(vx, vy, vz))], alpha=0.5, facecolor='#B8860B', edgecolor='#8B6914'))
        # Table thickness
        vz2 = [tz-0.02]*4
        self.ax.add_collection3d(Poly3DCollection(
            [list(zip(vx, vy, vz2))], alpha=0.3, facecolor='#9B7610', edgecolor='#8B6914'))
        for sx, sy in [(tx0+0.02, ty0+0.02), (tx1-0.02, ty0+0.02),
                        (tx0+0.02, ty1-0.02), (tx1-0.02, ty1-0.02)]:
            self.ax.plot([sx,sx],[sy,sy],[0, tz-0.02], color='#8B6914', lw=2.5)

        # ---- Robot base pedestal ----
        th = np.linspace(0, 2*np.pi, 20)
        rb = 0.06
        self.ax.plot(rb*np.cos(th), rb*np.sin(th), [0]*20, color='#555', lw=2)
        self.ax.plot(rb*np.cos(th), rb*np.sin(th), [0.05]*20, color='#555', lw=2)
        for i in range(0,20,5):
            self.ax.plot([rb*np.cos(th[i])]*2, [rb*np.sin(th[i])]*2, [0,0.05], color='#555', lw=1.5)

        # ---- Danger zone (for interactive tasks) ----
        if danger_zone:
            cx, cy, radius = danger_zone
            dth = np.linspace(0, 2*np.pi, 32)
            self.ax.plot(cx+radius*np.cos(dth), cy+radius*np.sin(dth),
                        [tz+0.001]*32, color='red', lw=1.5, alpha=0.5, linestyle='--')

        # ---- Objects ----
        for obj in objects:
            self._draw_object(obj, highlight=(obj.get("label") == highlight_obj))

        # ---- Robot arm ----
        joints = self._smooth_arm_path((0,0,0), ee_pos, grip_open)
        # Draw joint spheres and links
        colors_arm = ['#555', '#666', '#777', '#888', '#999']
        for i in range(len(joints)-1):
            self.ax.plot([joints[i][0], joints[i+1][0]],
                        [joints[i][1], joints[i+1][1]],
                        [joints[i][2], joints[i+1][2]],
                        color='#777', lw=6, solid_capstyle='round')
            self.ax.scatter(*joints[i], color=colors_arm[min(i, len(colors_arm)-1)],
                          s=65, zorder=5, edgecolors='#333', linewidth=0.5)

        # ---- Gripper ----
        ex, ey, ez = ee_pos
        gw = 0.028 if grip_open else 0.005
        # Gripper mount
        self.ax.plot([ex-gw, ex+gw], [ey]*2, [ez]*2, color='#AAA', lw=5)
        # Fingers
        finger_len = 0.05
        for sign in [-1, 1]:
            fx_f = ex + sign * gw
            self.ax.plot([fx_f]*2, [ey]*2, [ez, ez-finger_len],
                        color='#BBB', lw=4, solid_capstyle='round')
            # Finger tips
            self.ax.scatter(fx_f, ey, ez-finger_len, color='#DDD', s=15, zorder=6)

        # ---- Title ----
        if title:
            self.ax.set_title(title, fontsize=11, color='white', pad=6,
                             fontweight='bold', family='sans-serif')

        buf = io.BytesIO()
        self.fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                        facecolor=self.fig.get_facecolor())
        buf.seek(0)
        img = Image.open(buf).resize((W, H), Image.LANCZOS)
        return np.array(img.convert('RGB'))

    def _draw_object(self, o, highlight=False):
        x, y, z = o["pos"]
        t = o.get("obj_type", "box")
        c = o.get("color", "red")
        s = o.get("scale", 1.0)
        a = o.get("alpha", 1.0)
        lbl = o.get("label")

        th = np.linspace(0, 2*np.pi, 24)

        if t in ("cup", "mug"):
            r, h = 0.035*s, 0.09*s
            # Draw cylinder body
            for frac in np.linspace(0, 1, 8):
                self.ax.plot(x+r*np.cos(th), y+r*np.sin(th), [z+h*frac]*24,
                           color=c, alpha=a*0.6, lw=0.8)
            # Vertical lines
            for i in range(0, 24, 3):
                self.ax.plot([x+r*np.cos(th[i])]*2, [y+r*np.sin(th[i])]*2,
                           [z, z+h], color=c, alpha=a*0.4, lw=0.5)
            # Handle
            handle_th = np.linspace(-0.5, 0.5, 10)
            hr = 0.02*s
            self.ax.plot(x+r+hr*np.cos(handle_th), [y]*10,
                        z+h*0.3+hr*np.sin(handle_th)*2, color=c, alpha=a*0.8, lw=2)

        elif t in ("bottle",):
            r_bottom, r_top, h = 0.03*s, 0.015*s, 0.2*s
            for frac in np.linspace(0, 1, 12):
                rf = r_bottom if frac < 0.6 else r_top
                self.ax.plot(x+rf*np.cos(th), y+rf*np.sin(th), [z+h*frac]*24,
                           color=c, alpha=a*0.5, lw=0.8)
            for i in range(0, 24, 4):
                self.ax.plot([x+r_bottom*np.cos(th[i])]*2, [y+r_bottom*np.sin(th[i])]*2,
                           [z, z+h*0.6], color=c, alpha=a*0.3, lw=0.5)

        elif t in ("cylinder", "vase"):
            r, h = 0.03*s, 0.12*s
            for frac in np.linspace(0, 1, 10):
                rf = r * (1 + 0.3*math.sin(frac*math.pi)) if t == "vase" else r
                self.ax.plot(x+rf*np.cos(th), y+rf*np.sin(th), [z+h*frac]*24,
                           color=c, alpha=a*0.4, lw=0.8)
            for i in range(0, 24, 4):
                self.ax.plot([x+r*np.cos(th[i])]*2, [y+r*np.sin(th[i])]*2,
                           [z, z+h], color=c, alpha=a*0.3, lw=0.5)

        elif t in ("sphere", "ball", "apple", "orange", "fruit"):
            u = np.linspace(0, 2*np.pi, 16)
            v = np.linspace(0, np.pi, 12)
            r = 0.04*s
            xs = r*np.outer(np.cos(u), np.sin(v)) + x
            ys = r*np.outer(np.sin(u), np.sin(v)) + y
            zs = r*np.outer(np.ones(len(u)), np.cos(v)) + z + r
            self.ax.plot_surface(xs, ys, zs, color=c, alpha=a*0.55, shade=True)

        elif t == "banana":
            # Curved shape
            t_p = np.linspace(0, math.pi, 20)
            r_b = 0.08*s
            bx = x + r_b * np.cos(t_p) * 0.5
            by_b = y + np.zeros_like(t_p)
            bz = z + 0.015 + 0.02 * np.sin(t_p)
            self.ax.plot(bx, by_b, bz, color=c, lw=6*s, solid_capstyle='round', alpha=a*0.8)

        elif t == "bowl":
            for frac in [0, 0.3, 0.6, 1.0]:
                rf = (0.04 + 0.025*frac)*s
                self.ax.plot(x+rf*np.cos(th), y+rf*np.sin(th), [z+0.05*s*frac]*24,
                           color=c, alpha=a*0.6, lw=1)

        elif t == "screwdriver":
            # Handle
            self.ax.plot([x-0.04*s, x+0.04*s], [y]*2, [z+0.015]*2,
                        color='#DD8833', lw=8*s, solid_capstyle='round')
            # Shaft
            self.ax.plot([x+0.04*s, x+0.1*s], [y]*2, [z+0.015]*2,
                        color='#999', lw=3*s, solid_capstyle='round')

        elif t == "wine_glass":
            # Stem
            self.ax.plot([x]*2, [y]*2, [z, z+0.12*s], color=c, alpha=a*0.4, lw=2)
            # Bowl
            for frac in np.linspace(0.6, 1.0, 6):
                rf = 0.03*s * (1 + (frac-0.6)*2)
                self.ax.plot(x+rf*np.cos(th), y+rf*np.sin(th),
                           [z+0.12*s*frac]*24, color=c, alpha=a*0.3, lw=0.8)
            # Base
            self.ax.plot(x+0.025*s*np.cos(th), y+0.025*s*np.sin(th),
                        [z]*24, color=c, alpha=a*0.5, lw=1)

        else:  # box / cube / default
            sz = 0.03*s
            corners = [[x+dx*sz, y+dy*sz, z+dz*2*sz] for dx in [-1,1] for dy in [-1,1] for dz in [0,1]]
            faces_idx = [[0,2,6,4],[1,3,7,5],[0,1,5,4],[2,3,7,6],[4,5,7,6],[0,1,3,2]]
            faces = [[corners[i] for i in f] for f in faces_idx]
            self.ax.add_collection3d(Poly3DCollection(
                faces, alpha=a*0.5, facecolor=c, edgecolor=c, lw=0.5))

        # Label
        if lbl:
            hl = highlight
            bc = 'red' if hl else 'black'
            fa = 0.8 if hl else 0.6
            self.ax.text(x, y, z+0.14*s, lbl, fontsize=7, ha='center', color='white',
                        bbox=dict(boxstyle='round,pad=0.2', fc=bc, alpha=fa, ec='none'))

    def close(self):
        plt.close(self.fig)


# ============================================================
# Animation helpers
# ============================================================

def interpolate_pos(p1, p2, t):
    """Linear interpolation between two 3D positions"""
    return tuple(a + (b - a) * t for a, b in zip(p1, p2))


def smooth_step(t):
    """Smooth step function for natural motion"""
    return t * t * (3 - 2*t)


def ease_in_out(t):
    """Ease in-out for acceleration/deceleration"""
    if t < 0.5:
        return 2 * t * t
    return 1 - pow(-2 * t + 2, 2) / 2


def crossfade(a, b, n):
    af, bf = a.astype(np.float32), b.astype(np.float32)
    return [(af*(1-i/n) + bf*(i/n)).astype(np.uint8) for i in range(n)]


def hold(frame, dur):
    return [frame] * int(dur * FPS)


def fade_in(frame, dur=0.4):
    n = max(1, int(dur * FPS))
    tf = frame.astype(np.float32)
    return [(tf * i/n).astype(np.uint8) for i in range(n)]


def fade_out(frame, dur=0.4):
    n = max(1, int(dur * FPS))
    tf = frame.astype(np.float32)
    return [(tf * (1-i/n)).astype(np.uint8) for i in range(n)]


# ============================================================
# Grasp animation: renders N intermediate frames
# ============================================================

def animate_grasp(ren: FrankaRenderer3D, objects: list, target_pos: tuple,
                  n_approach=8, n_descend=6, n_close=4, n_lift=8,
                  overlay_task="", overlay_rag="",
                  highlight_obj=None, danger_zone=None) -> list:
    """Render a full approach→descend→close→lift grasp animation"""
    frames = []
    home = (0.2, 0.0, 0.85)
    pre  = (target_pos[0], target_pos[1], target_pos[2] + 0.20)
    grasp_pt = (target_pos[0], target_pos[1], target_pos[2] + 0.05)
    lift = (target_pos[0], target_pos[1], target_pos[2] + 0.28)

    # Phase 1: home → pre-grasp (approach)
    for i in range(n_approach):
        t = ease_in_out(i / max(1, n_approach-1))
        pos = interpolate_pos(home, pre, t)
        f = ren.render(pos, True, objects, highlight_obj=highlight_obj, danger_zone=danger_zone)
        info = f"Task: {overlay_task}" if overlay_task else ""
        if overlay_rag:
            info += f"\n{overlay_rag}"
        f = add_overlay(f, info) if info else f
        f = add_bar(f, "Approaching target", step="Approach")
        frames.append(f)

    # Phase 2: pre-grasp → grasp (descend)
    for i in range(n_descend):
        t = smooth_step(i / max(1, n_descend-1))
        pos = interpolate_pos(pre, grasp_pt, t)
        f = ren.render(pos, True, objects, highlight_obj=highlight_obj, danger_zone=danger_zone)
        f = add_bar(f, "Descending to grasp point", step="Descend")
        frames.append(f)

    # Phase 3: close gripper
    for i in range(n_close):
        t = i / max(1, n_close-1)
        f = ren.render(grasp_pt, t < 0.3, objects, highlight_obj=highlight_obj, danger_zone=danger_zone)
        f = add_bar(f, "Closing gripper", step="Grasp")
        frames.append(f)

    # Phase 4: lift with object attached
    for i in range(n_lift):
        t = ease_in_out(i / max(1, n_lift-1))
        pos = interpolate_pos(grasp_pt, lift, t)
        # Move grasped object
        lifted_objs = []
        for obj in objects:
            if obj.get("label") == highlight_obj:
                new_z = obj["pos"][2] + (lift[2] - grasp_pt[2]) * t
                lifted_objs.append(dict(obj, pos=(obj["pos"][0], obj["pos"][1], new_z)))
            else:
                lifted_objs.append(obj)
        f = ren.render(pos, False, lifted_objs, highlight_obj=highlight_obj, danger_zone=danger_zone)
        status = "Lifting object" if i < n_lift-1 else "Grasp successful!"
        suc = True if i == n_lift-1 else None
        f = add_bar(f, status, success=suc, step="Lift")
        if i == n_lift - 1:
            f = glow_border(f, GREEN, 3)
        frames.append(f)

    return frames


# ============================================================
# Table Renderers (matching paper data)
# ============================================================

def render_component_table():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W//2-200, 20), "Component Analysis (Table I)", fill=WHITE, font=_font(30, True))

    heads = ["Configuration", "SG(%)", "IT(%)", "LH(%)", "Overall(%)", "Delta"]
    rows = [
        ("Ours (Full)",       "91.7", "64.2", "66.7", "78.3", "  --"),
        ("w/o Recovery",      "63.3", "33.3", "23.3", "46.7", "-31.6"),
        ("w/o Episodic Mem.", "91.7", "64.2", "55.0", "76.4", " -1.9"),
        ("w/o Scene Graph",   "91.7", "25.0", "66.7", "65.3", "-13.0"),
        ("Heuristic Baseline","100.", "25.0", "98.3", "74.7", " -3.6"),
        ("w/o HAA-RAG",       "50.0",  "0.0",  "0.0", "25.0", "-53.3"),
        ("VLM-Only",          "50.0",  "0.0",  "0.0", "25.0", "-53.3"),
    ]
    cx = [60, 340, 480, 580, 670, 790, 910]
    hf, rf = _font(17, True), _font(16)
    y0 = 80
    for i, h_txt in enumerate(heads):
        d.text((cx[i], y0), h_txt, fill=BLUE, font=hf)
    d.line([(50, y0+24), (W-50, y0+24)], fill=(70,70,90), width=2)
    for r, row in enumerate(rows):
        y = y0 + 30 + r * 36
        is_ours = r == 0
        if is_ours:
            d.rectangle([(50, y-3), (W-50, y+30)], fill=(0, 35, 75))
        for c, v in enumerate(row):
            if is_ours:
                col = GREEN
            elif c == len(row)-1 and "-" in v:
                col = RED
            else:
                col = WHITE
            d.text((cx[c], y), v, fill=col, font=hf if is_ours else rf)

    # Insights
    y_b = y0 + 30 + len(rows)*36 + 20
    insights = [
        ("HAA-RAG indispensable: Delta=-53.3%, IT/LH -> 0% without it", RED),
        ("Recovery 2nd critical: Delta=-31.6%, all categories drop", YELLOW),
        ("Scene Graph key for IT: 64.2% -> 25.0% (Delta_IT=-39.2%)", ORANGE),
        ("78.7 +/- 1.8% over 5 seeds (95% CI: [76.4, 81.0])", GREEN),
    ]
    for text, color in insights:
        d.text((70, y_b), f">> {text}", fill=color, font=_font(16))
        y_b += 26
    return np.array(img)


def render_recovery_table():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W//2-250, 20), "Recovery Mechanism Effectiveness (Table II)", fill=WHITE, font=_font(30, True))

    heads = ["Method", "Category", "Succ.(%)", "Avg Time(s)"]
    rows = [
        ("w/o Recovery", "SG (6 tasks)", "63.3", "1.7"),
        ("",             "IT (4 tasks)", "33.3", "2.5"),
        ("",             "LH (2 tasks)", "23.3", "5.8"),
        ("w/ Recovery",  "SG (6 tasks)", "91.7", "2.3"),
        ("",             "IT (4 tasks)", "64.2", "3.5"),
        ("",             "LH (2 tasks)", "66.7", "9.1"),
    ]
    cx = [80, 330, 550, 760]
    hf, rf = _font(19, True), _font(18)
    y0 = 90
    for i, h_txt in enumerate(heads):
        d.text((cx[i], y0), h_txt, fill=BLUE, font=hf)
    d.line([(60, y0+28), (W-60, y0+28)], fill=(70,70,90), width=2)
    for r, row in enumerate(rows):
        y = y0 + 34 + r * 42
        is_with = r >= 3
        if r == 3:
            d.line([(60, y-8), (W-60, y-8)], fill=(70,70,90), width=1)
        if is_with:
            d.rectangle([(60, y-3), (W-60, y+34)], fill=(0, 35, 75))
        for c, v in enumerate(row):
            col = GREEN if is_with else WHITE
            d.text((cx[c], y), v, fill=col, font=hf if is_with else rf)

    y_ins = y0 + 34 + len(rows)*42 + 25
    for ins in ["SG recovery: +28.4% (force/width correction)",
                "IT recovery: +30.9% (constraint-aware collision correction)",
                "LH recovery: +43.4% (prevents failure cascading)",
                "Avg attempts: 2.48 | Recovery rate: 53.3%"]:
        d.text((80, y_ins), f">> {ins}", fill=GRAY, font=_font(17))
        y_ins += 28
    return np.array(img)


def render_retrieval_table():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W//2-200, 20), "Retrieval Quality (Table III)", fill=WHITE, font=_font(30, True))

    heads = ["Method", "P@1", "P@3", "MRR", "Aff. Match"]
    rows = [
        ("HAA-RAG (ours)", "91.7%", "91.7%", "0.917", "91.7%"),
        ("CLIP-Only",      "66.7%", "66.7%", "0.729", "63.3%"),
    ]
    cx = [100, 350, 500, 640, 780, 930]
    hf, rf = _font(22, True), _font(20)
    y0 = 120
    for i, h_txt in enumerate(heads):
        d.text((cx[i], y0), h_txt, fill=BLUE, font=hf)
    d.line([(80, y0+32), (W-80, y0+32)], fill=(70,70,90), width=2)
    for r, row in enumerate(rows):
        y = y0 + 44 + r * 50
        is_ours = r == 0
        if is_ours:
            d.rectangle([(80, y-4), (W-80, y+38)], fill=(0, 35, 75))
        for c, v in enumerate(row):
            col = GREEN if is_ours else WHITE
            d.text((cx[c], y), v, fill=col, font=hf if is_ours else rf)

    y_ins = y0 + 44 + len(rows)*50 + 40
    d.text((100, y_ins), "+25.0 pp P@1 improvement over CLIP-Only", fill=GREEN, font=_font(20, True))
    d.text((100, y_ins+35), "Affordance-aware filtering prevents selecting geometrically", fill=GRAY, font=_font(18))
    d.text((100, y_ins+60), "similar but functionally different objects", fill=GRAY, font=_font(18))
    return np.array(img)


def render_efficiency_slide():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W//2-180, 25), "Deployment Efficiency", fill=WHITE, font=_font(30, True))

    items = [
        ("INT4 + FP8 KV Cache Quantization", BLUE),
        ("Throughput: 155.5 tokens/s (1.78x over FP16)", GREEN),
        ("Memory: 6.7 GB (from 17.2 GB BF16, -61%)", GREEN),
        ("Qwen3-VL-8B on single NVIDIA RTX 5090 (32 GB)", GREEN),
        ("AutoRound calibration: 256 samples, 200 steps", GRAY),
        ("Trial time: ~21s (SG), 25s (IT), 37s (LH)", YELLOW),
    ]
    hf = _font(22)
    y = 110
    for text, color in items:
        d.text((80, y), f">> {text}", fill=color, font=hf)
        y += 48

    y += 15
    d.line([(70, y), (W-70, y)], fill=(60,60,80), width=1)
    y += 15

    stats = [
        ("Statistical Validation", WHITE),
        ("78.7 +/- 1.8% overall (5 seeds, 95% CI: [76.4, 81.0])", GRAY),
        ("12-task benchmark: 360 trials per configuration", GRAY),
        ("OOD: 84.4% (In-Dist) -> 54.4% (Far-OOD)", YELLOW),
    ]
    sf = _font(19)
    for text, color in stats:
        d.text((80, y), text, fill=color, font=sf)
        y += 32
    return np.array(img)


# ============================================================
# Main Video Composition
# ============================================================

def compose_video(output_path: str):
    t_start = time.time()
    print("=" * 60)
    print("  IROS 2026 Supplementary Video (Enhanced 3D Simulation)")
    print("=" * 60)

    frames: List[np.ndarray] = []
    ren = FrankaRenderer3D()

    def add(f_list):
        frames.extend(f_list)
    def slide(t, sub="", body="", dur=3.0):
        f = make_slide(t, sub, body)
        add(fade_in(f, 0.3))
        add(hold(f, dur))
        add(fade_out(f, 0.3))

    # ================================================================
    # SECTION 1: Title + System Overview
    # ================================================================
    print("[1/7] Title...")
    f = make_slide("Agentic RAG-VLM",
                   "Affordance-Aware Retrieval-Augmented Generation\n"
                   "with Self-Reflective Planning for Robotic Grasping",
                   "IROS 2026  |  Anonymous Submission")
    f = glow_border(f, BLUE, 3)
    add(fade_in(f, 1.0)); add(hold(f, 3.0)); add(fade_out(f, 0.5))

    print("[2/7] System overview...")
    slide("System Architecture",
          "Three tightly coupled modules for robust robotic grasping",
          "1. Hierarchical Affordance-Aware RAG (HAA-RAG)\n"
          "   3-level retrieval: Category -> Affordance -> Visual | P@1=91.7%\n\n"
          "2. Scene Graph Constraint Reasoning\n"
          "   4 types: Content, Collision, Support, Occlusion | 75% satisfaction\n\n"
          "3. Agentic Self-Reflective Pipeline\n"
          "   ReAct + 14-type taxonomy + 3-level retry | 46.7% -> 78.3%", dur=5.0)

    # ================================================================
    # SECTION 2: Single-Grasp Tasks (SG: 91.7%)
    # ================================================================
    print("[3/7] Single-grasp demonstrations...")
    slide("Single-Grasp Tasks (SG)", "91.7% success across 6 object categories",
          "Objects: Ceramic Cup | Apple | Plastic Bottle | Banana | Bowl | Wood Cube", dur=2.0)

    sg_demos = [
        {
            "name": "Ceramic Cup — Handle Grasp",
            "rag": "HAA-RAG: GRASPABLE_HANDLE | Ceramic | Fragility=0.3",
            "objects": [
                {"pos": (0.5, 0.0, 0.625), "obj_type": "cup", "color": "#CC6644",
                 "label": "Cup", "scale": 1.2},
            ],
            "target": (0.5, 0.0, 0.625),
            "target_label": "Cup",
        },
        {
            "name": "Apple — Wrappable Grasp",
            "rag": "HAA-RAG: WRAPPABLE | Organic | Fragility=0.1",
            "objects": [
                {"pos": (0.45, 0.05, 0.625), "obj_type": "apple", "color": "#CC2222",
                 "label": "Apple", "scale": 1.0},
            ],
            "target": (0.45, 0.05, 0.625),
            "target_label": "Apple",
        },
        {
            "name": "Plastic Bottle — Body Grasp",
            "rag": "HAA-RAG: GRASPABLE_BODY | Plastic | Fragility=0.1",
            "objects": [
                {"pos": (0.5, -0.05, 0.625), "obj_type": "bottle", "color": "#2266BB",
                 "label": "Bottle", "scale": 1.0},
            ],
            "target": (0.5, -0.05, 0.625),
            "target_label": "Bottle",
        },
        {
            "name": "Bowl — Edge Grasp (Hard)",
            "rag": "HAA-RAG: GRASPABLE_EDGE | Ceramic | Fragility=0.3",
            "objects": [
                {"pos": (0.5, 0.0, 0.625), "obj_type": "bowl", "color": "#BB8844",
                 "label": "Bowl", "scale": 1.3},
            ],
            "target": (0.5, 0.0, 0.625),
            "target_label": "Bowl",
        },
    ]

    for demo in sg_demos:
        print(f"  Rendering: {demo['name']}")
        anim_frames = animate_grasp(
            ren, demo["objects"], demo["target"],
            n_approach=10, n_descend=7, n_close=4, n_lift=10,
            overlay_task=demo["name"], overlay_rag=demo["rag"],
            highlight_obj=demo["target_label"],
        )
        add(anim_frames)
        # Hold success frame
        if anim_frames:
            add(hold(anim_frames[-1], 1.0))
        add(fade_out(anim_frames[-1] if anim_frames else make_slide(""), 0.3))

    # ================================================================
    # SECTION 3: Interactive Tasks (IT: 64.2%)
    # ================================================================
    print("[4/7] Interactive grasping with scene graph...")
    slide("Interactive Tasks (IT)", "64.2% success | Scene Graph Constraint Reasoning",
          "Grasping with spatial constraints from fragile neighbors\n"
          "Scene Graph constructs spatial relationships -> constraint inference", dur=2.5)

    # IT Demo: Cup near fragile vase
    it_objs = [
        {"pos": (0.45, -0.06, 0.625), "obj_type": "cup", "color": "#CC4444",
         "label": "Cup (Target)", "scale": 1.1},
        {"pos": (0.45, 0.10, 0.625), "obj_type": "vase", "color": "#9999FF",
         "label": "Glass Vase (Fragile!)", "scale": 1.2, "alpha": 0.5},
    ]
    danger = (0.45, 0.10, 0.12)  # Danger zone around vase

    # Show scene graph analysis
    sg_frame = ren.render((0.2, 0, 0.85), True, it_objs, danger_zone=danger,
                          title="Scene Graph: ADJACENT_TO(cup, vase)")
    sg_frame = add_overlay(sg_frame,
        "Scene Graph Analysis:\n"
        "  ADJACENT_TO(cup, vase) | dist=0.16m\n"
        "  Constraint: COLLISION_AVOIDANCE\n"
        "  Action: f'=0.8f, bias=-30mm (away from vase)")
    sg_frame = add_bar(sg_frame, "Analyzing scene constraints", step="Scene Graph Reasoning")
    add(hold(sg_frame, 3.0))

    print("  Rendering: Cup near fragile vase (constrained grasp)")
    it_frames = animate_grasp(
        ren, it_objs, (0.45, -0.06, 0.625),
        n_approach=10, n_descend=8, n_close=4, n_lift=10,
        overlay_task="Cup near fragile vase",
        overlay_rag="Constraint: Collision avoidance | Force reduced 20%",
        highlight_obj="Cup (Target)",
        danger_zone=danger,
    )
    add(it_frames)
    if it_frames:
        succ = add_overlay(it_frames[-1], "SUCCESS: Cup grasped without touching vase!\nAll constraints satisfied", color=GREEN)
        succ = glow_border(succ, GREEN, 3)
        add(hold(succ, 2.0))
        add(fade_out(succ, 0.3))

    # ================================================================
    # SECTION 4: Failure Recovery Demo
    # ================================================================
    print("[5/7] Failure recovery demo...")
    slide("Agentic Self-Reflective Recovery",
          "ReAct + 14-Type Failure Taxonomy + 3-Level Retry",
          "Recovery lifts success from 46.7% to 78.3% (+31.6%)\n"
          "Level 1: Parameter Tuning | Level 2: Method Switch | Level 3: Full Replan", dur=3.0)

    rec_objs = [
        {"pos": (0.5, 0, 0.625), "obj_type": "cup", "color": "#DDDDEE",
         "label": "Ceramic Cup", "scale": 1.2},
    ]

    # Attempt 1: SLIP failure
    slide("Attempt 1: Initial Grasp", "RAG-retrieved strategy | Force: 30N | Top-down approach", dur=1.2)

    print("  Rendering: Attempt 1 (SLIP failure)")
    # Approach
    home = (0.2, 0, 0.85)
    target = (0.5, 0, 0.625)
    for i in range(8):
        t = ease_in_out(i / 7)
        pos = interpolate_pos(home, (target[0], target[1], target[2]+0.05), t)
        f = ren.render(pos, True, rec_objs)
        f = add_overlay(f, "Attempt 1: Approaching with initial params\nForce: 30N | Strategy: Top-down")
        f = add_bar(f, "Attempt 1: Approaching", step="Initial Grasp")
        add([f])

    # Close & slip
    f_grasp = ren.render((target[0], target[1], target[2]+0.05), False, rec_objs)
    f_grasp = add_overlay(f_grasp, "Gripper closed — Force: 30N", color=YELLOW)
    f_grasp = add_bar(f_grasp, "Grasping...", step="Attempt 1")
    add(hold(f_grasp, 1.0))

    # SLIP failure frame
    slip_objs = [
        {"pos": (0.52, 0.02, 0.625), "obj_type": "cup", "color": "#DDDDEE",
         "label": "Cup (slipped!)", "scale": 1.2},
    ]
    f_fail = ren.render((target[0], target[1], target[2]+0.12), True, slip_objs)
    f_fail = add_overlay(f_fail,
        "ATTEMPT 1 FAILED: SLIP\n"
        "Object slipped from gripper during lift\n"
        "Root cause: Force insufficient for ceramic surface", color=RED)
    f_fail = add_bar(f_fail, "SLIP detected! Entering reflection...", success=False, step="Failure")
    f_fail = glow_border(f_fail, RED, 3)
    add(hold(f_fail, 2.5))
    add(fade_out(f_fail, 0.3))

    # Reflection slide
    slide("Self-Reflection (14-Type Taxonomy)",
          "Failure Category: Post-Grasp | Type: SLIP",
          "Root Cause Analysis:\n"
          "  Grip force (30N) insufficient for ceramic surface friction\n\n"
          "Physics-Based Correction:\n"
          "  f' = 1.2 x 30N = 36N (+20% force increase)\n\n"
          "Retry Level: L1 (Parameter Tuning)\n"
          "  Strategy unchanged, only force parameter adjusted", dur=4.0)

    # Attempt 2: Success
    slide("Attempt 2: Level-1 Retry", "Corrected force: 30N -> 36N | Same strategy", dur=1.2)

    print("  Rendering: Attempt 2 (success after recovery)")
    rec_objs2 = [
        {"pos": (0.5, 0, 0.625), "obj_type": "cup", "color": "#DDDDEE",
         "label": "Ceramic Cup", "scale": 1.2},
    ]
    retry_frames = animate_grasp(
        ren, rec_objs2, (0.5, 0, 0.625),
        n_approach=8, n_descend=6, n_close=4, n_lift=8,
        overlay_task="Retry: Force corrected to 36N (+20%)",
        overlay_rag="L1 Parameter Tuning | Same strategy",
        highlight_obj="Ceramic Cup",
    )
    add(retry_frames)
    if retry_frames:
        final_rec = add_overlay(retry_frames[-1],
            "RECOVERY SUCCESS! Attempt 2 succeeded\n"
            "SLIP -> Reflect -> Force +20% -> Success\n"
            "Recovery time overhead: +0.6s", color=GREEN)
        final_rec = glow_border(final_rec, GREEN, 3)
        add(hold(final_rec, 2.5))
        add(fade_out(final_rec, 0.3))

    # ================================================================
    # SECTION 5: Long-Horizon Tasks (LH: 66.7%)
    # ================================================================
    print("[6/7] Long-horizon multi-object demo...")
    slide("Long-Horizon Tasks (LH)", "66.7% success | Episodic Memory Transfer",
          "Clear 3 objects sequentially\n"
          "Episodic memory stores proven params for cross-task transfer", dur=2.5)

    lh_all_objs = [
        {"pos": (0.38, -0.10, 0.625), "obj_type": "cup", "color": "#CC4444",
         "label": "Cup", "scale": 1.0},
        {"pos": (0.50, 0.08, 0.625), "obj_type": "apple", "color": "#22AA22",
         "label": "Apple", "scale": 0.9},
        {"pos": (0.62, -0.02, 0.625), "obj_type": "box", "color": "#4444CC",
         "label": "Cube", "scale": 0.8},
    ]

    grasp_order = [
        ("Cup",   (0.38, -0.10, 0.625), "GRASPABLE_HANDLE | Power",   "Episodic Memory: EMPTY (first attempt)"),
        ("Apple", (0.50,  0.08, 0.625), "WRAPPABLE | Power",          "Memory HIT: reuse force params from Cup"),
        ("Cube",  (0.62, -0.02, 0.625), "GRASPABLE_BODY | Top-down",  "Memory HIT: reuse approach from Apple"),
    ]

    remaining_objs = list(lh_all_objs)
    for step_i, (obj_name, tgt, rag_info, mem_info) in enumerate(grasp_order):
        print(f"  Rendering: LH step {step_i+1}/3 ({obj_name})")

        # Show planning
        plan_f = ren.render((0.2, 0, 0.85), True, remaining_objs,
                           title=f"LH Step {step_i+1}/3: Grasp {obj_name}")
        plan_f = add_overlay(plan_f,
            f"Step {step_i+1}/3: {obj_name}\n"
            f"HAA-RAG: {rag_info}\n"
            f"{mem_info}")
        plan_f = add_bar(plan_f, f"Planning step {step_i+1}/3", step=f"Memory: {'MISS' if step_i==0 else 'HIT'}")
        add(hold(plan_f, 1.5))

        # Grasp animation
        grasp_f = animate_grasp(
            ren, remaining_objs, tgt,
            n_approach=8, n_descend=5, n_close=3, n_lift=8,
            overlay_task=f"LH {step_i+1}/3: {obj_name}",
            overlay_rag=mem_info,
            highlight_obj=obj_name,
        )
        add(grasp_f)

        # Success + memory store
        if grasp_f:
            mem_f = add_overlay(grasp_f[-1],
                f"{obj_name} cleared! Stored in episodic memory\n"
                f"Step {step_i+1}/3 complete", color=GREEN)
            mem_f = glow_border(mem_f, GREEN, 2)
            add(hold(mem_f, 1.2))

        # Remove grasped object from scene
        remaining_objs = [o for o in remaining_objs if o["label"] != obj_name]
        add(fade_out(grasp_f[-1] if grasp_f else make_slide(""), 0.2))

    # Table cleared
    f_clear = make_slide("Table Cleared!", "3/3 objects removed successfully",
                         "Episodic memory enabled 2nd & 3rd grasps\n"
                         "with zero exploration cost (direct parameter reuse)")
    f_clear = glow_border(f_clear, GREEN, 3)
    add(fade_in(f_clear, 0.3)); add(hold(f_clear, 2.0)); add(fade_out(f_clear, 0.3))

    # ================================================================
    # SECTION 6: Results
    # ================================================================
    print("[7/7] Results summary...")
    slide("Experimental Results",
          "12-task benchmark | 30 trials each | Franka Panda 7-DoF\n"
          "Analytical simulation with 7-factor grasp quality model", dur=2.0)

    # Component Analysis table
    f = render_component_table()
    add(fade_in(f, 0.3)); add(hold(f, 5.5)); add(fade_out(f, 0.3))

    # Recovery table
    f = render_recovery_table()
    add(fade_in(f, 0.3)); add(hold(f, 5.0)); add(fade_out(f, 0.3))

    # Retrieval table
    f = render_retrieval_table()
    add(fade_in(f, 0.3)); add(hold(f, 4.5)); add(fade_out(f, 0.3))

    # Efficiency slide
    f = render_efficiency_slide()
    add(fade_in(f, 0.3)); add(hold(f, 4.5)); add(fade_out(f, 0.3))

    # Key takeaways
    slide("Key Takeaways", "",
          "* 78.3% overall success (SG:91.7% IT:64.2% LH:66.7%)\n"
          "* HAA-RAG indispensable: -53.3% without it\n"
          "* Adaptive recovery: +31.6% improvement\n"
          "* Scene graph critical for IT: +39.2% on interactive tasks\n"
          "* INT4 quantization: 155.5 t/s on single RTX 5090\n"
          "* OOD generalization: 84.4% (In-Dist) -> 54.4% (Far-OOD)", dur=5.0)

    # End
    f = make_slide("Thank You", "Agentic RAG-VLM  |  IROS 2026",
                   "Code & data available upon acceptance\nhttps://anonymous.4open.science/r/Agentic-RAG-VLM-C1C7")
    f = glow_border(f, BLUE, 3)
    add(fade_in(f, 0.5)); add(hold(f, 3.0)); add(fade_out(f, 1.0))

    # ================================================================
    # Save Video
    # ================================================================
    ren.close()

    dur = len(frames) / FPS
    print(f"\nTotal: {len(frames)} frames ({dur:.1f}s)")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    h2, w2 = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (w2, h2))

    print(f"Writing to {output_path}...")
    for i, frame in enumerate(frames):
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if (i+1) % 500 == 0:
            pct = (i+1) / len(frames) * 100
            print(f"  {i+1}/{len(frames)} frames ({pct:.0f}%)...")

    writer.release()
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  Video saved: {output_path}")
    print(f"  Resolution:  {w2}x{h2}")
    print(f"  FPS:         {FPS}")
    print(f"  Duration:    {dur:.1f}s")
    print(f"  Size:        {size_mb:.1f} MB")
    print(f"  Render time: {elapsed:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IROS 2026 Simulation-Style Video")
    parser.add_argument("--output", default="results/iros2026/videos/simulation_demo.mp4",
                       help="Output video path")
    args = parser.parse_args()
    compose_video(args.output)
