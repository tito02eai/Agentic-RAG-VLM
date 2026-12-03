"""
IROS 2026 Supplementary Video Generator (Optimized)

Generates a professional demonstration video using a keyframe approach:
  - 3D scenes rendered as sparse keyframes via matplotlib
  - Text slides, tables, overlays via PIL (fast)
  - Smooth animation via cross-fade between keyframes

Output: 1280x720 MP4 @ 30fps, ~90s duration

Requirements: opencv-python matplotlib numpy Pillow

Usage:
    python robot_grasp_rag/scripts/generate_iros_video.py
"""

import os, sys, io, math, argparse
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
GRAY = (160, 160, 170)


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
# Slide builders (PIL-based, instant)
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
        d.rectangle([bx[0]-4, bx[1]-3, bx[2]+4, bx[3]+3], fill=(0, 0, 0, 180))
        d.text((x, y), line, fill=color, font=f)
        y += sz + 6
    return np.array(pil)


def add_bar(frame, status, success=None, step=""):
    r = frame.copy()
    h = frame.shape[0]
    r[h-42:h, :] = (35, 35, 45)
    pil = Image.fromarray(r)
    d = ImageDraw.Draw(pil)
    f = _font(17)
    tag, c = ("SUCCESS", GREEN) if success is True else (("FAILED", RED) if success is False else ("RUNNING", BLUE))
    d.text((20, h-34), f"[{tag}] {status}", fill=c, font=f)
    if step:
        bx = d.textbbox((0, 0), step, font=f)
        d.text((W - (bx[2]-bx[0]) - 20, h-34), step, fill=GRAY, font=f)
    return np.array(pil)


def glow_border(frame, color, t=3):
    r = frame.copy()
    h, w = r.shape[:2]
    for i in range(t):
        a = max(0.2, 0.8 - i*0.25)
        c = tuple(int(v*a) for v in color)
        r[i, i:w-i] = c; r[h-1-i, i:w-i] = c
        r[i:h-i, i] = c; r[i:h-i, w-1-i] = c
    return r


# ============================================================
# 3D Scene Renderer (renders sparse keyframes)
# ============================================================

class Renderer3D:
    def __init__(self):
        self.fig = plt.figure(figsize=(W/100, H/100), dpi=100)
        self.ax = self.fig.add_subplot(111, projection='3d')

    def render(self, ee_pos, grip_open, objects, title=None) -> np.ndarray:
        self.ax.cla()
        self.ax.set_xlim(-0.1, 1.0); self.ax.set_ylim(-0.5, 0.5); self.ax.set_zlim(0, 1.0)
        self.ax.view_init(elev=25, azim=135)
        self.ax.set_facecolor('#1E1E2A'); self.fig.patch.set_facecolor('#1E1E2A')
        self.ax.grid(True, alpha=0.12)
        self.ax.tick_params(labelsize=5, colors='gray')
        self.ax.set_xlabel('X', fontsize=7, color='gray')
        self.ax.set_ylabel('Y', fontsize=7, color='gray')
        self.ax.set_zlabel('Z', fontsize=7, color='gray')

        # Table
        vx = [0.1, 0.9, 0.9, 0.1]; vy = [-0.4, -0.4, 0.4, 0.4]; vz = [0.62]*4
        self.ax.add_collection3d(Poly3DCollection(
            [list(zip(vx, vy, vz))], alpha=0.35, facecolor='#B8860B', edgecolor='#8B6914'))
        for lx, ly in [(0.15,-0.35),(0.85,-0.35),(0.15,0.35),(0.85,0.35)]:
            self.ax.plot([lx,lx],[ly,ly],[0,0.62], color='#8B6914', lw=2)

        # Robot arm (simplified segments)
        base = [0,0,0]; shoulder = [0,0,0.35]
        elbow = [0.15, ee_pos[1]*0.3, 0.55]
        wrist = [ee_pos[0]*0.7, ee_pos[1]*0.6, ee_pos[2]+0.15]
        ee = list(ee_pos)
        segs = [base, shoulder, elbow, wrist, ee]
        for i in range(len(segs)-1):
            self.ax.plot([segs[i][0],segs[i+1][0]], [segs[i][1],segs[i+1][1]],
                         [segs[i][2],segs[i+1][2]], color='#666', lw=5, solid_capstyle='round')
            self.ax.scatter(*segs[i], color='#888', s=50, zorder=5)
        # Gripper
        gw = 0.025 if grip_open else 0.005
        for sign in [-1, 1]:
            self.ax.plot([ee[0]+sign*gw]*2, [ee[1]]*2, [ee[2], ee[2]-0.045],
                         color='#999', lw=4)
        self.ax.plot([ee[0]-gw, ee[0]+gw], [ee[1]]*2, [ee[2]]*2, color='#999', lw=4)

        # Objects
        for obj in objects:
            self._obj(obj)

        if title:
            self.ax.set_title(title, fontsize=11, color='white', pad=8)

        buf = io.BytesIO()
        self.fig.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                         facecolor=self.fig.get_facecolor())
        buf.seek(0)
        img = Image.open(buf).resize((W, H), Image.LANCZOS)
        return np.array(img.convert('RGB'))

    def _obj(self, o):
        x, y, z = o["pos"]; t = o.get("obj_type", "box"); c = o.get("color", "red")
        s = o.get("scale", 1.0); a = o.get("alpha", 1.0)
        lbl = o.get("label")
        th = np.linspace(0, 2*np.pi, 16)
        if t in ("cup","bottle","cylinder"):
            r, h = 0.03*s, 0.08*s
            self.ax.plot(x+r*np.cos(th), y+r*np.sin(th), [z]*16, color=c, alpha=a, lw=1)
            self.ax.plot(x+r*np.cos(th), y+r*np.sin(th), [z+h]*16, color=c, alpha=a, lw=1)
            for i in range(0,16,4):
                self.ax.plot([x+r*np.cos(th[i])]*2, [y+r*np.sin(th[i])]*2, [z,z+h], color=c, alpha=a, lw=1)
        elif t in ("sphere","ball","apple","fruit"):
            u, v2 = np.linspace(0,2*np.pi,12), np.linspace(0,np.pi,8)
            r = 0.035*s
            self.ax.plot_surface(r*np.outer(np.cos(u),np.sin(v2))+x,
                                 r*np.outer(np.sin(u),np.sin(v2))+y,
                                 r*np.outer(np.ones(len(u)),np.cos(v2))+z+r,
                                 color=c, alpha=a*0.55)
        elif t == "bowl":
            for frac in [0, 0.5, 1.0]:
                r = (0.04 + 0.02*frac)*s
                self.ax.plot(x+r*np.cos(th), y+r*np.sin(th), [z+0.04*s*frac]*16, color=c, alpha=a, lw=1)
        else:
            sz = 0.03*s
            c0 = [[x+dx*sz, y+dy*sz, z+dz*2*sz] for dx in [-1,1] for dy in [-1,1] for dz in [0,1]]
            faces = [[c0[i] for i in f] for f in [[0,2,6,4],[1,3,7,5],[0,1,5,4],[2,3,7,6],[4,5,7,6],[0,1,3,2]]]
            self.ax.add_collection3d(Poly3DCollection(faces, alpha=a*0.45, facecolor=c, edgecolor=c, lw=0.5))
        if lbl:
            self.ax.text(x, y, z+0.12*s, lbl, fontsize=7, ha='center', color='white',
                         bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.6))

    def close(self):
        plt.close(self.fig)


# ============================================================
# Cross-fade and interpolation utilities
# ============================================================

def crossfade(a, b, n):
    """Generate n frames cross-fading from a to b"""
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
# Table Renderers
# ============================================================

def render_sota_table():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W//2-220, 25), "Component Analysis (Table I)", fill=WHITE, font=_font(30, True))

    heads = ["Configuration", "SG(%)", "IT(%)", "LH(%)", "Overall(%)", "Delta"]
    rows = [
        ("Ours (Full System)","91.7","64.2","66.7","78.3","  --"),
        ("w/o Recovery",      "63.3","33.3","23.3","46.7","-31.6"),
        ("w/o Episodic Memory","91.7","64.2","55.0","76.4"," -1.9"),
        ("w/o Scene Graph",   "91.7","25.0","66.7","65.3","-13.0"),
        ("Heuristic Baseline","100.","25.0","98.3","74.7"," -3.6"),
        ("w/o HAA-RAG",       "50.0", "0.0", "0.0","25.0","-53.3"),
        ("VLM-Only",          "50.0", "0.0", "0.0","25.0","-53.3"),
    ]
    cx = [70, 370, 510, 620, 730, 850, 970]
    hf, rf = _font(18, True), _font(17)
    y0 = 85
    for i, h in enumerate(heads):
        d.text((cx[i], y0), h, fill=BLUE, font=hf)
    d.line([(60, y0+26), (W-60, y0+26)], fill=(70,70,90), width=2)
    for r, row in enumerate(rows):
        y = y0 + 34 + r*38
        ours = r == 0
        if ours:
            d.rectangle([(60, y-4), (W-60, y+32)], fill=(0,35,75))
        for c, v in enumerate(row):
            if ours: col = GREEN
            elif c == len(row)-1 and "-" in v: col = RED
            else: col = WHITE
            d.text((cx[c], y), v, fill=col, font=hf if ours else rf)
    d.text((90, H-100), "HAA-RAG indispensable: -53.3% without it", fill=RED, font=_font(18, True))
    d.text((90, H-72), "Recovery 2nd most critical: -31.6%", fill=YELLOW, font=_font(18, True))
    d.text((90, H-44), "78.3% overall (78.7+/-1.8%, 5 seeds, 95% CI)", fill=GREEN, font=_font(18, True))
    return np.array(img)


def render_ablation_table():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W//2-220, 25), "Recovery Mechanism Effectiveness (Table II)", fill=WHITE, font=_font(30, True))

    heads = ["Method", "Category", "Succ.(%)", "Avg Time(s)"]
    rows = [
        ("w/o Recovery", "SG (6 tasks)",  "63.3", "1.7"),
        ("",            "IT (4 tasks)",  "33.3", "2.5"),
        ("",            "LH (2 tasks)",  "23.3", "5.8"),
        ("w/ Recovery",  "SG (6 tasks)",  "91.7", "2.3"),
        ("",            "IT (4 tasks)",  "64.2", "3.5"),
        ("",            "LH (2 tasks)",  "66.7", "9.1"),
    ]
    cx = [70, 320, 530, 730]
    hf, rf = _font(19, True), _font(18)
    y0 = 95
    for i, h in enumerate(heads):
        d.text((cx[i], y0), h, fill=BLUE, font=hf)
    d.line([(50, y0+28), (W-50, y0+28)], fill=(70,70,90), width=2)
    for r, row in enumerate(rows):
        y = y0 + 34 + r*42
        is_with = r >= 3
        if is_with:
            d.rectangle([(50, y-4), (W-50, y+34)], fill=(0,35,75))
        for c, v in enumerate(row):
            col = GREEN if is_with else WHITE
            d.text((cx[c], y), v, fill=col, font=hf if is_with else rf)
    # Add separator line between w/o and w/ groups
    sep_y = y0 + 34 + 3*42 - 8
    d.line([(50, sep_y), (W-50, sep_y)], fill=(70,70,90), width=1)
    y_ins = y0 + 34 + len(rows)*42 + 30
    for ins in ["SG recovery: +28.4% improvement (force/width correction)",
                "IT recovery: +30.9% (constraint-aware collision correction)",
                "LH recovery: +43.4% (prevents failure cascading)",
                "Avg attempts: 2.48 | Recovery rate: 53.3%"]:
        d.text((90, y_ins), f">> {ins}", fill=GRAY, font=_font(17))
        y_ins += 28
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
    y = 120
    for text, color in items:
        d.text((90, y), f">> {text}", fill=color, font=hf)
        y += 50

    # Divider
    y += 20
    d.line([(80, y), (W-80, y)], fill=(60,60,80), width=1)
    y += 20

    stats = [
        ("Statistical Validation", WHITE),
        ("78.7 +/- 1.8% overall (5 seeds, 95% CI: [76.4, 81.0])", GRAY),
        ("12-task benchmark: 360 trials per configuration", GRAY),
        ("OOD: 84.4% (In-Dist) -> 54.4% (Far-OOD)", YELLOW),
    ]
    sf = _font(19)
    for text, color in stats:
        d.text((90, y), text, fill=color, font=sf)
        y += 35

    return np.array(img)


# ============================================================
# Main Video Composition
# ============================================================

def compose_video(output_path: str):
    print("=" * 56)
    print("  IROS 2026 Supplementary Video Generator (Optimized)")
    print("=" * 56)

    frames: List[np.ndarray] = []
    ren = Renderer3D()

    # Helper to extend frames list
    def add(f_list):
        frames.extend(f_list)
    def slide(t, sub="", body="", dur=3.0):
        f = make_slide(t, sub, body)
        add(fade_in(f, 0.35))
        add(hold(f, dur))
        add(fade_out(f, 0.35))

    # ---- 1. Title ----
    print("[1/7] Title...")
    f = make_slide("Agentic RAG-VLM",
                   "Affordance-Aware Retrieval-Augmented Generation\n"
                   "with Self-Reflective Planning for Robotic Grasping",
                   "IROS 2026  |  Anonymous Submission  |  Paper ID: XXXX")
    f = glow_border(f, BLUE, 3)
    add(fade_in(f, 1.0)); add(hold(f, 3.5)); add(fade_out(f, 0.5))

    # ---- 2. System Overview ----
    print("[2/7] System overview...")
    slide("System Architecture",
          "Three tightly coupled modules for robust robotic grasping",
          "1. Hierarchical Affordance-Aware RAG (HAA-RAG)\n"
          "   3-level retrieval: Category -> Affordance -> Visual | P@1=91.7%\n\n"
          "2. Scene Graph Constraint Reasoning\n"
          "   4 types: Content, Collision, Support, Occlusion | 75% satisfaction\n\n"
          "3. Agentic Self-Reflective Pipeline\n"
          "   ReAct + 14-type taxonomy + 3-level retry | 46.7% -> 78.3%", dur=6.0)

    # ---- 3. Single-Grasp Demos ----
    print("[3/7] Single-grasp demos (keyframe rendering)...")
    slide("Single-Grasp Tasks", "91.7% success across 6 object categories", dur=2.0)

    sg_demos = [
        ("Ceramic Cup -- Handle Grasp", "HAA-RAG: GRASPABLE_HANDLE | Power | Ceramic",
         [{"pos":(0.5,0,0.625),"obj_type":"cup","color":"#CC3333","label":"Cup","scale":1.2}],
         (0.5, 0, 0.625)),
        ("Apple -- Wrappable Grasp", "HAA-RAG: WRAPPABLE | Power | Organic",
         [{"pos":(0.45,0.05,0.625),"obj_type":"apple","color":"#22AA22","label":"Apple","scale":1.0}],
         (0.45, 0.05, 0.625)),
        ("Bowl -- Edge Grasp (Hard)", "HAA-RAG: GRASPABLE_EDGE | Pinch | Ceramic",
         [{"pos":(0.5,-0.05,0.625),"obj_type":"bowl","color":"#DD8833","label":"Bowl","scale":1.3}],
         (0.5, -0.05, 0.625)),
    ]

    for name, rag, objs, tgt in sg_demos:
        # Render 4 keyframes: home, pre-grasp, grasp, lift
        home = (0.2, 0.0, 0.85)
        pre  = (tgt[0], tgt[1], tgt[2]+0.2)
        gp   = (tgt[0], tgt[1], tgt[2]+0.04)
        lift = (tgt[0], tgt[1], tgt[2]+0.25)

        print(f"  Rendering: {name}")
        kf_home  = ren.render(home, True, objs)
        kf_pre   = ren.render(pre,  True, objs)
        kf_grasp = ren.render(gp,   False, objs)
        # Lifted objects
        lifted = [dict(o, pos=(tgt[0], tgt[1], tgt[2]+0.21)) if o["pos"]==tgt else o for o in objs]
        kf_lift  = ren.render(lift, False, lifted)

        # Add overlays
        kf_home  = add_bar(add_overlay(kf_home, f"Task: {name}\n{rag}"), "Planning...", step="HAA-RAG Retrieval")
        kf_pre   = add_bar(add_overlay(kf_pre,  f"Approaching target"), "Approach", step="Step 1/4")
        kf_grasp = add_bar(add_overlay(kf_grasp, "Gripper closed"), "Grasping", step="Step 3/4")
        kf_lift  = add_bar(add_overlay(kf_lift,  f"SUCCESS: {name}", color=GREEN), "Lift complete!", success=True, step="Step 4/4")
        kf_lift  = glow_border(kf_lift, GREEN, 3)

        add(hold(kf_home, 1.2))
        add(crossfade(kf_home, kf_pre, int(1.5*FPS)))
        add(crossfade(kf_pre, kf_grasp, int(1.0*FPS)))
        add(crossfade(kf_grasp, kf_lift, int(1.0*FPS)))
        add(hold(kf_lift, 1.5))
        add(fade_out(kf_lift, 0.3))

    # ---- 4. Interactive ----
    print("[4/7] Interactive grasping...")
    slide("Interactive Tasks (IT)", "64.2% success | Scene Graph Constraint Reasoning",
          "Grasp while respecting spatial constraints from neighbors", dur=2.0)

    it_objs = [
        {"pos":(0.45,-0.06,0.625),"obj_type":"cup","color":"#CC3333","label":"Cup (Target)","scale":1.1},
        {"pos":(0.45,0.08,0.625),"obj_type":"cylinder","color":"#9999FF","label":"Glass Vase (Fragile!)","scale":1.3,"alpha":0.6},
    ]
    tgt_it = (0.45, -0.06, 0.625)

    print("  Rendering: Cup near fragile vase")
    kf1 = ren.render((0.2,0,0.85), True, it_objs)
    kf2 = ren.render((tgt_it[0], tgt_it[1], tgt_it[2]+0.18), True, it_objs)
    kf3 = ren.render((tgt_it[0], tgt_it[1], tgt_it[2]+0.04), False, it_objs)
    lifted_it = [dict(o, pos=(tgt_it[0], tgt_it[1], tgt_it[2]+0.2)) if "Target" in o.get("label","") else o for o in it_objs]
    kf4 = ren.render((tgt_it[0], tgt_it[1], tgt_it[2]+0.24), False, lifted_it)

    kf1 = add_bar(add_overlay(kf1, "Scene Graph: ADJACENT_TO(cup, vase) -> Collision Avoidance\nConstraint: f'=0.8f, +30mm height, bias away"), "Planning with constraints", step="Scene Graph")
    kf2 = add_bar(add_overlay(kf2, "Cautious lateral approach (avoiding vase)"), "Constrained approach", step="Step 1/4")
    kf3 = add_bar(add_overlay(kf3, "Gripper closed -- reduced force"), "Grasping (force reduced)", step="Step 3/4")
    kf4 = add_bar(add_overlay(kf4, "SUCCESS: Cup grasped without touching vase!", color=GREEN), "Constraint satisfied!", success=True, step="Complete")
    kf4 = glow_border(kf4, GREEN, 3)

    add(hold(kf1, 2.0))
    add(crossfade(kf1, kf2, int(1.5*FPS)))
    add(crossfade(kf2, kf3, int(1.0*FPS)))
    add(crossfade(kf3, kf4, int(1.0*FPS)))
    add(hold(kf4, 1.5))
    add(fade_out(kf4, 0.3))

    # ---- 5. Failure Recovery ----
    print("[5/7] Failure recovery...")
    slide("Agentic Self-Reflective Recovery",
          "ReAct + 14-Type Failure Taxonomy + 3-Level Retry",
          "Recovery lifts success from 46.7% to 78.3% (+31.6%)", dur=3.0)

    rec_objs = [{"pos":(0.5,0,0.625),"obj_type":"cup","color":"#EEEEFF","label":"Cup","scale":1.2}]
    tgt_rec = (0.5, 0, 0.625)

    # Attempt 1: Fail
    print("  Rendering: Attempt 1 (fail)")
    slide("Attempt 1: Initial Grasp", "RAG-retrieved parameters | Force: 30N", dur=1.2)
    kf_a1 = ren.render((0.2,0,0.85), True, rec_objs)
    kf_a2 = ren.render((tgt_rec[0], tgt_rec[1], tgt_rec[2]+0.04), False, rec_objs)
    # Failure frame
    kf_a2_fail = add_bar(add_overlay(kf_a2, "ATTEMPT 1: SLIP -- Object slipped from gripper\nForce insufficient for ceramic surface", color=RED),
                         "Grasp failed!", success=False, step="Failure: SLIP")
    kf_a2_fail = glow_border(kf_a2_fail, RED, 3)

    kf_a1 = add_bar(add_overlay(kf_a1, "Attempt 1: Approaching with initial params"), "Approaching", step="Attempt 1")
    add(hold(kf_a1, 1.0))
    add(crossfade(kf_a1, kf_a2_fail, int(1.5*FPS)))
    add(hold(kf_a2_fail, 2.0))
    add(fade_out(kf_a2_fail, 0.3))

    # Reflection
    slide("Self-Reflection (14-Type Taxonomy)",
          "Failure: SLIP (Post-grasp category)",
          "Root Cause: Grip force insufficient for ceramic surface\n"
          "Physics Correction: f' = 1.2 x 30N = 36N (+20%)\n"
          "Retry Level: 1 (Parameter Tuning)\n"
          "Strategy unchanged -- only force parameter adjusted", dur=4.0)

    # Attempt 2: Success
    print("  Rendering: Attempt 2 (success)")
    slide("Attempt 2: Level-1 Retry", "Corrected force 30N -> 36N | Same strategy", dur=1.2)
    kf_b1 = ren.render((0.2,0,0.85), True, rec_objs)
    kf_b2 = ren.render((tgt_rec[0], tgt_rec[1], tgt_rec[2]+0.04), False, rec_objs)
    rec_lifted = [dict(o, pos=(0.5, 0, 0.85)) for o in rec_objs]
    kf_b3 = ren.render((0.5, 0, 0.89), False, rec_lifted)

    kf_b1 = add_bar(add_overlay(kf_b1, "Attempt 2: Retry with corrected force (36N)"), "Retry L1", step="Attempt 2")
    kf_b2 = add_bar(add_overlay(kf_b2, "Gripper closed -- corrected force applied"), "Grasping (force +20%)", step="Step 3/4")
    kf_b3 = add_bar(add_overlay(kf_b3, "RECOVERY SUCCESS! Attempt 2 succeeded\nSLIP -> Reflect -> Force+20% -> Success", color=GREEN),
                    "Recovery successful!", success=True, step="Complete")
    kf_b3 = glow_border(kf_b3, GREEN, 3)

    add(hold(kf_b1, 1.0))
    add(crossfade(kf_b1, kf_b2, int(1.0*FPS)))
    add(crossfade(kf_b2, kf_b3, int(1.2*FPS)))
    add(hold(kf_b3, 2.0))
    add(fade_out(kf_b3, 0.3))

    # ---- 6. Long-Horizon ----
    print("[6/7] Long-horizon demo...")
    slide("Long-Horizon Tasks (LH)", "66.7% success | Episodic Memory Transfer",
          "Clear 3 objects: episodic memory stores proven params\n"
          "for rapid same-category transfer", dur=2.5)

    lh_objs = [
        {"pos":(0.4,-0.1,0.625),"obj_type":"cup","color":"#CC3333","label":"Cup","scale":1.0},
        {"pos":(0.5,0.05,0.625),"obj_type":"apple","color":"#22AA22","label":"Apple","scale":0.9},
        {"pos":(0.6,-0.05,0.625),"obj_type":"box","color":"#4444CC","label":"Cube","scale":0.8},
    ]

    # Render the 3-step clearing
    for step_i, (obj_name, tpos) in enumerate(
        [("Cup",(0.4,-0.1,0.625)), ("Apple",(0.5,0.05,0.625)), ("Cube",(0.6,-0.05,0.625))]):
        remaining = lh_objs[step_i:]
        mem_info = "Episodic Memory: EMPTY" if step_i == 0 else f"Memory HIT: reuse params from step {step_i}"

        print(f"  Rendering: LH step {step_i+1}/3 ({obj_name})")
        kf_s = ren.render((0.2,0,0.85), True, remaining)
        kf_g = ren.render((tpos[0], tpos[1], tpos[2]+0.04), False, remaining)
        rem_after = remaining[1:] if len(remaining) > 1 else []
        kf_l = ren.render((tpos[0], tpos[1], tpos[2]+0.25), False, rem_after)

        kf_s = add_bar(add_overlay(kf_s, f"LH Step {step_i+1}/3: {obj_name}\n{mem_info}"), f"Object {step_i+1}/3", step="Planning")
        kf_g = add_bar(add_overlay(kf_g, f"Grasping {obj_name}"), "Grasping", step=f"Step {step_i+1}/3")
        kf_l = add_bar(add_overlay(kf_l, f"Lifted {obj_name} | Stored in episodic memory", color=GREEN),
                       f"{obj_name} cleared!", success=True, step=f"{step_i+1}/3 done")
        kf_l = glow_border(kf_l, GREEN, 2)

        add(hold(kf_s, 1.0))
        add(crossfade(kf_s, kf_g, int(0.8*FPS)))
        add(crossfade(kf_g, kf_l, int(0.8*FPS)))
        add(hold(kf_l, 1.2))
        add(fade_out(kf_l, 0.2))

    # All cleared
    f = make_slide("Table Cleared!", "3/3 objects removed successfully",
                   "Episodic memory enabled 2nd & 3rd grasps with zero exploration cost")
    f = glow_border(f, GREEN, 3)
    add(fade_in(f, 0.3)); add(hold(f, 2.0)); add(fade_out(f, 0.3))

    # ---- 7. Results ----
    print("[7/7] Results summary...")
    slide("Experimental Results",
          "12-task benchmark | 30 trials each | Franka Panda 7-DoF", dur=2.0)

    f = render_sota_table()
    add(fade_in(f, 0.3)); add(hold(f, 5.5)); add(fade_out(f, 0.3))

    f = render_ablation_table()
    add(fade_in(f, 0.3)); add(hold(f, 5.0)); add(fade_out(f, 0.3))

    f = render_efficiency_slide()
    add(fade_in(f, 0.3)); add(hold(f, 4.5)); add(fade_out(f, 0.3))

    slide("Key Takeaways", "",
          "* 78.3% overall success (SG:91.7% IT:64.2% LH:66.7%)\n"
          "* HAA-RAG indispensable: -53.3% without it\n"
          "* Adaptive recovery: +31.6% improvement\n"
          "* Scene graph critical for IT: +39.2% on interactive tasks\n"
          "* INT4 quant: 155.5 t/s, 6.7GB on RTX 5090\n"
          "* OOD: 84.4% (In-Dist) -> 54.4% (Far-OOD)", dur=5.5)

    # End
    f = make_slide("Thank You", "Agentic RAG-VLM  |  IROS 2026",
                   "Code & data available upon acceptance")
    f = glow_border(f, BLUE, 3)
    add(fade_in(f, 0.5)); add(hold(f, 3.0)); add(fade_out(f, 1.0))

    # ---- Save ----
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
            print(f"  {i+1}/{len(frames)} frames...")

    writer.release()
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"\n{'='*56}")
    print(f"  Video saved: {output_path}")
    print(f"  Resolution:  {w2}x{h2}")
    print(f"  Duration:    {dur:.1f}s")
    print(f"  Size:        {size_mb:.1f} MB")
    print(f"{'='*56}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/iros2026/videos/iros2026_demo.mp4")
    args = parser.parse_args()
    compose_video(args.output)
