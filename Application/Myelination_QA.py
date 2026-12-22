#!/usr/bin/env python
"""
Quality Assurance
    1. Picks a random sample of the scored pillars (1% by default).
    2. Shows them to you one at a time. You score each 0-3.
    3. Compares your scores with the computer's. If you disagree on 10% or more
       of the sample, it warns you and shows, pillar by pillar, the pictures the
       computer was given and what it predicted from them.

The check DOES NOT change the scoring results. It writes to RESULTS_DIR/qa/:

    human_scores.csv     your scores, saved on every key press
    qa_comparison.csv    your score next to the computer's, one row per pillar
    qa_summary.json      the outcome and the settings used
    review/*.png         what the computer saw and predicted, one per pillar
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk
except ImportError:                     # pragma: no cover
    tk = filedialog = messagebox = ttk = ImageTk = None

# `P` throughout is the Myelination module. 
# The app hands itself over rather than being imported here: a second copy would have its own, default settings.

# What to score depends on how the computer turns many slices into one class.
RULE_HINT = {
    "max": "Score the most complete wrapping you can find on this pillar in ANY slice.",
    "maxmip": "Score the most complete wrapping you can find on this pillar in ANY slice.",
    "consec2": "Score the most complete wrapping that holds for 2 slices in a row.",
    "consec3": "Score the most complete wrapping that holds for 3 slices in a row.",
    "meanprob": "Score the TYPICAL wrapping of this pillar across the slices.",
    "q90": "Score the most complete wrapping, ignoring the odd one-off slice.",
}
SCORE_FIELDS = ["series", "site_id", "x", "y", "first_slice", "last_slice", "n_slices",
                "human_class"]

# READING THE SCORING RUN

@dataclass
class Run:
    """How the last scoring run was made, so its crops can be cut again."""
    rule: str
    denominator: str
    geo: dict
    z_smooth: int
    mip: dict
    series: dict                 # name -> {"mbp_dir", "mbp_stack_id", "pitch"}


@dataclass
class Pillar:
    """One sampled pillar."""
    series: str
    row: dict                    # its line in per_pillar/<series>.csv
    computer: int
    human: int | None = None
    slice_idx: list = field(default_factory=list)
    slice_keys: list = field(default_factory=list)
    preds: np.ndarray | None = None
    probs: np.ndarray | None = None
    crops: list = field(default_factory=list)      # exactly what the model was given
    mip_crop: Image.Image | None = None            # likewise, for the MIP pass

    @property
    def site_id(self) -> int:
        return int(self.row["site_id"])

    @property
    def key(self) -> tuple:
        """Identifies the pillar AND the slices shown, so an old human score is
        only reused for the same pictures."""
        return (self.series, str(self.site_id), self.row["x"], self.row["y"],
                str(self.slice_idx[0]), str(self.slice_idx[-1]), str(len(self.slice_idx)))

    @property
    def best(self) -> int:
        """Position of the slice behind the computer's highest class."""
        top = self.preds.max()
        return int(np.argmax(np.where(self.preds == top, self.probs[:, top], -1.0)))


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_run(P, results: Path) -> tuple[Run, dict[str, list[dict]]]:
    """(run settings, series -> per-pillar rows) of the last scoring run."""
    counts_path = results / "per_series_counts.csv"
    if not counts_path.exists():
        raise P.PipelineError(f"no scoring results in {results} - run the scoring stage first")
    series_rows = [r for r in read_csv(counts_path) if r.get("series")]
    if not series_rows:
        raise P.PipelineError(f"{counts_path} is empty - run the scoring stage again")
    first = series_rows[0]
    rule, denominator = first["agg_rule"], first["denominator"]

    info_path = results / "score_run.json"
    if info_path.exists():
        d = json.loads(info_path.read_text())
        run = Run(rule, denominator, d["geometry"], int(d["z_smooth"]), d["mip"], d["series"])
    else:
        run = _run_from_settings(P, first, rule, denominator)

    pillars = {}
    for r in series_rows:
        name = r["series"]
        path = results / "per_pillar" / f"{name}.csv"
        if not path.exists() or name not in run.series:
            raise P.PipelineError(f"the scoring results for {name} are incomplete - "
                                  f"run the scoring stage again")
        rows = read_csv(path)
        used = [q for q in rows if denominator != "detected" or q["source"] == "detected"]
        # per_pillar files from a run that was stopped half-way would not add up
        got = Counter(int(q[f"agg_{rule}"]) for q in used)
        if any(got.get(k, 0) != int(r[f"class_{k}_{P.CLASS_NAMES[k]}"])
               for k in range(P.NUM_LABELS)):
            raise P.PipelineError(f"the pillar scores and the totals for {name} do not match "
                                  f"(a scoring run was probably stopped part-way) - "
                                  f"run the scoring stage again")
        pillars[name] = rows
    return run, pillars


def _run_from_settings(P, first: dict, rule: str, denominator: str) -> Run:
    """For results scored before score_run.json existed."""
    c = P.config
    print("! these results have no score_run.json (scored with an older version), so the "
          "current settings are used to cut the pictures again.")
    pre = P.preproc_dict()
    if c.MODEL_DIR is not None and (c.MODEL_DIR / "preproc.json").exists():
        pre = json.loads((c.MODEL_DIR / "preproc.json").read_text())
    geo = {k: pre[k] for k in P.GEOM_KEYS if k in pre}
    mip = {"enabled": first.get("mip_proj", "off") != "off",
           "proj": first.get("mip_proj", "max"), "dull": first.get("mip_dull", "match"),
           "topk": int(first.get("mip_topk") or c.MIP_TOPK),
           "gamma": c.MIP_GAMMA, "scale": c.MIP_SCALE,
           "global_norm": first.get("mip_global_norm") == "True"}
    series = {}
    for s in P.discover_series(c.ROOT_DIR):
        table = P.build_site_table(s.coords(), (0, 0), include_sources=P.site_sources())
        series[s.name] = {"mbp_dir": str(s.mbp_dir), "mbp_stack_id": s.mbp_stack_id,
                          "pitch": float(table.lattice.pitch)}
    return Run(rule, denominator, geo, int(pre.get("z_smooth", c.Z_SMOOTH)), mip, series)


# SAMPLE

def draw_sample(run: Run, rows: dict[str, list[dict]], percent: float, minimum: int,
                seed: int) -> tuple[list[Pillar], int]:
    """Plain random sample over every pillar that counts towards the results.
    It ignores the predictions, so agreement in the sample estimates agreement
    over all of them. A larger percentage extends the same sample."""
    pool = [(name, r) for name in sorted(rows) for r in rows[name]
            if run.denominator != "detected" or r["source"] == "detected"]
    n = max(math.ceil(round(len(pool) * percent / 100, 6)), int(minimum), 1)
    order = np.random.default_rng(seed).permutation(len(pool))[:min(n, len(pool))]
    return [Pillar(pool[i][0], pool[i][1], int(pool[i][1][f"agg_{run.rule}"]))
            for i in order], len(pool)


def load_evidence(P, run: Run, results: Path, rows: dict[str, list[dict]],
                  sample: list[Pillar]) -> None:
    """Fill in each pillar's predictions and re-cut the crops the model saw."""
    names = sorted({p.series for p in sample})
    for n_done, name in enumerate(names, 1):
        print(f"  [{n_done}/{len(names)}] {name}")
        info, mine = run.series[name], [p for p in sample if p.series == name]
        by_site = {p.site_id: p for p in mine}

        lines: dict[int, list[dict]] = {}
        for r in read_csv(results / "per_slice" / f"{name}.csv"):
            if int(r["site_id"]) in by_site:
                lines.setdefault(int(r["site_id"]), []).append(r)
        for sid, p in by_site.items():
            got = sorted(lines.get(sid, []), key=lambda r: int(r["slice_idx"]))
            if not got:
                raise P.PipelineError(f"no per-slice scores for {name} site {sid} - "
                                      f"run the scoring stage again")
            p.slice_idx = [int(r["slice_idx"]) for r in got]
            p.slice_keys = [r["slice_key"] for r in got]
            p.preds = np.array([int(r["pred"]) for r in got])
            p.probs = np.array([[float(r[f"p{c}"]) for c in range(P.NUM_LABELS)] for r in got])

        refs = P.list_slices(Path(info["mbp_dir"]), info["mbp_stack_id"])
        idx = mine[0].slice_idx
        if not refs or max(idx) >= len(refs) or \
                any(refs[z].key != k for z, k in zip(idx, mine[0].slice_keys)):
            raise P.PipelineError(f"the MBP slices of {name} are missing or have changed since "
                                  f"scoring ({info['mbp_dir']}) - run the scoring stage again")

        all_xy = np.full((max(int(r["site_id"]) for r in rows[name]) + 1, 2), np.nan)
        for r in rows[name]:
            all_xy[int(r["site_id"])] = (float(r["x"]), float(r["y"]))

        shared_norm = run.mip["enabled"] and run.mip["global_norm"]
        raws = []
        for z in idx:
            raw = P.load_slice_smoothed(refs, z, run.z_smooth)
            plane = P.normalise(raw)
            for p in mine:
                p.crops.append(P.build_crop(plane, all_xy, p.site_id, info["pitch"], **run.geo))
            if shared_norm:
                raws.append(raw)

        if run.mip["enabled"]:
            planes = P.normalise_stack(raws) if shared_norm else None
            for p in mine:
                keep = np.nonzero(p.preds > 0)[0]
                if not len(keep):
                    continue
                crops = ([P.build_crop(planes[n], all_xy, p.site_id, info["pitch"], **run.geo)
                          for n in keep] if shared_norm else [p.crops[n] for n in keep])
                p.mip_crop = P.project_crops(
                    crops, proj=run.mip["proj"], dull=run.mip["dull"], gamma=run.mip["gamma"],
                    scale=run.mip["scale"], topk=run.mip["topk"])

# HUMAN SCORES ON DISK

def load_scores(path: Path) -> dict[tuple, int]:
    if not path.exists():
        return {}
    return {tuple(r[k] for k in SCORE_FIELDS[:-1]): int(r["human_class"])
            for r in read_csv(path)}


def save_scores(path: Path, scores: dict[tuple, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SCORE_FIELDS)
        w.writerows([*key, v] for key, v in scores.items())


# WINDOW 1 -- SCORE THE SAMPLE 

class ScoreWindow:
    """One pillar at a time, every slice available. Same keys as labelling."""

    SIDE = 420                           # width of the slice overview, px

    def __init__(self, P, sample: list[Pillar], scores: dict, scores_path: Path, hint: str):
        self.P, self.sample = P, sample
        self.scores, self.scores_path = scores, scores_path
        self.history: list[int] = []
        self.view, self.gamma, self.fill, self.edge = 0, 1.6, 0.10, 0.55
        self.finished = False
        self.i = next((n for n, p in enumerate(sample) if p.human is None), len(sample))
        self.projection = False
        self._thumb_key = None

        self.win = tk.Tk()
        self.MAIN = min(640, max(400, self.win.winfo_screenheight() - 220))   # large picture
        self.win.title("Quality check - score the sample")
        self.win.configure(bg="#111")
        tk.Label(self.win, text=hint, font=("TkDefaultFont", 12, "bold"), bg="#111",
                 fg="#fff").pack(fill="x", pady=(8, 4))
        body = tk.Frame(self.win, bg="#111")
        body.pack(padx=8)
        self.main = tk.Canvas(body, width=self.MAIN, height=self.MAIN, bg="#111",
                              highlightthickness=0)
        self.main.pack(side="left")
        self.side = tk.Canvas(body, width=self.SIDE, height=self.MAIN, bg="#111",
                              highlightthickness=0)
        self.side.pack(side="left", padx=(8, 0))
        self.status = tk.Label(self.win, font=("TkDefaultFont", 11), bg="#111", fg="#eee")
        self.status.pack(fill="x", pady=(6, 0))
        tk.Label(self.win, text="   ".join(P.CLASS_HELP.values()), bg="#111", fg="#bbb",
                 font=("TkDefaultFont", 10)).pack(fill="x")
        tk.Label(self.win, bg="#111", fg="#888", font=("TkDefaultFont", 9),
                 text="up/down, wheel or click: change slice   m: all slices combined   "
                      "left/right: change pillar   u: undo   q: save & quit\n"
                      "v: view   + -: gamma   [ ]: fill   , .: outline").pack(fill="x", pady=(0, 8))
        self.win.bind("<Key>", self.on_key)
        self.win.bind("<MouseWheel>", lambda e: self.step(-1 if e.delta > 0 else 1))
        self.win.bind("<Button-4>", lambda e: self.step(-1))      # wheel on Linux
        self.win.bind("<Button-5>", lambda e: self.step(1))
        self.side.bind("<Button-1>", self.on_click)
        self.win.protocol("WM_DELETE_WINDOW", self.win.destroy)
        self.go(self.i)
        P._bring_to_front(self.win)

    # drawing 

    def _render(self, crop, out):
        return self.P.render(crop, self.P.VIEWS[self.view], self.gamma, self.fill, self.edge, out)

    def go(self, i: int) -> None:
        self.i = min(max(i, 0), len(self.sample))
        if self.i < len(self.sample):
            self.z = len(self.sample[self.i].crops) // 2
        self.projection = False
        self.show()

    def show(self) -> None:
        self.main.delete("all")
        if self.i >= len(self.sample):
            self.side.delete("all")
            self._thumb_key = None
            self.main.create_text(
                self.MAIN // 2, self.MAIN // 2, fill="#fff", justify="center",
                font=("TkDefaultFont", 15),
                text=f"All {len(self.sample)} pillars are scored.\n\n"
                     f"Press Enter to compare with the computer,\n"
                     f"or the left arrow to go back and change a score.")
            self.status.config(text="")
            return
        p = self.sample[self.i]
        if self.projection:
            crop = Image.fromarray(np.max([np.asarray(c) for c in p.crops], axis=0))
        else:
            crop = p.crops[self.z]
        self.photo = ImageTk.PhotoImage(self._render(crop, self.MAIN))
        self.main.create_image(0, 0, image=self.photo, anchor="nw")
        self._draw_overview(p)
        where = ("all slices combined" if self.projection else
                 f"slice {self.z + 1}/{len(p.crops)} ({p.slice_keys[self.z]})")
        n_done = sum(q.human is not None for q in self.sample)
        self.status.config(
            text=f"Pillar {self.i + 1} of {len(self.sample)}   (scored {n_done})      {where}"
                 f"      your score: {'-' if p.human is None else p.human}")

    def _draw_overview(self, p: Pillar) -> None:
        key = (self.i, self.view, self.gamma, self.fill, self.edge)
        if key != self._thumb_key:
            n = len(p.crops)
            self.cell = next((s for s in range(104, 20, -2)
                              if (self.SIDE // s) * (self.MAIN // s) >= n), 20)
            self.cols = self.SIDE // self.cell
            sheet = Image.new("RGB", (self.SIDE, self.MAIN), (17, 17, 17))
            for k, crop in enumerate(p.crops):
                sheet.paste(self._render(crop, self.cell - 4),
                            (k % self.cols * self.cell + 2, k // self.cols * self.cell + 2))
            self.side_photo = ImageTk.PhotoImage(sheet)
            self._thumb_key = key
        self.side.delete("all")
        self.side.create_image(0, 0, image=self.side_photo, anchor="nw")
        if not self.projection:
            x, y = self.z % self.cols * self.cell, self.z // self.cols * self.cell
            self.side.create_rectangle(x + 1, y + 1, x + self.cell - 1, y + self.cell - 1,
                                       outline="#fff", width=2)

    # input 

    def step(self, d: int) -> None:
        if self.i < len(self.sample):
            self.projection = False
            self.z = min(max(self.z + d, 0), len(self.sample[self.i].crops) - 1)
            self.show()

    def on_click(self, event) -> None:
        if self.i < len(self.sample):
            k = event.y // self.cell * self.cols + event.x // self.cell
            if event.x // self.cell < self.cols and k < len(self.sample[self.i].crops):
                self.projection, self.z = False, k
                self.show()

    def record(self, i: int, value: int | None) -> None:
        p = self.sample[i]
        p.human = value
        if value is None:
            self.scores.pop(p.key, None)
        else:
            self.scores[p.key] = value
        save_scores(self.scores_path, self.scores)

    def on_key(self, event) -> None:
        k = event.keysym
        k = k[3:] if re.fullmatch(r"KP_[0-3]", k) else k
        on_pillar = self.i < len(self.sample)
        if k in ("0", "1", "2", "3") and on_pillar:
            self.record(self.i, int(k))
            self.history.append(self.i)
            # on to the next one without a score; to the end screen if none is left
            todo = [n for n, p in enumerate(self.sample) if p.human is None]
            self.go(next((n for n in todo if n > self.i), todo[0] if todo
                         else len(self.sample)))
            return
        if k in ("Return", "KP_Enter") and all(p.human is not None for p in self.sample):
            self.finished = True
            self.win.destroy()
            return
        if k == "q":
            self.win.destroy()
            return
        if k in ("Up", "Down"):
            self.step(-1 if k == "Up" else 1)
            return
        if k in ("Left", "Right"):
            if k == "Left" or on_pillar:
                self.go(self.i + (1 if k == "Right" else -1))
            return
        if k == "u" and self.history:
            i = self.history.pop()
            self.record(i, None)
            self.go(i)
            return
        if k == "m":
            self.projection = not self.projection
        elif k == "v":
            self.view = (self.view + 1) % len(self.P.VIEWS)
        elif k in ("plus", "equal", "KP_Add"):
            self.gamma = min(4.0, self.gamma + 0.2)
        elif k in ("minus", "KP_Subtract"):
            self.gamma = max(0.4, self.gamma - 0.2)
        elif k == "bracketright":
            self.fill = min(0.9, self.fill + 0.05)
        elif k == "bracketleft":
            self.fill = max(0.0, self.fill - 0.05)
        elif k == "period":
            self.edge = min(1.0, self.edge + 0.1)
        elif k == "comma":
            self.edge = max(0.0, self.edge - 0.1)
        else:
            return
        self.show()

# COMPARISON

def plausible_range(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for k out of n, in percent."""
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, mid - half), 100 * min(1.0, mid + half)


def compare(P, sample: list[Pillar], n_pool: int, alert_pct: float) -> dict:
    diff = np.array([p.computer - p.human for p in sample])
    n, k = len(sample), int((diff != 0).sum())
    lo, hi = plausible_range(k, n)
    share = lambda get: {P.CLASS_NAMES[c]: round(100 * sum(get(p) == c for p in sample) / n, 1)
                         for c in range(P.NUM_LABELS)}
    return {
        "pillars_scored_by_computer": n_pool, "pillars_checked": n,
        "different": k, "different_pct": round(100 * k / n, 1),
        "likely_range_pct": [round(lo, 1), round(hi, 1)],
        "alert_at_pct": alert_pct, "alert": 100 * k / n >= alert_pct,
        "computer_higher": int((diff > 0).sum()), "computer_lower": int((diff < 0).sum()),
        "off_by_two_or_more": int((abs(diff) >= 2).sum()),
        "class_pct_computer": share(lambda p: p.computer),
        "class_pct_human": share(lambda p: p.human),
    }


def describe(s: dict) -> str:
    """The outcome in plain sentences."""
    n, k = s["pillars_checked"], s["different"]
    lines = [f"You and the computer disagreed on {k} of {n} pillars "
             f"({s['different_pct']:g}%). The alert level is {s['alert_at_pct']:g}%."]
    if k:
        lines.append(f"The computer scored {s['computer_higher']} higher than you and "
                     f"{s['computer_lower']} lower. Out by two classes or more: "
                     f"{s['off_by_two_or_more']}.")
    lo, hi = s["likely_range_pct"]
    lines.append(f"With a sample of {n}, the true figure for all "
                 f"{s['pillars_scored_by_computer']} pillars is likely between "
                 f"{lo:.0f}% and {hi:.0f}%.")
    return "\n".join(lines)


# Review prediction


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):
        return ImageFont.load_default()


def review_panel(P, p: Pillar, rule: str) -> Image.Image:
    """One picture per pillar: both scores, the computer's key inputs, and its
    prediction on every slice."""
    W, BIG, CELL, PAD = 960, 224, 80, 12
    cols = (W - PAD) // CELL
    strip_h = math.ceil(len(p.crops) / cols) * (CELL + 32)
    img = Image.new("RGB", (W, 382 + strip_h + PAD), (24, 24, 24))
    d = ImageDraw.Draw(img)
    text = lambda x, y, s, size=13, fill=(200, 200, 200): d.text((x, y), s, font=_font(size),
                                                                 fill=fill)
    name = lambda c: f"{c} {P.CLASS_NAMES[c]}"
    view = lambda crop, out: P.render(crop, "cyan", 1.6, 0.10, 0.55, out)

    text(PAD, 8, f"{p.series}   site {p.site_id}   ({p.row['source']})", 14)
    text(PAD, 30, f"Computer: {name(p.computer)}", 20, P.CLASS_COLOURS[p.computer]
         if p.computer else (170, 170, 170))
    text(330, 30, f"You: {name(p.human)}", 20, P.CLASS_COLOURS[p.human]
         if p.human else (170, 170, 170))
    gap = abs(p.computer - p.human)
    text(600, 30, "Same" if not gap else f"Different by {gap} class{'es' if gap > 1 else ''}", 20,
         (120, 220, 130) if not gap else (255, 110, 100))

    b = p.best
    probs = "   ".join(f"{c}: {100 * v:.0f}%" for c, v in enumerate(p.probs[b]))
    text(PAD, 64, f"Highest-scoring slice, {p.slice_keys[b]}: {name(int(p.preds[b]))}", 14,
         (255, 255, 255))
    text(PAD, 82, probs)
    img.paste(view(p.crops[b], BIG), (PAD, 102))
    img.paste(p.crops[b].resize((BIG, BIG)), (PAD + BIG + 8, 102))
    x = PAD + 2 * BIG + 28
    if p.mip_crop is not None:
        text(x, 64, f"Slices projected into one (MIP): {name(int(p.row['mip_class']))}", 14,
             (255, 255, 255))
        raised = rule == "maxmip" and p.row["mip_upgraded"] == "True"
        text(x, 82, f"{100 * float(p.row['mip_conf']):.0f}% sure" +
             ("   - this raised the final score" if raised else ""),
             fill=(255, 190, 40) if raised else (200, 200, 200))
        img.paste(view(p.mip_crop, BIG), (x, 102))
        img.paste(p.mip_crop.resize((BIG, BIG)), (x + BIG + 8, 102))
    else:
        text(x, 102, "No MIP: every slice was scored 0, or the MIP pass was off.")
    for x0 in (PAD, x) if p.mip_crop is not None else (PAD,):
        text(x0, 330, "in the scoring window's colours", 12, (150, 150, 150))
        text(x0 + BIG + 8, 330, "exactly as fed to the computer", 12, (150, 150, 150))

    text(PAD, 354, "Prediction on every slice (class, and how sure the computer was)", 14,
         (255, 255, 255))
    for n, crop in enumerate(p.crops):
        x, y = PAD + n % cols * CELL, 380 + n // cols * (CELL + 32)
        c = int(p.preds[n])
        d.rectangle([x, y, x + CELL - 6, y + CELL - 6], fill=P.CLASS_COLOURS[c])
        img.paste(view(crop, CELL - 13), (x + 4, y + 4))
        text(x, y + CELL - 5, p.slice_keys[n], 11, (150, 150, 150))
        text(x, y + CELL + 7, f"{c}  {100 * p.probs[n, c]:.0f}%", 12,
             P.CLASS_COLOURS[c] if c else (150, 150, 150))
    return img


class ReviewWindow:
    """List of the sampled pillars (disagreements first) and their panels."""

    def __init__(self, P, sample: list[Pillar], panels: dict[tuple, Path], summary: dict):
        self.sample, self.panels = sample, panels
        self.win = tk.Tk()
        self.win.title("Quality check - what the computer saw")
        bad = summary["alert"]
        tk.Label(self.win, text=("RESULTS DIFFER\n" if bad else "Results agree\n") +
                 describe(summary), bg="#8c1d18" if bad else "#1e5c2e", fg="#fff",
                 font=("TkDefaultFont", 11), justify="left", anchor="w", padx=12,
                 pady=8).pack(fill="x")
        body = ttk.Frame(self.win)
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        self.tree = ttk.Treeview(left, columns=("pillar", "you", "computer"), show="headings",
                                 selectmode="browse")
        for col, label, width in (("pillar", "Pillar", 220), ("you", "You", 45),
                                  ("computer", "Computer", 75)):
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width, anchor="w" if col == "pillar" else "center")
        self.tree.tag_configure("diff", background="#ffd9d6", foreground="#000")
        for n, p in enumerate(sample):
            self.tree.insert("", "end", iid=str(n),
                             values=(f"{p.series.split('/')[-1]}  site {p.site_id}",
                                     p.human, p.computer),
                             tags=("diff",) if p.human != p.computer else ())
        bar = ttk.Scrollbar(left, command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(side="left", fill="y", expand=True)
        bar.pack(side="left", fill="y")

        tallest = max(Image.open(path).height for path in panels.values())
        height = min(tallest, max(300, self.win.winfo_screenheight() - 260))
        self.canvas = tk.Canvas(body, width=960, height=height, bg="#181818",
                                highlightthickness=0)
        vbar = ttk.Scrollbar(body, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<MouseWheel>", lambda e: self.canvas.yview_scroll(
            -1 if e.delta > 0 else 1, "units"))
        ttk.Button(self.win, text="Close", command=self.win.destroy).pack(anchor="e", padx=8,
                                                                        pady=6)
        self.tree.bind("<<TreeviewSelect>>", self.show)
        self.tree.selection_set("0")
        self.tree.focus("0")
        P._bring_to_front(self.win)
        self.tree.focus_set()

    def show(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        self.photo = ImageTk.PhotoImage(Image.open(self.panels[self.sample[int(sel[0])].key]))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, self.photo.width(), self.photo.height()))
        self.canvas.yview_moveto(0)

# THE CHECK

def run_qa(P) -> dict | None:
    """Sample, score by hand, compare. Returns the summary, or None if the user
    stopped before scoring the whole sample."""
    if tk is None:
        raise P.PipelineError("the quality check needs tkinter (a desktop Python install)")
    c = P.config
    results, out = Path(c.RESULTS_DIR), Path(c.RESULTS_DIR) / "qa"

    run, rows = load_run(P, results)
    sample, n_pool = draw_sample(run, rows, float(c.QA_SAMPLE_PCT), int(c.QA_MIN_PILLARS),
                                 int(c.QA_SEED))
    if not sample:
        raise P.PipelineError("the scoring results contain no pillars to check")
    print(f"Checking {len(sample)} of {n_pool} pillars ({100 * len(sample) / n_pool:.1f}%), "
          f"rule {run.rule}. Cutting their pictures again...")
    load_evidence(P, run, results, rows, sample)

    # the previous comparison no longer describes what is being checked
    for old in [out / "qa_comparison.csv", out / "qa_summary.json",
                *(out / "review").glob("*.png")]:
        old.unlink(missing_ok=True)

    scores = load_scores(out / "human_scores.csv")
    for p in sample:
        p.human = scores.get(p.key)
    n_old = sum(p.human is not None for p in sample)
    if n_old:
        print(f"{n_old} of them already have your score from an earlier check and are kept.")

    print("Score each pillar with keys 0-3. The computer's answers are shown afterwards.")
    window = ScoreWindow(P, sample, scores, out / "human_scores.csv",
                         RULE_HINT.get(run.rule, RULE_HINT["max"]))
    window.win.mainloop()
    if not window.finished:
        n_done = sum(p.human is not None for p in sample)
        print(f"! quality check not finished: {n_done} of {len(sample)} pillars scored, no "
              f"comparison made. Your scores are saved; run the check again to carry on.")
        return None

    summary = compare(P, sample, n_pool, float(c.QA_ALERT_PCT))
    # largest disagreements first
    sample.sort(key=lambda p: (-abs(p.computer - p.human), p.series, p.site_id))
    (out / "review").mkdir(parents=True, exist_ok=True)
    panels, table = {}, []
    for n, p in enumerate(sample, 1):
        safe = re.sub(r"[^\w.-]+", "_", p.series)[-80:]
        path = out / "review" / (f"{n:03d}_you{p.human}_computer{p.computer}_"
                                 f"{safe}_site{p.site_id:04d}.png")
        review_panel(P, p, run.rule).save(path)
        panels[p.key] = path
        table.append({
            "series": p.series, "site_id": p.site_id, "source": p.row["source"],
            "x": p.row["x"], "y": p.row["y"], "human_class": p.human,
            "computer_class": p.computer, "difference": p.computer - p.human,
            "best_slice": p.slice_keys[p.best], "best_slice_class": int(p.preds[p.best]),
            "best_slice_conf": round(float(p.probs[p.best].max()), 4),
            "mip_class": p.row["mip_class"] if p.mip_crop is not None else "",
            "mip_conf": p.row["mip_conf"] if p.mip_crop is not None else "",
            "picture": f"review/{path.name}"})
    P.write_csv(out / "qa_comparison.csv", table)
    (out / "qa_summary.json").write_text(json.dumps(
        {**summary, "agg_rule": run.rule, "denominator": run.denominator,
         "sample_pct_setting": float(c.QA_SAMPLE_PCT),
         "min_pillars_setting": int(c.QA_MIN_PILLARS), "seed": int(c.QA_SEED)}, indent=2))

    print("\n" + ("! " if summary["alert"] else "") + describe(summary))
    print(f"\n{'class':<16}{'you':>8}{'computer':>10}")
    for name, pct in summary["class_pct_human"].items():
        print(f"{name:<16}{pct:>7.1f}%{summary['class_pct_computer'][name]:>9.1f}%")
    print(f"\nQuality check -> {out}")

    if summary["alert"]:
        review = ReviewWindow(P, sample, panels, summary)
        review.win.after(400, lambda: messagebox.showwarning(
            "Quality check: results differ",
            describe(summary) + "\n\nLook through the pillars in the review window before "
            "using these results. The ones you disagree on are at the top of the list.",
            parent=review.win))
        review.win.mainloop()
    else:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        look = messagebox.askyesno("Quality check passed", describe(summary) +
                                   "\n\nLook at the pillars anyway?", default="no", parent=root)
        root.destroy()
        if look:
            ReviewWindow(P, sample, panels, summary).win.mainloop()
    return summary


def main() -> None:
    a = argparse.ArgumentParser(description="Quality check on existing wrap scores.")
    a.add_argument("--results", type=Path, help="Results folder (default: the app's setting)")
    a.add_argument("--percent", type=float, help="percentage of the scored pillars to check")
    a.add_argument("--min", type=int, help="check at least this many pillars")
    a.add_argument("--alert", type=float, help="alert when this %% or more differ")
    a.add_argument("--seed", type=int, help="change it to draw a different sample")
    a.add_argument("--settings", type=Path, help="settings JSON (default: the app's own)")
    args = a.parse_args()

    try:
        # by name, so PyInstaller does not pack a second copy of the app
        P = importlib.import_module("Myelination")
    except ModuleNotFoundError as e:
        sys.exit(f"Could not load Myelination.py ({e}). Keep it in the same folder as this "
                 f"file, and use the same Python as the app.")

    values = P.load_settings(args.settings or P.SETTINGS_PATH)
    for key, v in (("RESULTS_DIR", args.results), ("QA_SAMPLE_PCT", args.percent),
                   ("QA_MIN_PILLARS", args.min), ("QA_ALERT_PCT", args.alert),
                   ("QA_SEED", args.seed)):
        if v is not None:
            values[key] = str(v) if key == "RESULTS_DIR" else v
    if args.results is None and tk is not None and \
            not (Path(values["RESULTS_DIR"]) / "per_series_counts.csv").exists():
        root = tk.Tk()
        root.withdraw()
        picked = filedialog.askdirectory(parent=root, title="Select the Results folder to check")
        root.destroy()
        if not picked:
            sys.exit("No Results folder selected.")
        values["RESULTS_DIR"] = picked

    errors = P.qa_setting_errors(values)
    if errors:
        sys.exit("\n".join(errors))
    P.apply_settings(values)
    try:
        run_qa(P)
    except P.PipelineError as e:
        sys.exit(f"! quality check stopped: {e}")


if __name__ == "__main__":
    main()
