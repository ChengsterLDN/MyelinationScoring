"""SHARED FUNCTIONS

Used by the checking, cropping, training and scoring stages: reading slices,
building the list of sites, cutting crops and finding the series to process.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

import config


# FILENAMES

# The slice number in a filename, e.g. "_z7_"
_Z_TOKEN_RE = re.compile(r"_z(\d+)(?=[_.])", re.IGNORECASE)
# The channel part of a filename, e.g. "_c2_yellow".
# Change this if your files name channels differently.
CHANNEL_TOKEN_RE = re.compile(r"_c\d+_[A-Za-z]+", re.IGNORECASE)


def _parse_z_filename(filename: str) -> tuple[str, int] | None:
    """Split a filename into (stack name, slice number).
    Returns None if the name has no _z<number> in it."""
    match = _Z_TOKEN_RE.search(filename)
    if not match:
        return None
    z = int(match.group(1))
    # The rest of the name, without .png, is the stack name
    stack_id = filename[: match.start()] + filename[match.end():]
    stack_id = re.sub(r"\.png$", "", stack_id, flags=re.IGNORECASE)
    return stack_id, z


def strip_channel_token(stack_id: str) -> str:
    """Remove the channel part of a stack name, so that the pillar and MBP
    stacks of one position match: "1_2_c2_yellow_t0" becomes "1_2_t0"."""
    return CHANNEL_TOKEN_RE.sub("", stack_id)


# READING SLICES

@dataclass(frozen=True)
class SliceRef:
    """One slice file."""
    path: Path
    z: int
    key: str  # name used in the results, e.g. "z014"


def list_slices(directory: Path, stack_id: str | None = None) -> list[SliceRef]:
    """List the slices in a folder in z order.
    Give stack_id if the folder holds more than one stack."""
    directory = Path(directory)
    refs = []
    for png_path in directory.glob("*.png"):
        parsed = _parse_z_filename(png_path.name)
        if parsed is None:
            continue
        sid, z = parsed
        if stack_id is not None and sid != stack_id:
            continue
        refs.append(SliceRef(path=png_path, z=z, key=f"z{z:03d}"))
    refs.sort(key=lambda r: r.z)
    return refs


def image_shape(refs: list[SliceRef]) -> tuple[int, int]:
    """Return (height, width) of the first slice."""
    if not refs:
        raise ValueError("no slices to determine image shape from")
    arr = np.array(Image.open(refs[0].path))
    return arr.shape[0], arr.shape[1]


def load_slice(ref: SliceRef) -> np.ndarray:
    """Load a slice as one brightness value per pixel.
    Takes the brightest colour channel, so coloured images are not dimmed."""
    arr = np.array(Image.open(ref.path).convert("RGB"), dtype=np.float32)
    return arr.max(axis=-1)


def load_slice_smoothed(refs: list[SliceRef], zi: int, z_smooth: int) -> np.ndarray:
    """Average a slice with its neighbours above and below to reduce noise.
    z_smooth = 0 loads the slice on its own."""
    if z_smooth <= 0:
        return load_slice(refs[zi])
    # Fewer neighbours at the ends of the stack
    lo = max(0, zi - z_smooth)
    hi = min(len(refs), zi + z_smooth + 1)
    planes = [load_slice(refs[i]) for i in range(lo, hi)]
    return np.mean(planes, axis=0)


def select_slices(refs: list[SliceRef], z_range: tuple[int, int] | None = None) -> list[int]:
    """Return the positions of the slices inside z_range (None = all)."""
    if z_range is None:
        return list(range(len(refs)))
    lo, hi = z_range
    return [i for i, r in enumerate(refs) if lo <= r.z <= hi]


def normalise(plane: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.7) -> np.ndarray:
    """Stretch the contrast of a slice and convert it to 8-bit."""
    lo, hi = np.percentile(plane, [lo_pct, hi_pct])
    scaled = np.clip((plane - lo) / max(hi - lo, 1e-6), 0, 1)
    return (scaled * 255).astype(np.uint8)


# SITES AND GRID

@dataclass
class Site:
    """One pillar position to score."""
    site_id: int
    x: float
    y: float
    source: str                    # "detected" | "off_lattice" | "inferred"
    grid_i: int | None = None      # grid row (None if off the grid)
    grid_j: int | None = None      # grid column (None if off the grid)
    area_px: int | None = None
    radius_px: float | None = None


@dataclass
class Lattice:
    """The fitted pillar grid."""
    pitch: float            # mean of pitch_x, pitch_y
    a: np.ndarray           # step along x, (pitch_x, 0)
    b: np.ndarray           # step along y, (0, pitch_y)
    rotation_deg: float     # always 0
    median_resid: float     # typical distance of a pillar from the grid, px


class SiteTable:
    """All the sites in one stack, plus the grid and whether it fitted well."""

    def __init__(self, sites: list[Site], lattice: Lattice, lattice_ok: bool,
                 lattice_note: str):
        """Store the sites and the grid."""
        self.sites = sites
        self.lattice = lattice
        self.lattice_ok = lattice_ok
        self.lattice_note = lattice_note

    def __len__(self) -> int:
        """Number of sites."""
        return len(self.sites)

    @property
    def xy(self) -> np.ndarray:
        """Positions of all the sites, indexed by site number."""
        if not self.sites:
            return np.zeros((0, 2))
        n = max(s.site_id for s in self.sites) + 1
        out = np.full((n, 2), np.nan)
        for s in self.sites:
            out[s.site_id] = (s.x, s.y)
        return out

    @property
    def detected_mask(self) -> np.ndarray:
        """True for each site where a pillar was actually detected."""
        n = max((s.site_id for s in self.sites), default=-1) + 1
        out = np.zeros(n, dtype=bool)
        for s in self.sites:
            out[s.site_id] = s.source == "detected"
        return out

    def counts_by_source(self) -> dict[str, int]:
        """Number of sites of each type."""
        c = Counter(s.source for s in self.sites)
        return {"detected": c.get("detected", 0), "off_lattice": c.get("off_lattice", 0),
                "inferred": c.get("inferred", 0)}


@dataclass
class CoordsFile:
    """The contents of one coords.json from stage 0."""
    pillars: list[dict]
    lattice: dict | None
    image_shape: tuple[int, int] | None
    stack_id: str
    path: Path

    def __len__(self) -> int:
        """Number of pillars in the file."""
        return len(self.pillars)


def _fallback_pitch(sites: list[Site]) -> float:
    """Estimate the pillar spacing from nearest neighbours.
    Only used when stage 0 could not fit a grid."""
    if len(sites) < 2:
        return 0.0
    pts = np.array([(s.x, s.y) for s in sites])
    tree = cKDTree(pts)
    # The first match is the point itself, so take the second
    dists, _ = tree.query(pts, k=2)
    return float(np.median(dists[:, 1]))


def build_site_table(coords: CoordsFile, image_shape: tuple[int, int],
                      min_sites_for_ok: int = 10,
                      include_sources: tuple[str, ...] | None = None) -> SiteTable:
    """Turn a coords.json into a list of sites and check the grid fit.
    include_sources limits which site types are kept."""
    # Optionally drop unwanted site types
    pillars = coords.pillars
    if include_sources is not None:
        pillars = [p for p in pillars if p.get("site_type", "detected") in include_sources]

    # Number the sites in order
    sites = [
        Site(
            site_id=i, x=float(p["x"]), y=float(p["y"]),
            source=p.get("site_type", "detected"),
            grid_i=p.get("row"), grid_j=p.get("col"),
            area_px=p.get("area_px"), radius_px=p.get("radius_px"),
        )
        for i, p in enumerate(pillars)
    ]

    lat_dict = coords.lattice
    if lat_dict is not None:
        # Use the grid from stage 0
        pitch = (lat_dict["pitch_x"] + lat_dict["pitch_y"]) / 2
        a = np.array([lat_dict["pitch_x"], 0.0])
        b = np.array([0.0, lat_dict["pitch_y"]])
        # Stage 0 only fits straight grids, so there is never any rotation
        rotation_deg = 0.0
        # Distance of each detected pillar from its ideal grid position
        resids = [
            math.hypot(p["x"] - p["grid_x"], p["y"] - p["grid_y"])
            for p in coords.pillars
            if p.get("site_type") == "detected" and p.get("grid_x") is not None
        ]
        median_resid = float(np.median(resids)) if resids else float("nan")
    else:
        # No grid, so estimate the spacing
        pitch = _fallback_pitch(sites)
        a, b = np.array([pitch, 0.0]), np.array([0.0, pitch])
        rotation_deg = 0.0
        median_resid = float("nan")

    # Decide whether the grid can be trusted
    n_on_grid = sum(1 for s in sites if s.source in ("detected", "inferred"))
    if lat_dict is None:
        lattice_ok, note = False, "no lattice fit in coords.json (too few raw detections upstream)"
    elif n_on_grid < min_sites_for_ok:
        lattice_ok, note = False, f"only {n_on_grid} on-grid sites (< {min_sites_for_ok})"
    elif not np.isfinite(pitch) or pitch <= 0:
        lattice_ok, note = False, f"pitch looks wrong ({pitch!r})"
    else:
        lattice_ok, note = True, ""

    lattice = Lattice(pitch=pitch, a=a, b=b, rotation_deg=rotation_deg,
                       median_resid=median_resid)
    return SiteTable(sites, lattice, lattice_ok, note)


def site_table_rows(table: SiteTable) -> list[dict]:
    """Return the sites as rows for a CSV file."""
    return [
        {"site_id": s.site_id, "x": round(s.x, 2), "y": round(s.y, 2), "source": s.source,
         "grid_i": s.grid_i, "grid_j": s.grid_j, "area_px": s.area_px, "radius_px": s.radius_px}
        for s in table.sites
    ]


# SMALL HELPERS

def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows to a CSV file, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def preproc_dict() -> dict:
    """The crop settings. Saved with the crops and the model, so scoring cuts
    crops the same way as training did."""
    return {
        "context_pitches": config.CONTEXT_PITCHES,
        "out_size": config.OUT_SIZE,
        "pillar_r_frac": config.PILLAR_R_FRAC,
        "slide_at_edges": config.SLIDE_AT_EDGES,
        "z_smooth": config.Z_SMOOTH,
    }


def describe_series(series: "Series", table: SiteTable, n_slices: int, n_sel_slices: int) -> None:
    """Print a one-line summary of a series."""
    c = table.counts_by_source()
    flag = "" if table.lattice_ok else f"   <-- {table.lattice_note}"
    print(f"{series.name:<30} {len(table):>4} sites "
          f"({c['detected']} detected, {c['off_lattice']} off-lattice, {c['inferred']} inferred)  "
          f"{n_sel_slices}/{n_slices} slices in range  pitch={table.lattice.pitch:.1f}px{flag}")


# CUTTING CROPS

def build_crop(field: np.ndarray, all_xy: np.ndarray, site_id: int, pitch: float,
                context_pitches: float | None = None, out_size: int | None = None,
                pillar_r_frac: float | None = None,
                slide_at_edges: bool | None = None) -> Image.Image:
    """Cut out one pillar as a colour picture.
    Red = MBP, green = all pillars, blue = a dot on the pillar to score.
    Near the image edge the window slides inwards."""
    # Use config.py for anything not given
    context_pitches = config.CONTEXT_PITCHES if context_pitches is None else context_pitches
    out_size = config.OUT_SIZE if out_size is None else out_size
    pillar_r_frac = config.PILLAR_R_FRAC if pillar_r_frac is None else pillar_r_frac
    slide_at_edges = config.SLIDE_AT_EDGES if slide_at_edges is None else slide_at_edges

    # Square window centred on the pillar
    h, w = field.shape
    side = context_pitches * pitch
    cx, cy = all_xy[site_id]

    x0, y0 = cx - side / 2, cy - side / 2
    x1, y1 = x0 + side, y0 + side

    # Shift the window back inside the image if it overhangs an edge
    if slide_at_edges:
        if x0 < 0:
            x1 -= x0; x0 = 0.0
        if y0 < 0:
            y1 -= y0; y0 = 0.0
        if x1 > w:
            x0 -= (x1 - w); x1 = float(w)
        if y1 > h:
            y0 -= (y1 - h); y1 = float(h)
    # Keep the window inside the image
    x0 = max(0.0, x0)
    y0 = max(0.0, y0)
    x1 = min(float(w), x1)
    y1 = min(float(h), y1)

    # Round to whole pixels
    x0i, y0i = int(round(x0)), int(round(y0))
    x1i, y1i = max(x0i + 1, int(round(x1))), max(y0i + 1, int(round(y1)))
    x1i, y1i = min(w, x1i), min(h, y1i)

    # Red channel: the MBP image
    crop_w, crop_h = x1i - x0i, y1i - y0i
    r_channel = np.zeros((crop_h, crop_w), dtype=np.uint8)
    src = field[y0i:y1i, x0i:x1i]
    r_channel[: src.shape[0], : src.shape[1]] = src

    # Green (pillars) and blue (dot) channels, empty to start with
    pillar_r = pillar_r_frac * pitch
    g_img = Image.new("L", (crop_w, crop_h), 0)
    gd = ImageDraw.Draw(g_img)
    b_img = Image.new("L", (crop_w, crop_h), 0)
    bd = ImageDraw.Draw(b_img)

    # Draw a disk for every site inside (or just outside) the window
    target_lx = target_ly = None
    margin = pillar_r + 2
    for sid in range(all_xy.shape[0]):
        sx, sy = all_xy[sid]
        if np.isnan(sx):
            continue
        if not (x0i - margin <= sx <= x1i + margin and y0i - margin <= sy <= y1i + margin):
            continue
        lx, ly = sx - x0i, sy - y0i
        gd.ellipse([lx - pillar_r, ly - pillar_r, lx + pillar_r, ly + pillar_r], fill=255)
        if sid == site_id:
            target_lx, target_ly = lx, ly

    if target_lx is None:
        target_lx, target_ly = cx - x0i, cy - y0i
    # Dot on the pillar being scored
    marker_r = max(2.0, pillar_r * 0.35)
    bd.ellipse([target_lx - marker_r, target_ly - marker_r,
                target_lx + marker_r, target_ly + marker_r], fill=255)

    # Combine the channels and resize for the model
    rgb = np.stack([r_channel, np.array(g_img), np.array(b_img)], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    return img.resize((out_size, out_size), Image.LANCZOS)


# FINDING SERIES

@dataclass
class Series:
    """One field of view: an MBP stack and its matching coords.json."""
    name: str            # "<series folder>/<position key>", unique per stack
    mbp_dir: Path         # the mbp folder (may hold more than one stack)
    mbp_stack_id: str     # which stack within mbp_dir this Series is
    coords_path: Path     # the matching coords.json from stage 0

    def coords(self) -> CoordsFile:
        """Load the coords.json for this series."""
        data = json.loads(self.coords_path.read_text())
        shape = tuple(data["image_shape"]) if data.get("image_shape") else None
        return CoordsFile(
            pillars=data.get("pillars", []), lattice=data.get("lattice"),
            image_shape=shape, stack_id=data.get("stack_id", ""), path=self.coords_path,
        )


def discover_series(root_dir: Path) -> list[Series]:
    """Find every series that has both stage 0 results and an MBP stack."""
    root_dir = Path(root_dir)
    series_list: list[Series] = []

    mbp_dirs = sorted(p for p in root_dir.rglob("*")
                       if p.is_dir() and p.name.lower() == config.MBP_DIRNAME.lower())

    for mbp_dir in mbp_dirs:
        # The series name is the folder path below the root
        series_folder = mbp_dir.parent
        try:
            series_name = series_folder.relative_to(root_dir).as_posix()
        except ValueError:
            series_name = series_folder.name
        series_name = series_name or series_folder.name

        # List the MBP stacks in this folder by position
        mbp_stacks: dict[str, str] = {}   # position key -> mbp stack id
        for png_path in mbp_dir.glob("*.png"):
            parsed = _parse_z_filename(png_path.name)
            if parsed is None:
                continue
            stack_id, _ = parsed
            mbp_stacks.setdefault(strip_channel_token(stack_id), stack_id)

        # Stage 0 results for this series
        coords_dir = Path(config.PILLAR_DETECT_DIR) / series_name
        if not coords_dir.exists():
            print(f"  ! no detect_pillars.py output for series '{series_name}' "
                  f"(expected {coords_dir}) -- run detect_pillars first, skipping")
            continue

        # Match each pillar stack to its MBP stack
        for coords_path in sorted(coords_dir.glob("*_coords.json")):
            pillar_stack_id = coords_path.name[: -len("_coords.json")]
            key = strip_channel_token(pillar_stack_id)
            mbp_stack_id = mbp_stacks.get(key)
            if mbp_stack_id is None:
                print(f"  ! no matching mbp stack for {series_name}/{pillar_stack_id} "
                      f"(looked for position key '{key}' in {mbp_dir}) -- skipping")
                continue
            series_list.append(Series(
                name=f"{series_name}/{key}", mbp_dir=mbp_dir,
                mbp_stack_id=mbp_stack_id, coords_path=coords_path,
            ))

    return series_list


# TRAINING VARIATION

class DihedralTransform:
    """Randomly rotates by 90 degree steps and mirrors a crop for training.
    The wrap score is the same whichever way round the crop is."""

    def __init__(self, rng: np.random.Generator):
        """Store the random number generator."""
        self.rng = rng

    def __call__(self, img: Image.Image) -> Image.Image:
        """Rotate and mirror one crop."""
        k = int(self.rng.integers(0, 4))
        if k:
            img = img.rotate(90 * k)
        if self.rng.integers(0, 2):
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return img
