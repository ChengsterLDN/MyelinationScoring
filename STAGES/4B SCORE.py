"""STAGE 4B: SCORE WITH A COMBINED PICTURE (MIP)

Scores every pillar on every slice, as 4 SCORE does. It then combines the
slices where a pillar showed wrapping into one picture (a maximum intensity
projection, or MIP) and scores that too. This helps when a ring is tilted and
no single slice shows all of it.

The default rule, "maxmip", takes the higher of the best slice and the MIP.
The MIP is toned down first, so it does not score higher just by being
brighter.

Saves in the output folder:
  directory_summary.csv     main results, one row per series plus a total
  per_series_counts.csv     the same in more detail
  per_stack_counts.csv      counts on each slice
  per_pillar/, per_slice/   score of every pillar, overall and on each slice
  sites/                    every site
  qc/                       images with a coloured ring round each pillar
  qc/mips/                  pillars whose score was raised by the MIP
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModelForImageClassification

import config
from wrap_common import (
    build_crop, build_site_table, describe_series, discover_series,
    image_shape, list_slices, load_slice_smoothed, normalise, select_slices,
    site_table_rows, write_csv,
)


# SETTINGS

NUM_LABELS = config.NUM_LABELS
CLASS_NAMES = config.CLASS_NAMES
# Rules for combining slices into one score
AGG_RULES = ["max", "maxmip", "consec2", "consec3", "meanprob", "q90"]
# Ring colour for each class
CLASS_COLOURS = {0: (90, 90, 90), 1: (60, 140, 255),
                 2: (255, 190, 40), 3: (60, 220, 90)}
MIP_PROJ = ["max", "topk"]                     # ways to combine the slices
MIP_DULL = ["match", "gamma", "scale", "none"]  # ways to tone the MIP down


# COMBINING SLICES INTO ONE SCORE

def _consec(preds: np.ndarray, k: int) -> int:
    """Highest class reached on k slices in a row."""
    # Try the highest class first
    for c in range(NUM_LABELS - 1, 0, -1):
        run = 0
        for p in preds:
            run = run + 1 if p >= c else 0
            if run >= k:
                return c
    return 0


# maxmip is added later, because it needs the MIP scores
AGG_FUNCS = {
    "max":      lambda pr, pb: int(pr.max()),                       # best slice
    "consec2":  lambda pr, pb: _consec(pr, 2),                      # held 2 slices
    "consec3":  lambda pr, pb: _consec(pr, 3),                      # held 3 slices
    "meanprob": lambda pr, pb: int(np.argmax(pb.mean(axis=0))),     # mean probability
    "q90":      lambda pr, pb: int(np.floor(np.percentile(pr, 90))),  # 90th percentile
}


def counts_of(classes) -> dict[int, int]:
    """Count how many pillars are in each class."""
    c = Counter(int(v) for v in classes)
    return {k: c.get(k, 0) for k in range(NUM_LABELS)}


# MAKING THE MIP

def _vmax(ref, st: np.ndarray) -> float:
    """Largest possible pixel value for this type of image."""
    a = np.asarray(ref)
    # Whole-number images, for example 255 for 8-bit
    if np.issubdtype(a.dtype, np.integer):
        return float(np.iinfo(a.dtype).max)
    # Decimal images: 0 to 1 or 0 to 255, judged from the data
    return 1.0 if float(st.max()) <= 1.0 else 255.0


def _as_like(ref, arr: np.ndarray):
    """Convert an array back to the same image type as the original crop."""
    a = np.asarray(ref)
    # Round and clip back into integer range if needed
    if np.issubdtype(a.dtype, np.integer):
        info = np.iinfo(a.dtype)
        arr = np.clip(np.rint(arr), info.min, info.max).astype(a.dtype)
    else:
        arr = arr.astype(a.dtype)
    if isinstance(ref, Image.Image):
        return Image.fromarray(arr, mode=ref.mode)
    return arr


def _match_1(m: np.ndarray, st: np.ndarray) -> np.ndarray:
    """Give the MIP the brightness spread of an average single slice.
    The bright areas stay in the same places."""
    # Average brightness spread of the slices
    ref = np.sort(st.reshape(len(st), -1), axis=1).mean(axis=0)
    flat = m.ravel()
    out = np.empty_like(flat, dtype=np.float32)
    # Darkest MIP pixel gets the darkest value, and so on
    out[np.argsort(flat, kind="stable")] = ref
    return out.reshape(m.shape)


def match_to_slices(m: np.ndarray, st: np.ndarray) -> np.ndarray:
    """Match the brightness of the MIP to the slices, one channel at a time."""
    if m.ndim == 3:                                   # per channel
        out = np.empty_like(m, dtype=np.float32)
        for ch in range(m.shape[2]):
            out[..., ch] = _match_1(m[..., ch], st[..., ch])
        return out
    return _match_1(m, st)


def project_crops(crops, proj="max", dull="match", gamma=1.6, scale=0.7, topk=2):
    """Combine crops of one pillar from several slices into one picture,
    then tone its brightness down."""
    st = np.stack([np.asarray(c).astype(np.float32) for c in crops])

    # Average the k brightest values, or take the maximum
    if proj == "topk" and len(st) > 1:
        k = min(max(int(topk), 1), len(st))
        m = np.sort(st, axis=0)[-k:].mean(axis=0)
    else:
        m = st.max(axis=0)

    # Tone the brightness down
    if dull == "match" and len(st) > 1:
        m = match_to_slices(m, st)
    elif dull == "gamma":
        v = _vmax(crops[0], st)
        m = v * np.clip(m / v, 0.0, 1.0) ** float(gamma)
    elif dull == "scale":
        m = m * float(scale)

    return _as_like(crops[0], m)


def normalise_stack(raws, p_lo=1.0, p_hi=99.5, step=4) -> list:
    """Convert a stack to 8-bit using the same contrast for every slice."""
    # Use some of the pixels to choose the contrast
    sample = np.concatenate([np.asarray(r)[::step, ::step].ravel() for r in raws])
    lo, hi = np.percentile(sample.astype(np.float32), [p_lo, p_hi])
    if hi <= lo:
        hi = lo + 1.0
    out = []
    for r in raws:
        a = (np.asarray(r).astype(np.float32) - lo) / (hi - lo)
        out.append((np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8))
    return out


# SCORING

@torch.no_grad()
def score_crops(model, processor, crops, device) -> np.ndarray:
    """Score a batch of crops. Returns the probability of each class."""
    enc = processor(images=crops, return_tensors="pt").to(device)
    logits = model(**enc).logits
    return torch.softmax(logits, -1).float().cpu().numpy()


@torch.no_grad()
def score_field(model, processor, field8, all_xy, pitch, geo, device, batch_size):
    """Score every pillar on one slice.
    Returns the probability of each class for each pillar."""
    out = np.zeros((len(all_xy), NUM_LABELS), dtype=np.float32)
    for start in range(0, len(all_xy), batch_size):
        idxs = range(start, min(start + batch_size, len(all_xy)))
        crops = [build_crop(field8, all_xy, i, pitch, **geo) for i in idxs]
        out[start:start + len(crops)] = score_crops(model, processor, crops, device)
    return out


def save_mip_qc(path: Path, ref, mip) -> None:
    """Save the best single slice and the MIP side by side."""
    def rgb8(x):
        """Convert any crop to an 8-bit colour image."""
        a = np.asarray(x)
        if np.issubdtype(a.dtype, np.floating):
            a = a * 255.0 if a.max() <= 1.0 else a
        a = np.clip(a, 0, 255).astype(np.uint8)
        return np.stack([a] * 3, -1) if a.ndim == 2 else a[..., :3]

    # Put them side by side with a white gap
    a, b = rgb8(ref), rgb8(mip)
    gap = np.full((a.shape[0], 4, 3), 255, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([a, gap, b], axis=1)).save(path)


@torch.no_grad()
def score_site_mips(model, processor, fields, preds, all_xy, pitch, geo,
                    device, batch_size, proj="max", dull="match", gamma=1.6,
                    scale=0.7, topk=2, qc_dir: Path | None = None, qc_limit=0):
    """Make and score one MIP per pillar, from the slices that scored above 0.
    Pillars with no such slice stay at class 0.
    Returns (class probabilities, number of slices used) for each pillar."""
    n_sites = len(all_xy)
    # Every pillar starts as class 0
    probs = np.zeros((n_sites, NUM_LABELS), dtype=np.float32)
    probs[:, 0] = 1.0
    n_used = np.zeros(n_sites, dtype=int)

    pend: list[tuple] = []        # (site_id, mip crop, best slice crop, slice max)
    n_qc = 0                      # QC images saved so far

    def flush() -> None:
        """Score the MIPs waiting in the queue."""
        nonlocal n_qc
        if not pend:
            return
        p = score_crops(model, processor, [c for _, c, _, _ in pend], device)
        for k, (sid, mip, ref, smax) in enumerate(pend):
            probs[sid] = p[k]
            cls = int(p[k].argmax())
            # Save a picture if the MIP raised the score
            if qc_dir is not None and n_qc < qc_limit and cls > smax:
                save_mip_qc(qc_dir / f"site{sid:04d}_slice{smax}_mip{cls}.png",
                            ref, mip)
                n_qc += 1
        pend.clear()

    for sid in range(n_sites):
        # Slices where this pillar scored above 0
        keep = np.nonzero(preds[:, sid] > 0)[0]
        n_used[sid] = len(keep)
        if len(keep) == 0:
            continue
        crops = [build_crop(fields[n], all_xy, sid, pitch, **geo) for n in keep]
        # Queue the MIP with the best single slice and its class
        pend.append((
            sid,
            project_crops(crops, proj=proj, dull=dull, gamma=gamma,
                          scale=scale, topk=topk),
            crops[int(np.argmax(preds[keep, sid]))],
            int(preds[keep, sid].max()),
        ))
        # Score once there is a full batch
        if len(pend) >= batch_size:
            flush()
        print(f"    MIP {sid + 1}/{n_sites}", end="\r")
    flush()  # score any remainder
    print(" " * 40, end="\r")
    return probs, n_used


def qc_overlay(field8, table, classes, path: Path, pitch: float) -> None:
    """Save the image with a ring round each pillar, coloured by its score.
    Thick rings are inferred or off the grid."""
    img = Image.merge("RGB", [Image.fromarray(field8)] * 3)
    draw = ImageDraw.Draw(img)
    r = max(4.0, pitch * config.PILLAR_R_FRAC * 1.35)
    for s, c in zip(table.sites, classes):
        col = CLASS_COLOURS[int(c)]
        width = 3 if s.source == "detected" else 6      # thick = inferred/off-lattice
        draw.ellipse([s.x - r, s.y - r, s.x + r, s.y + r], outline=col, width=width)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


# MAIN

def main() -> None:
    """Score every series, run the MIP pass and save the results."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=config.ROOT_DIR)
    p.add_argument("--model", type=Path, default=config.MODEL_DIR)
    p.add_argument("--out", type=Path, default=config.RESULTS_DIR)
    # Uses maxmip by default, not AGG_RULE from config.py
    p.add_argument("--agg", default="maxmip", choices=AGG_RULES)
    p.add_argument("--no-mip", action="store_true",
                   help="skip the per-site MIP pass; agg_maxmip becomes agg_max")
    p.add_argument("--mip-proj", default="max", choices=MIP_PROJ,
                   help="per-pixel max, or mean of the k brightest slices")
    p.add_argument("--mip-topk", type=int, default=2, help="k for --mip-proj topk")
    p.add_argument("--mip-dull", default="match", choices=MIP_DULL,
                   help="how to pull MIP intensities back to single-slice levels")
    p.add_argument("--mip-gamma", type=float, default=1.6,
                   help=">1 darkens, for --mip-dull gamma")
    p.add_argument("--mip-scale", type=float, default=0.7,
                   help="multiplier for --mip-dull scale")
    p.add_argument("--mip-global-norm", action="store_true",
                   help="renormalise the sub-stack on shared percentiles for the "
                        "MIP instead of using the per-slice stretch (2nd copy in RAM)")
    p.add_argument("--mip-qc", type=int, default=12,
                   help="save up to N slice|MIP comparisons per series (0 = off)")
    p.add_argument("--denominator", default=config.PRIMARY_DENOMINATOR,
                   choices=["detected", "all"])
    p.add_argument("--z-range", default=None, help="e.g. 5:45")
    p.add_argument("--batch-size", type=int, default=config.INFER_BATCH)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    if args.no_mip and args.agg == "maxmip":
        print("! --no-mip with --agg maxmip: counts will be identical to max.")

    # Use the crop settings the model was trained with
    pre_path = args.model / "preproc.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text())
    else:
        pre = {"context_pitches": config.CONTEXT_PITCHES, "out_size": config.OUT_SIZE,
               "pillar_r_frac": config.PILLAR_R_FRAC,
               "slide_at_edges": config.SLIDE_AT_EDGES, "z_smooth": config.Z_SMOOTH}
        print("! No preproc.json with the model - using config defaults. If the "
              "crops were made with different settings, scores will be wrong.")

    geo = {k: pre[k] for k in
           ("context_pitches", "out_size", "pillar_r_frac", "slide_at_edges")
           if k in pre}
    z_smooth = pre.get("z_smooth", config.Z_SMOOTH)

    # Slice range from config.py, unless --z-range is given
    z_range = config.Z_RANGE
    if args.z_range:
        lo, hi = args.z_range.split(":")
        z_range = (int(lo), int(hi))

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}   Model: {args.model}   Aggregation: {args.agg}")
    if args.no_mip:
        print("MIP pass: off")
    else:
        print(f"MIP: proj={args.mip_proj}"
              f"{f'(k={args.mip_topk})' if args.mip_proj == 'topk' else ''}  "
              f"dull={args.mip_dull}"
              f"{f'(g={args.mip_gamma})' if args.mip_dull == 'gamma' else ''}"
              f"{f'(s={args.mip_scale})' if args.mip_dull == 'scale' else ''}  "
              f"global_norm={args.mip_global_norm}")

    # LOAD THE MODEL
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForImageClassification.from_pretrained(args.model).to(device).eval()

    stack_rows: list[dict] = []   # one row per slice
    series_rows: list[dict] = []  # one row per series/stack

    for series in discover_series(args.root):
        # Load the slices and sites.
        # Uses every slice in the mbp folder, so keep one stack per folder.
        refs = list_slices(series.mbp_dir)
        shape = image_shape(refs)
        table = build_site_table(series.coords(), shape)
        sel_z = select_slices(refs, z_range)

        describe_series(series, table, len(refs), len(sel_z))
        write_csv(args.out / "sites" / f"{series.name}.csv", site_table_rows(table))

        all_xy = table.xy
        pitch = table.lattice.pitch
        # Probabilities, indexed by slice, site and class
        probs = np.zeros((len(sel_z), len(table), NUM_LABELS), dtype=np.float32)
        last_field = None
        # Only filled if the MIP pass needs the slices again
        fields: list = [None] * len(sel_z)
        raws: list = [None] * len(sel_z)

        # SCORE EVERY SLICE
        for n, zi in enumerate(sel_z):
            raw = load_slice_smoothed(refs, zi, z_smooth)
            field8 = normalise(raw)
            probs[n] = score_field(model, processor, field8, all_xy, pitch,
                                   geo, device, args.batch_size)
            # Keep the slice for the MIP pass
            if not args.no_mip:
                if args.mip_global_norm:
                    raws[n] = raw
                else:
                    fields[n] = field8
            last_field = field8
            print(f"    z={zi:>3}  ({n + 1}/{len(sel_z)})", end="\r")
        print(" " * 40, end="\r")

        # Most likely class for each pillar on each slice
        preds = probs.argmax(axis=2)
        src = [s.source for s in table.sites]

        # SCORE THE MIPS
        if args.no_mip:
            # No MIP pass, so give every pillar class 0
            mip_probs = np.zeros((len(table), NUM_LABELS), dtype=np.float32)
            mip_probs[:, 0] = 1.0
            n_mip = np.zeros(len(table), dtype=int)
        else:
            # Use the same contrast for every slice, if asked
            if args.mip_global_norm:
                fields = normalise_stack(raws)
                raws = []
            mip_probs, n_mip = score_site_mips(
                model, processor, fields, preds, all_xy, pitch, geo,
                device, args.batch_size, proj=args.mip_proj, dull=args.mip_dull,
                gamma=args.mip_gamma, scale=args.mip_scale, topk=args.mip_topk,
                qc_dir=args.out / "qc" / "mips" / series.name,
                qc_limit=max(args.mip_qc, 0))
        fields, raws = [], []                          # release the stack
        mip_pred = mip_probs.argmax(axis=1).astype(int)

        # SAVE THE SCORES FOR EACH SLICE
        write_csv(args.out / "per_slice" / f"{series.name}.csv", [
            {"site_id": sid, "source": src[sid], "slice_idx": zi,
             "slice_key": refs[zi].key, "pred": int(preds[n, sid]),
             **{f"p{c}": round(float(probs[n, sid, c]), 4) for c in range(NUM_LABELS)}}
            for n, zi in enumerate(sel_z) for sid in range(len(table))
        ])

        # Count the classes on each slice, for detected sites and for all sites
        det = table.detected_mask
        for n, zi in enumerate(sel_z):
            c_all = counts_of(preds[n])
            c_det = counts_of(preds[n][det])
            stack_rows.append({
                "series": series.name, "slice_idx": zi, "slice_key": refs[zi].key,
                **{f"det_class_{k}": c_det[k] for k in range(NUM_LABELS)},
                **{f"all_class_{k}": c_all[k] for k in range(NUM_LABELS)},
            })

        # COMBINE THE SLICES
        # Work out every rule
        agg = {rule: np.array([fn(preds[:, s], probs[:, s, :])
                               for s in range(len(table))], dtype=int)
               for rule, fn in AGG_FUNCS.items()}
        # The MIP can raise a score but never lower it
        agg["maxmip"] = np.maximum(agg["max"], mip_pred).astype(int)
        upgraded = mip_pred > agg["max"]

        # One row per pillar, with the score under every rule and the MIP result
        write_csv(args.out / "per_pillar" / f"{series.name}.csv", [
            {"site_id": s.site_id, "x": s.x, "y": s.y, "source": s.source,
             "grid_i": s.grid_i, "grid_j": s.grid_j, "n_slices": len(sel_z),
             **{f"agg_{r}": int(agg[r][s.site_id]) for r in AGG_RULES},
             "mip_class": int(mip_pred[s.site_id]),
             "n_mip_slices": int(n_mip[s.site_id]),
             "mip_conf": round(float(mip_probs[s.site_id].max()), 4),
             "mip_upgraded": bool(upgraded[s.site_id]),
             "mean_conf": round(float(probs[:, s.site_id, :].max(axis=1).mean()), 4)}
            for s in table.sites
        ])

        # Save the check image
        if config.WRITE_QC_OVERLAY and last_field is not None:
            qc_overlay(last_field, table, agg[args.agg],
                       args.out / "qc" / f"{series.name}.png", pitch)

        # COUNT THE PILLARS IN EACH CLASS
        c_det = counts_of(agg[args.agg][det])
        c_all = counts_of(agg[args.agg])
        n_det, n_all = int(det.sum()), len(table)
        base = c_det if args.denominator == "detected" else c_all
        n_base = n_det if args.denominator == "detected" else n_all
        # Sites included in the main counts
        keep = det if args.denominator == "detected" else np.ones(n_all, bool)

        row = {
            "series": series.name,
            "n_detected": n_det,
            "n_inferred": table.counts_by_source()["inferred"],
            "n_off_lattice": table.counts_by_source()["off_lattice"],
            "n_all_sites": n_all,
            "lattice_ok": table.lattice_ok,
            "pitch_px": round(pitch, 1),
            "rotation_deg": round(table.lattice.rotation_deg, 2),
            "n_slices": len(sel_z),
            "agg_rule": args.agg,
            "denominator": args.denominator,
            "mip_proj": "off" if args.no_mip else args.mip_proj,
            "mip_topk": args.mip_topk if args.mip_proj == "topk" else "",
            "mip_dull": "off" if args.no_mip else args.mip_dull,
            "mip_global_norm": bool(args.mip_global_norm and not args.no_mip),
            "n_mip_scored": int((n_mip[keep] > 0).sum()),
            "n_mip_upgraded": int(upgraded[keep].sum()),
            **{f"class_{k}_{CLASS_NAMES[k]}": base[k] for k in range(NUM_LABELS)},
            **{f"pct_class_{k}": round(100 * base[k] / max(n_base, 1), 2)
               for k in range(NUM_LABELS)},
            **{f"det_class_{k}": c_det[k] for k in range(NUM_LABELS)},
            **{f"all_class_{k}": c_all[k] for k in range(NUM_LABELS)},
        }
        for rule in AGG_RULES:
            if rule != args.agg:
                c = counts_of(agg[rule][keep])
                row.update({f"alt_{rule}_class_{k}": c[k] for k in range(NUM_LABELS)})
        series_rows.append(row)

        print(f"  [{args.agg}, {args.denominator}] " +
              "  ".join(f"{CLASS_NAMES[k]}={base[k]}" for k in range(NUM_LABELS)))

        # Warn if the MIP raised more than 10% of pillars
        if not args.no_mip:
            n_up = int(upgraded[keep].sum())
            print(f"  MIP: {int((n_mip[keep] > 0).sum())} pillars projected, "
                  f"{n_up} raised above the per-slice max")
            if n_up > 0.1 * max(n_base, 1):
                print(f"  ! the MIP is driving {100 * n_up / max(n_base, 1):.0f}% of "
                      f"the pillars - check qc/mips/{series.name}/ before trusting "
                      f"the headline count")

        # Warn if consec2 gives a different score for more than 10% of pillars
        c2 = counts_of(agg["consec2"][keep])
        drift = sum(abs(base[k] - c2[k]) for k in range(NUM_LABELS)) / 2
        if args.agg in ("max", "maxmip") and drift > 0.1 * max(n_base, 1):
            print(f"  ! {args.agg} and consec2 disagree on ~{int(drift)} pillars "
                  f"({100 * drift / n_base:.0f}%) - likely single-slice misfires")

    # SAVE THE TABLES
    write_csv(args.out / "per_stack_counts.csv", stack_rows)
    write_csv(args.out / "per_series_counts.csv", series_rows)

    # TOTAL OVER ALL SERIES
    total = {"series": "TOTAL", "agg_rule": args.agg,
             "denominator": args.denominator,
             "mip_proj": "off" if args.no_mip else args.mip_proj,
             "mip_dull": "off" if args.no_mip else args.mip_dull}
    for k in ("n_detected", "n_inferred", "n_off_lattice", "n_all_sites", "n_slices",
              "n_mip_scored", "n_mip_upgraded"):
        total[k] = sum(r[k] for r in series_rows)
    for k in range(NUM_LABELS):
        total[f"class_{k}_{CLASS_NAMES[k]}"] = sum(
            r[f"class_{k}_{CLASS_NAMES[k]}"] for r in series_rows)
    n_base = total["n_detected"] if args.denominator == "detected" else total["n_all_sites"]
    for k in range(NUM_LABELS):
        total[f"pct_class_{k}"] = round(
            100 * total[f"class_{k}_{CLASS_NAMES[k]}"] / max(n_base, 1), 2)

    # Main results table
    cols = (["series", "n_detected", "n_inferred", "n_off_lattice", "n_all_sites",
             "n_slices", "agg_rule", "denominator", "mip_proj", "mip_dull",
             "n_mip_scored", "n_mip_upgraded"] +
            [f"class_{k}_{CLASS_NAMES[k]}" for k in range(NUM_LABELS)] +
            [f"pct_class_{k}" for k in range(NUM_LABELS)])
    write_csv(args.out / "directory_summary.csv",
              [{k: r.get(k, "") for k in cols} for r in series_rows] +
              [{k: total.get(k, "") for k in cols}])

    # Print the same table
    print(f"\n{'series':<30}{'sites':>7}" +
          "".join(f"{CLASS_NAMES[k]:>14}" for k in range(NUM_LABELS)) +
          f"{'mip_up':>9}")
    for r in series_rows + [total]:
        n = r.get("n_detected" if args.denominator == "detected" else "n_all_sites", "")
        print(f"{r['series']:<30}{n:>7}" +
              "".join(f"{r[f'class_{k}_{CLASS_NAMES[k]}']:>14}"
                      for k in range(NUM_LABELS)) +
              f"{r.get('n_mip_upgraded', ''):>9}")
    print(f"\nResults -> {args.out}")


if __name__ == "__main__":
    main()
