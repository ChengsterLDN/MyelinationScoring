"""STAGE 1B: MAKE CROPS (ALL OR SAMPLE)

The same as 1 CROP, but it can also cut out every pillar and every slice.
The random sample is still listed first, so it gets labelled first.

Saves in CROPS_DIR:
  <series>/s<site>_z<slice>.png  the crops
  manifest.csv                   list of every crop, in labelling order
  preproc.json                   how the crops were cut
  sites/<series>.csv             every site
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import config
from wrap_common import (
    build_crop, build_site_table, describe_series, discover_series,
    image_shape, list_slices, load_slice_smoothed, normalise, preproc_dict,
    select_slices, site_table_rows, write_csv,
)


def parse_args() -> argparse.Namespace:
    """Read command-line options. Defaults come from config.py."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=config.ROOT_DIR)
    p.add_argument("--out", type=Path, default=config.CROPS_DIR)
    p.add_argument("--pillars-per-series", type=int, default=config.PILLARS_PER_SERIES,
                   help="how many sites to sample per series; 0 or a negative "
                        "number means every site (same as --all-sites)")
    p.add_argument("--all-sites", action="store_true",
                   help="crop EVERY site in the registry, not a sample. The "
                        "stratified sample still sets the labelling order.")
    p.add_argument("--slices-per-pillar", type=int, default=config.SLICES_PER_PILLAR,
                   help="z-slices per pillar, spread evenly through the usable "
                        "range; 0 or a negative number means every slice "
                        "(same as --all-slices)")
    p.add_argument("--all-slices", action="store_true",
                   help="crop EVERY usable z-slice, not an even spread. This is "
                        "the setting that multiplies fastest - 40 slices instead "
                        "of 6 is 7x the crops.")
    p.add_argument("--z-range", type=str, default=None, help="e.g. 5:45")
    p.add_argument("--seed", type=int, default=config.SAMPLE_SEED)
    return p.parse_args()


def stratified_sample(table, n_wanted: int, rng: np.random.Generator) -> list[int]:
    """Choose the random sample of sites to label first.
    Each site type (detected, inferred, off the grid) gets a fair share."""
    by_source: dict[str, list[int]] = {}
    for s in table.sites:
        by_source.setdefault(s.source, []).append(s.site_id)

    n_wanted = min(n_wanted, len(table))
    picked: list[int] = []
    total = len(table)

    # Each site type gets a share based on its size, at least one
    for source, ids in by_source.items():
        share = max(1, int(round(n_wanted * len(ids) / total)))
        share = min(share, len(ids))
        picked += rng.choice(ids, size=share, replace=False).tolist()

    # Rounding can give too many, so remove some at random
    if len(picked) > n_wanted:
        picked = rng.choice(picked, size=n_wanted, replace=False).tolist()
    return sorted(int(p) for p in picked)


def select_sites(table, n_wanted: int, all_sites: bool,
                  rng: np.random.Generator) -> tuple[list[int], dict[int, int]]:
    """Choose which sites to crop and the order to label them in.
    The sample has priority 0. Any others follow in random order, so you can
    stop labelling early and still have a fair mix.
    Returns (site numbers, priority of each site)."""
    # The sample comes first
    first = stratified_sample(table, n_wanted, rng)
    if not all_sites:
        return first, {sid: 0 for sid in first}

    # The other sites follow in random order
    rest = [s.site_id for s in table.sites if s.site_id not in set(first)]
    rng.shuffle(rest)
    priority = {sid: 0 for sid in first}
    priority.update({sid: i + 1 for i, sid in enumerate(rest)})
    return sorted(first + rest), priority


def main() -> None:
    """Cut and save the crops for every series."""
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    # Slice range from config.py, unless --z-range is given
    z_range = config.Z_RANGE
    if args.z_range:
        lo, hi = args.z_range.split(":")
        z_range = (int(lo), int(hi))

    # Save the crop settings
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "preproc.json").write_text(json.dumps(preproc_dict(), indent=2))

    # Find the series to process
    series_list = discover_series(args.root)
    if not series_list:
        print(f"No series/stack found under {args.root} with both a "
              f"detect_pillars.py coords.json and a matching '{config.MBP_DIRNAME}' "
              f"stack. Run detect_pillars first if you haven't.")
        return

    manifest: list[dict] = []  # one row per crop written
    n_total_sites = 0
    # 0 or less means all of them
    all_sites = args.all_sites or args.pillars_per_series <= 0
    all_slices = args.all_slices or args.slices_per_pillar <= 0
    print(f"Root : {args.root}")
    print(f"Out  : {args.out}")
    print(f"Series/stacks found: {len(series_list)}")
    if all_sites:
        print("Cropping EVERY site in each registry. The stratified sample still "
              "runs and marks the first sites to label as priority 0 in the "
              "manifest; the rest follow in shuffled order.")
    if all_slices:
        print("Cropping EVERY usable z-slice per site. Note that neighbouring "
              "slices of one pillar are near-duplicates: they multiply the disk "
              "and the labelling, not the information. GROUP_KEY='series' keeps "
              "them out of both sides of the train/eval split.")

    for series in series_list:
        # The folder may hold several stacks, so only load this one
        refs = list_slices(series.mbp_dir, series.mbp_stack_id)
        if not refs:
            print(f"  ! no mbp slices found for {series.name} in {series.mbp_dir} -- skipping")
            continue

        # Get the sites and the slices in range
        shape = image_shape(refs)
        table = build_site_table(series.coords(), shape)
        sel_z = select_slices(refs, z_range)

        # Print a summary and save the site list
        describe_series(series, table, len(refs), len(sel_z))
        write_csv(args.out / "sites" / f"{series.name}.csv", site_table_rows(table))

        if len(table) == 0:
            print(f"    ! no sites for {series.name} -- skipping crops")
            continue

        all_xy = table.xy
        pitch = table.lattice.pitch
        # Size of the sample to label first
        n_first = args.pillars_per_series if args.pillars_per_series > 0 else (
            config.PILLARS_PER_SERIES if config.PILLARS_PER_SERIES > 0 else 40)
        picked, priority = select_sites(table, min(n_first, len(table)),
                                         all_sites, rng)

        if all_slices:
            z_picks = list(sel_z)
        else:
            # Spread evenly, so the harder slices at the ends are included
            n_slices = min(args.slices_per_pillar, len(sel_z))
            z_picks = sorted({sel_z[i] for i in
                              np.linspace(0, len(sel_z) - 1, n_slices).round().astype(int)})

        (args.out / series.name).mkdir(parents=True, exist_ok=True)
        by_source = {s.site_id: s.source for s in table.sites}

        for zi in z_picks:
            # Load and smooth the slice, then convert it to 8-bit
            field = normalise(load_slice_smoothed(refs, zi, config.Z_SMOOTH))
            for sid in picked:
                crop = build_crop(field, all_xy, sid, pitch)
                rel = Path(series.name) / f"s{sid:04d}_z{zi:03d}.png"
                crop.save(args.out / rel)
                manifest.append({
                    "filepath": rel.as_posix(), "series": series.name,
                    "site_id": sid, "source": by_source[sid],
                    "priority": priority[sid],
                    "slice_idx": zi, "slice_key": refs[zi].key,
                    "x": int(all_xy[sid, 0]), "y": int(all_xy[sid, 1]),
                })
            # Keep progress on one line when cropping every slice
            print(f"    z={zi:>3} ({refs[zi].key}): {len(picked)} crops", end="\r"
                  if all_slices else "\n")
        if all_slices:
            print(f"    {len(picked)} sites x {len(z_picks)} slices = "
                  f"{len(picked) * len(z_picks)} crops" + " " * 20)
        n_total_sites += len(picked)

    # Put the crops in labelling order
    manifest.sort(key=lambda r: (r["priority"], r["series"], r["site_id"],
                                  r["slice_idx"]))
    write_csv(args.out / "manifest.csv", manifest)

    # Summary and warnings
    n_first = sum(1 for r in manifest if r["priority"] == 0)
    print(f"\n{len(manifest)} crops from {n_total_sites} sites written to {args.out}")
    if all_sites and len(manifest) > n_first:
        print(f"  the first {n_first} rows of manifest.csv are the stratified "
              f"sample - label those before working into the remaining "
              f"{len(manifest) - n_first}")
    if len(manifest) > 5000:
        print(f"  ! {len(manifest)} crops is far more than anyone hand-labels. "
              f"That is fine if you wanted them for scoring or pseudo-labelling; "
              f"if the goal is a training set, label in manifest order and stop "
              f"when the classes stop improving.")
    print("Next: python -m label_crops")


if __name__ == "__main__":
    main()
