"""STAGE 1: MAKE CROPS (SAMPLE)

Cuts out a small picture around a random sample of pillars in every series,
ready for labelling. Use 1B CROPALL to cut out every pillar instead.

Saves in CROPS_DIR:
  <series>/s<site>_z<slice>.png  the crops
  manifest.csv                   list of every crop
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
    p.add_argument("--pillars-per-series", type=int, default=config.PILLARS_PER_SERIES)
    p.add_argument("--slices-per-pillar", type=int, default=config.SLICES_PER_PILLAR)
    p.add_argument("--z-range", type=str, default=None, help="e.g. 5:45")
    p.add_argument("--seed", type=int, default=config.SAMPLE_SEED)
    return p.parse_args()


def sample_sites(table, n_wanted: int, rng: np.random.Generator) -> list[int]:
    """Choose a random sample of sites to label.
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


def main() -> None:
    """Cut and save the sampled crops for every series."""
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
    print(f"Root : {args.root}")
    print(f"Out  : {args.out}")
    print(f"Series/stacks found: {len(series_list)}")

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
        # Choose the sites to crop
        picked = sample_sites(table, args.pillars_per_series, rng)

        # Choose slices spread evenly through the range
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
                    "slice_idx": zi, "slice_key": refs[zi].key,
                    "x": int(all_xy[sid, 0]), "y": int(all_xy[sid, 1]),
                })
            print(f"    z={zi:>3} ({refs[zi].key}): {len(picked)} crops")

    write_csv(args.out / "manifest.csv", manifest)
    print(f"\n{len(manifest)} crops written to {args.out}")
    print("Next: python -m label_crops")


if __name__ == "__main__":
    main()
