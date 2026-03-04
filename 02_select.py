#!/usr/bin/env python3
"""Stratified sample selection from catalog.

Supports both hours-based (API source) and count-based (filesystem source)
selection. Stratifies by talkgroup tag, duration bucket, site/county,
and emergency status.

Input:  manifests/catalog.csv
Output: manifests/selected.csv
"""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from config import add_config_arg, load_config, resolve_config_path


def duration_bucket(dur):
    if dur <= 5:
        return "short"
    elif dur <= 15:
        return "medium"
    else:
        return "long"


def select_by_hours(catalog, cfg):
    """Hours-based selection (API source) with tag proportions."""
    sel = cfg.selection
    random.seed(sel.seed)
    random.shuffle(catalog)

    target_seconds = sel.target_hours * 3600
    tag_targets = sel.tag_proportions
    duration_targets = sel.duration_buckets
    emergency_min = sel.emergency_min
    other_quota = sel.other_tag_quota

    # Index by strata
    by_tag = defaultdict(list)
    by_site = defaultdict(list)
    emergency_pool = []

    for r in catalog:
        by_tag[r["tg_tag"]].append(r)
        by_site[r["site"]].append(r)
        if r["emergency"]:
            emergency_pool.append(r)

    selected = {}
    total_dur = 0

    def add(row):
        nonlocal total_dur
        sid = row["sample_id"]
        if sid not in selected:
            selected[sid] = row
            total_dur += row["duration"]
            return True
        return False

    est_calls = int(target_seconds / 8)

    # 1. Emergency quota
    print(f"Selecting emergency calls (target: {emergency_min})...")
    random.shuffle(emergency_pool)
    for r in emergency_pool[:emergency_min]:
        add(r)
    print(f"  Selected {len(selected)} emergency calls ({total_dur/3600:.1f} hrs)")

    # 2. Per-tag quotas with duration sub-stratification
    print("Selecting by talkgroup category...")
    for tag, pct in sorted(tag_targets.items(), key=lambda x: -x[1]):
        tag_target = int(est_calls * pct)
        pool = [r for r in by_tag.get(tag, []) if r["sample_id"] not in selected]
        random.shuffle(pool)

        tag_by_bucket = defaultdict(list)
        for r in pool:
            tag_by_bucket[duration_bucket(r["duration"])].append(r)

        tag_added = 0
        for bucket, bpct in duration_targets.items():
            bucket_target = int(tag_target * bpct)
            bucket_pool = tag_by_bucket.get(bucket, [])
            for r in bucket_pool[:bucket_target]:
                if add(r):
                    tag_added += 1

        print(f"  {tag:<20} target={tag_target:>5}  selected={tag_added:>5}")

    # 3. Other tags
    other_tags = set(by_tag.keys()) - set(tag_targets.keys()) - {""}
    print(f"Selecting from other tags ({len(other_tags)} tags)...")
    for tag in sorted(other_tags):
        pool = [r for r in by_tag[tag] if r["sample_id"] not in selected]
        random.shuffle(pool)
        for r in pool[:other_quota]:
            add(r)

    print(f"  After tag selection: {len(selected)} calls, {total_dur/3600:.1f} hrs")

    # 4. Balance sites
    print("Balancing site representation...")
    site_counts = Counter(r["site"] for r in selected.values())
    sites = list(by_site.keys())
    avg_per_site = len(selected) / max(len(sites), 1)
    for site in sites:
        deficit = int(avg_per_site * 0.7) - site_counts.get(site, 0)
        if deficit > 0:
            pool = [r for r in by_site[site] if r["sample_id"] not in selected]
            random.shuffle(pool)
            added = 0
            for r in pool[:deficit]:
                if add(r):
                    added += 1
            if added > 0:
                print(f"  {site}: topped up {added} calls")

    # 5. Top up / trim
    if total_dur < target_seconds:
        print(f"Topping up to reach {sel.target_hours} hours...")
        remaining = [r for r in catalog if r["sample_id"] not in selected]
        random.shuffle(remaining)
        for r in remaining:
            if total_dur >= target_seconds:
                break
            add(r)

    if total_dur > target_seconds * 1.15:
        print(f"Trimming to ~{sel.target_hours} hours...")
        removable = [r for r in selected.values() if not r["emergency"]]
        random.shuffle(removable)
        for r in removable:
            if total_dur <= target_seconds * 1.05:
                break
            total_dur -= r["duration"]
            del selected[r["sample_id"]]

    return list(selected.values())


def select_by_count(catalog, cfg, exclude_ids=None):
    """Count-based selection (filesystem source) with county proportions."""
    sel = cfg.selection
    random.seed(sel.seed)

    exclude_ids = exclude_ids or set()
    filtered = [r for r in catalog if r["sample_id"] not in exclude_ids]
    target = min(sel.target_count, len(filtered))

    duration_targets = sel.duration_buckets

    # Index by county -> tg_tag -> duration_bucket
    by_county_tag_bucket = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in filtered:
        county = r["county"]
        tag = r["tg_tag"] or "(none)"
        bucket = duration_bucket(r["duration"])
        by_county_tag_bucket[county][tag][bucket].append(r)

    # Shuffle all pools
    for county in by_county_tag_bucket:
        for tag in by_county_tag_bucket[county]:
            for bucket in by_county_tag_bucket[county][tag]:
                random.shuffle(by_county_tag_bucket[county][tag][bucket])

    # County-proportional allocation
    county_counts = Counter(r["county"] for r in filtered)
    total_available = len(filtered)
    county_targets = {}
    for county, cnt in county_counts.items():
        county_targets[county] = int(target * cnt / total_available)

    deficit = target - sum(county_targets.values())
    for county in sorted(county_targets, key=lambda c: county_counts[c], reverse=True):
        if deficit <= 0:
            break
        county_targets[county] += 1
        deficit -= 1

    selected = []

    for county, county_target in county_targets.items():
        county_selected = []
        tags = list(by_county_tag_bucket[county].keys())
        if not tags:
            continue

        per_tag = max(1, county_target // len(tags))
        remainder = county_target - per_tag * len(tags)

        tags_sorted = sorted(tags, key=lambda t: sum(
            len(by_county_tag_bucket[county][t][b]) for b in duration_targets
        ), reverse=True)

        for i, tag in enumerate(tags_sorted):
            tag_target = per_tag + (1 if i < remainder else 0)
            tag_selected = []

            for bucket, bpct in duration_targets.items():
                bucket_target = max(1, int(tag_target * bpct))
                pool = by_county_tag_bucket[county][tag][bucket]
                tag_selected.extend(pool[:bucket_target])

            if len(tag_selected) < tag_target:
                all_remaining = []
                for bucket in duration_targets:
                    pool = by_county_tag_bucket[county][tag][bucket]
                    already = set(id(r) for r in tag_selected)
                    all_remaining.extend(r for r in pool if id(r) not in already)
                tag_selected.extend(all_remaining[:tag_target - len(tag_selected)])

            county_selected.extend(tag_selected[:tag_target])

        if len(county_selected) < county_target:
            selected_set = set(id(r) for r in county_selected)
            remaining_pool = [r for r in filtered
                              if r["county"] == county and id(r) not in selected_set]
            random.shuffle(remaining_pool)
            county_selected.extend(remaining_pool[:county_target - len(county_selected)])

        selected.extend(county_selected[:county_target])

    if len(selected) > target:
        selected = selected[:target]

    random.shuffle(selected)
    return selected


def print_summary(rows):
    total_dur = sum(r["duration"] for r in rows)
    tags = Counter(r["tg_tag"] for r in rows)
    buckets = Counter(duration_bucket(r["duration"]) for r in rows)
    emergency = sum(1 for r in rows if r["emergency"])

    # Detect grouping key
    counties = Counter(r["county"] for r in rows if r["county"])
    sites = Counter(r["site"] for r in rows if r["site"])

    print(f"\n{'='*60}")
    print(f"Selection summary")
    print(f"{'='*60}")
    print(f"Total samples:  {len(rows)}")
    print(f"Total duration: {total_dur/3600:.1f} hours ({total_dur:,.0f} seconds)")
    print(f"Avg duration:   {total_dur/len(rows):.1f} seconds")
    print(f"Emergency:      {emergency}")

    if counties:
        print(f"\nBy county:")
        for county, cnt in counties.most_common():
            dur = sum(r["duration"] for r in rows if r["county"] == county)
            print(f"  {county:<10} {cnt:>6} samples  {dur/3600:.1f} hrs  ({cnt/len(rows)*100:.1f}%)")

    if sites:
        print(f"\nBy site:")
        for site, cnt in sites.most_common():
            dur = sum(r["duration"] for r in rows if r["site"] == site)
            print(f"  {site:<10} {cnt:>5} samples  {dur/3600:.1f} hrs  ({cnt/len(rows)*100:.0f}%)")

    print(f"\nBy talkgroup tag (top 20):")
    for tag, cnt in tags.most_common(20):
        print(f"  {tag or '(none)':<25} {cnt:>5} ({cnt/len(rows)*100:.1f}%)")

    print(f"\nBy duration bucket:")
    for bucket in ["short", "medium", "long"]:
        cnt = buckets.get(bucket, 0)
        print(f"  {bucket:<10} {cnt:>6} ({cnt/len(rows)*100:.0f}%)")


def main():
    parser = argparse.ArgumentParser(description="Stratified sample selection")
    add_config_arg(parser)
    parser.add_argument("--mode", choices=["hours", "count"], default=None,
                        help="Selection mode: 'hours' (tag proportions) or 'count' (county proportions). "
                             "Auto-detected from catalog source_type if not specified.")
    parser.add_argument("--exclude", default=None,
                        help="CSV of previously selected samples to exclude (for incremental runs)")
    args = parser.parse_args()

    cfg = load_config(resolve_config_path(args))
    catalog_path = Path(cfg.paths.manifests_dir) / "catalog.csv"
    selected_path = Path(cfg.paths.manifests_dir) / "selected.csv"

    print("=" * 60)
    print("Stratified sample selection")
    print("=" * 60)
    print()

    # Load catalog
    catalog = []
    with open(catalog_path) as f:
        for r in csv.DictReader(f):
            r["duration"] = float(r["duration"])
            r["emergency"] = r["emergency"].lower() == "true"
            catalog.append(r)

    print(f"Loaded {len(catalog)} candidates from {catalog_path}")
    print(f"Total duration: {sum(r['duration'] for r in catalog)/3600:.1f} hours")
    print()

    # Auto-detect mode
    mode = args.mode
    if mode is None:
        source_types = set(r["source_type"] for r in catalog)
        mode = "hours" if "api" in source_types else "count"
    print(f"Selection mode: {mode}")

    # Load exclusions
    exclude_ids = set()
    if args.exclude and Path(args.exclude).exists():
        with open(args.exclude) as f:
            for r in csv.DictReader(f):
                exclude_ids.add(r.get("sample_id", ""))
        print(f"Excluding {len(exclude_ids)} previously selected samples")

    # Filter
    sel_cfg = cfg.selection
    catalog = [r for r in catalog
                if sel_cfg.duration_min <= r["duration"] <= sel_cfg.duration_max
                and r["sample_id"] not in exclude_ids]
    print(f"After filtering: {len(catalog)} candidates")

    # Select
    if mode == "hours":
        selected = select_by_hours(catalog, cfg)
    else:
        selected = select_by_count(catalog, cfg, exclude_ids)

    print_summary(selected)

    # Write
    selected_path.parent.mkdir(parents=True, exist_ok=True)
    with open(selected_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
        writer.writeheader()
        for row in sorted(selected, key=lambda r: r["sample_id"]):
            writer.writerow(row)

    print(f"\nSelection written to {selected_path}")

    # Estimate labeling cost
    total_dur = sum(r["duration"] for r in selected)
    cost = total_dur / 3600 * 0.28
    print(f"Estimated Scribe labeling cost: ${cost:.2f}")


if __name__ == "__main__":
    main()
