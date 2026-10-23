"""
Precompute the shapefile-derived priors used by the rule-based (non-VLM)
baseline: per-unit polygon area and the administrative adjacency graph.

These come from the same official MOI township shapefile the pipeline already
uses for the township->county hierarchy, so the rule-based baseline has access
to exactly the same external knowledge the VLM stage does -- the comparison
isolates the VLM's *reasoning*, not its access to a gazetteer.

Area  : shoelace over each polygon ring (outer rings positive, holes negative),
        summed per administrative unit, in the shapefile's projected units.
Adjacency: two units are neighbours if their boundaries share at least two
        coordinates (rounded to ADJ_TOL units). MOI boundaries are topologically
        clean, so shared vertices are exact; this avoids needing shapely.

Writes shapefile_priors.json:
  {"township_area": {...}, "county_area": {...},
   "township_adjacency": {t: [...]}, "county_adjacency": {c: [...]},
   "county_to_townships": {c: [...]}}

Run:
  python shapefile_priors.py
"""

import os
import json
import argparse
from collections import defaultdict

import shapefile  # pyshp

TOWNSHIP_SHP = "/home/railohail/GIS_GEN/datasets/shapefile/township/TOWN_MOI_1140318.shp"
# The MOI file is geographic (TWD97 degrees), so vertex matching must round in
# decimal degrees: 6 dp is ~0.1 m, tight enough to avoid fusing distinct
# boundaries and loose enough to absorb float round-tripping.
ADJ_TOL = 6
# 368 township records carry only 357 distinct names (大安區/中山區/東區/... recur
# across counties), so areas and adjacency are keyed by "county|township" and a
# by-name view is exposed separately for callers that only have a name.
QUAL = "{}|{}".format


def ring_area(pts):
    """Signed shoelace area of a closed ring."""
    a = 0.0
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def main():
    ap = argparse.ArgumentParser(description="Shapefile area + adjacency priors")
    ap.add_argument("--shp", default=TOWNSHIP_SHP)
    ap.add_argument("--out_json", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "shapefile_priors.json"))
    args = ap.parse_args()

    sf = shapefile.Reader(args.shp)
    fields = [f[0] for f in sf.fields[1:]]
    print(f"[setup] {len(sf)} records; fields: {fields}")

    def pick(*names):
        for n in names:
            if n in fields:
                return fields.index(n)
        return None

    it = pick("TOWNNAME", "TOWN_NAME", "T_Name")
    ic = pick("COUNTYNAME", "COUNTY_NAME", "C_Name")
    if it is None or ic is None:
        raise SystemExit(f"could not locate name fields in {fields}")

    t_area = defaultdict(float)
    c_area = defaultdict(float)
    c2t = defaultdict(set)
    pt_owner_t = defaultdict(set)
    pt_owner_c = defaultdict(set)

    for rec, shp in zip(sf.records(), sf.shapes()):
        tname, cname = rec[it], rec[ic]
        qual = QUAL(cname, tname)
        c2t[cname].add(tname)
        parts = list(shp.parts) + [len(shp.points)]
        total = 0.0
        for k in range(len(parts) - 1):
            ring = shp.points[parts[k]:parts[k + 1]]
            if len(ring) < 4:
                continue
            if ring[0] != ring[-1]:
                ring = ring + [ring[0]]
            total += ring_area(ring)
            for x, y in ring:
                key = (round(x, ADJ_TOL), round(y, ADJ_TOL))
                pt_owner_t[key].add(qual)
                pt_owner_c[key].add(cname)
        t_area[qual] += abs(total)
        c_area[cname] += abs(total)

    def adjacency(pt_owner):
        shared = defaultdict(int)
        for owners in pt_owner.values():
            if len(owners) < 2:
                continue
            o = sorted(owners)
            for i in range(len(o)):
                for j in range(i + 1, len(o)):
                    shared[(o[i], o[j])] += 1
        adj = defaultdict(set)
        for (a, b), n in shared.items():
            if n >= 2:  # a shared edge, not a single touching corner
                adj[a].add(b)
                adj[b].add(a)
        return {k: sorted(v) for k, v in adj.items()}

    t_adj = adjacency(pt_owner_t)
    c_adj = adjacency(pt_owner_c)

    # By-name views for callers that hold only a township name. For the 8
    # ambiguous names the area is the median over the units sharing the name and
    # the neighbour set is their union; both are flagged so the baseline can
    # widen its tolerance on those units rather than trusting a wrong prior.
    by_name_area, by_name_adj = defaultdict(list), defaultdict(set)
    for qual, a in t_area.items():
        by_name_area[qual.split("|", 1)[1]].append(a)
    for qual, nbrs in t_adj.items():
        name = qual.split("|", 1)[1]
        by_name_adj[name] |= {n.split("|", 1)[1] for n in nbrs}
    ambiguous = sorted(n for n, v in by_name_area.items() if len(v) > 1)

    out = {
        "township_area_qualified": dict(t_area),
        "township_area_by_name": {n: float(sorted(v)[len(v) // 2])
                                  for n, v in by_name_area.items()},
        "township_name_ambiguous": ambiguous,
        "county_area": dict(c_area),
        "township_adjacency_qualified": t_adj,
        "township_adjacency_by_name": {n: sorted(v) for n, v in by_name_adj.items()},
        "county_adjacency": c_adj,
        "county_to_townships": {k: sorted(v) for k, v in c2t.items()},
        "source_shapefile": args.shp,
        "units": "square degrees (TWD97 geographic); used only as ratios",
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    deg_t = [len(v) for v in t_adj.values()]
    deg_c = [len(v) for v in c_adj.values()]
    print(f"  township units: {len(t_area)} ({len(by_name_area)} distinct names, "
          f"{len(ambiguous)} ambiguous)   counties: {len(c_area)}")
    print(f"  township adjacency: {len(t_adj)} units, mean degree "
          f"{sum(deg_t)/max(1,len(deg_t)):.1f}")
    print(f"  county adjacency  : {len(c_adj)} units, mean degree "
          f"{sum(deg_c)/max(1,len(deg_c)):.1f}")
    big = max(c_area, key=c_area.get)
    small = min(c_area, key=c_area.get)
    print(f"  largest county: {big} ({c_area[big]:.3g})   "
          f"smallest: {small} ({c_area[small]:.3g})")
    print(f"\n-> {args.out_json}")


if __name__ == "__main__":
    main()
