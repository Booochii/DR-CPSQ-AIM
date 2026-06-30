from pathlib import Path
from math import dist


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "lung_boundary_shrink" / "supplement_package"


def load_points(path):
    points = []
    with Path(path).open() as f:
        for line in f:
            if not line.strip() or line.startswith("%"):
                continue
            vals = [float(x) for x in line.replace(",", " ").split()[:3]]
            points.append(tuple(vals))
    return points


def write_coord(path, points):
    with Path(path).open("w", encoding="ascii") as f:
        for p in points:
            f.write(f"{p[0]:.6f}\t{p[1]:.6f}\t{p[2]:.6f}\n")


def write_single_param(path, points):
    with Path(path).open("w", encoding="ascii") as f:
        for name, idx in [("x0", 0), ("y0", 1), ("z0", 2)]:
            f.write(f'{name} "' + " ".join(f"{p[idx]:.6g}" for p in points) + '"\n')


def write_dual_param(path, pairs):
    names = [("x0", 0, 0), ("y0", 0, 1), ("z0", 0, 2), ("x1", 1, 0), ("y1", 1, 1), ("z1", 1, 2)]
    with Path(path).open("w", encoding="ascii") as f:
        for name, point_idx, coord_idx in names:
            f.write(
                f'{name} "'
                + " ".join(f"{pair[point_idx][coord_idx]:.6g}" for pair in pairs)
                + '"\n'
            )


def nearest(point, points):
    return min(points, key=lambda q: dist(point, q))


def farthest_from_existing(candidates, existing, count, min_sep=2.2):
    selected = []
    for point in sorted(candidates, key=lambda p: min(dist(p, q) for q in existing), reverse=True):
        if all(dist(point, q) >= min_sep for q in selected):
            selected.append(point)
        if len(selected) >= count:
            break
    return selected


def make_bridge_points(boundary, interior, count=24):
    candidates = []
    for b in boundary:
        i = nearest(b, interior)
        candidates.append(tuple((b[k] + i[k]) / 2.0 for k in range(3)))
    return farthest_from_existing(candidates, interior + boundary, count=count, min_sep=1.8)


def pick_extremes(points, count=16):
    center = tuple(sum(p[i] for p in points) / len(points) for i in range(3))
    seeds = []
    for axis in range(3):
        seeds.append(min(points, key=lambda p: p[axis]))
        seeds.append(max(points, key=lambda p: p[axis]))
    ranked = sorted(points, key=lambda p: dist(p, center), reverse=True)
    for point in ranked:
        if all(dist(point, q) > 2.0 for q in seeds):
            seeds.append(point)
        if len(seeds) >= count:
            break
    return seeds[:count]


def make_dual_pairs(boundary, interior, bridge):
    left_boundary = sorted([p for p in boundary if p[0] < 0], key=lambda p: (p[2], p[1]))
    right_boundary = sorted([p for p in boundary if p[0] >= 0], key=lambda p: (p[2], p[1]))
    left_interior = sorted([p for p in interior if p[0] < 0], key=lambda p: (p[2], p[1]))
    right_interior = sorted([p for p in interior if p[0] >= 0], key=lambda p: (p[2], p[1]))
    left_bridge = sorted([p for p in bridge if p[0] < 0], key=lambda p: (p[2], p[1]))
    right_bridge = sorted([p for p in bridge if p[0] >= 0], key=lambda p: (p[2], p[1]))

    same_side = []
    for b_list, i_list in [(left_boundary, left_interior + left_bridge), (right_boundary, right_interior + right_bridge)]:
        if not b_list or not i_list:
            continue
        for idx in [0, len(b_list) // 4, len(b_list) // 2, 3 * len(b_list) // 4, len(b_list) - 1]:
            b = b_list[idx]
            i = max(i_list, key=lambda p: dist(p, b))
            same_side.append((b, i))

    cross_side = []
    n = min(len(left_boundary), len(right_boundary), 12)
    for k in range(n):
        lb = left_boundary[int(k * (len(left_boundary) - 1) / max(n - 1, 1))]
        rb = right_boundary[int((n - 1 - k) * (len(right_boundary) - 1) / max(n - 1, 1))]
        cross_side.append((lb, rb))

    high_low = []
    low = sorted(boundary, key=lambda p: p[2])[:8]
    high = sorted(boundary, key=lambda p: p[2], reverse=True)[:8]
    for a, b in zip(low, reversed(high)):
        if dist(a, b) > 5.0:
            high_low.append((a, b))

    all_pairs = []
    for pair in same_side + cross_side + high_low:
        key = tuple(round(v, 4) for p in pair for v in p)
        rev = tuple(round(v, 4) for p in reversed(pair) for v in p)
        existing = {tuple(round(v, 4) for p in q for v in p) for q in all_pairs}
        if key not in existing and rev not in existing:
            all_pairs.append(pair)
    return same_side, cross_side, high_low, all_pairs[:36]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    boundary = load_points(ROOT / "outputs_v2" / "lung_boundary_shrink" / "boundary_shrink2cm_selected_48_coord.txt")
    interior = load_points(ROOT / "lung_candidates_4cm_inlung.txt")
    bridge = make_bridge_points(boundary, interior, count=24)
    extra_single = boundary + bridge
    same_side, cross_side, high_low, dual_all = make_dual_pairs(boundary, interior, bridge)

    write_coord(OUT / "supplement_single_boundary48_coord.txt", boundary)
    write_single_param(OUT / "supplement_single_boundary48_parametric_sweep.txt", boundary)
    write_coord(OUT / "supplement_single_bridge24_coord.txt", bridge)
    write_single_param(OUT / "supplement_single_bridge24_parametric_sweep.txt", bridge)
    write_coord(OUT / "supplement_single_boundary48_bridge24_coord.txt", extra_single)
    write_single_param(OUT / "supplement_single_boundary48_bridge24_parametric_sweep.txt", extra_single)

    for name, pairs in [
        ("same_side", same_side),
        ("cross_side", cross_side),
        ("high_low", high_low),
        ("combined", dual_all),
    ]:
        write_dual_param(OUT / f"supplement_dual_{name}_parametric_sweep.txt", pairs)
        flat = []
        for p0, p1 in pairs:
            flat.extend([p0, p1])
        write_coord(OUT / f"supplement_dual_{name}_unique_coord.txt", sorted(set(flat)))

    summary = [
        f"boundary_single: {len(boundary)}",
        f"bridge_single: {len(bridge)}",
        f"single_combined: {len(extra_single)}",
        f"dual_same_side_pairs: {len(same_side)}",
        f"dual_cross_side_pairs: {len(cross_side)}",
        f"dual_high_low_pairs: {len(high_low)}",
        f"dual_combined_pairs: {len(dual_all)}",
    ]
    (OUT / "supplement_summary.txt").write_text("\n".join(summary) + "\n", encoding="ascii")
    print("\n".join(summary))
    print(f"output_dir: {OUT}")


if __name__ == "__main__":
    main()
