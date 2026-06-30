from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs_v2" / "lung_boundary_shrink"


def write_parametric(path, points):
    with path.open("w", encoding="ascii") as f:
        for name, col in [("x0", points[:, 0]), ("y0", points[:, 1]), ("z0", points[:, 2])]:
            values = " ".join(f"{v:.6g}" for v in col)
            f.write(f'{name} "{values}"\n')


def farthest_boundary_sample(candidates, train_points, max_points=48):
    dist_to_train = np.sqrt(((candidates[:, None, :] - train_points[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    filtered = candidates[dist_to_train >= 2.0]
    if len(filtered) < 80:
        filtered = candidates[dist_to_train >= 1.2]
    if len(filtered) < max_points:
        filtered = candidates

    center = filtered.mean(axis=0)
    selected_indices = []

    for axis in range(3):
        for idx in [int(np.argmin(filtered[:, axis])), int(np.argmax(filtered[:, axis]))]:
            if idx not in selected_indices:
                selected_indices.append(idx)

    for sign in [-1, 1]:
        side = np.where(np.sign(filtered[:, 0] - center[0]) == sign)[0]
        if len(side):
            idx = int(side[np.argmax(np.linalg.norm(filtered[side] - center, axis=1))])
            if idx not in selected_indices:
                selected_indices.append(idx)

    min_spacing = 2.8
    while len(selected_indices) < max_points and len(selected_indices) < len(filtered):
        selected = filtered[selected_indices]
        dist_to_selected = np.sqrt(((filtered[:, None, :] - selected[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        dist_to_train = np.sqrt(((filtered[:, None, :] - train_points[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        outward = np.linalg.norm(filtered - center, axis=1)
        score = dist_to_selected + 0.35 * dist_to_train + 0.2 * outward
        score[selected_indices] = -1
        idx = int(np.argmax(score))
        if dist_to_selected[idx] < min_spacing and len(selected_indices) >= 24:
            min_spacing *= 0.92
        selected_indices.append(idx)

    return filtered[selected_indices], filtered


def main():
    candidates = np.loadtxt(OUT / "minus_dom4_allfreq_coord.txt")
    train_points = np.loadtxt(ROOT / "lung_candidates_4cm_inlung.txt")
    selected, filtered = farthest_boundary_sample(candidates, train_points, max_points=48)

    print(f"valid candidates: {len(candidates)}")
    print(f"after distance filter: {len(filtered)}")

    for count in [24, 32, 40, 48]:
        points = selected[:count]
        points = points[np.lexsort((points[:, 1], points[:, 2], points[:, 0]))]
        coord_path = OUT / f"boundary_shrink2cm_selected_{count}_coord.txt"
        param_path = OUT / f"boundary_shrink2cm_selected_{count}_parametric_sweep.txt"
        np.savetxt(coord_path, points, fmt="%.6f", delimiter="\t")
        write_parametric(param_path, points)

        pairwise = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
        pairwise[pairwise == 0] = np.inf
        dist_to_train = np.sqrt(((points[:, None, :] - train_points[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        print(
            f"{count}: bounds X({points[:,0].min():.3f},{points[:,0].max():.3f}) "
            f"Y({points[:,1].min():.3f},{points[:,1].max():.3f}) "
            f"Z({points[:,2].min():.3f},{points[:,2].max():.3f}); "
            f"min_pair={pairwise.min():.3f}; "
            f"mean_dist_to_4cm={dist_to_train.mean():.3f}; min_dist_to_4cm={dist_to_train.min():.3f}"
        )
        print(f"  coord: {coord_path}")
        print(f"  param: {param_path}")


if __name__ == "__main__":
    main()
