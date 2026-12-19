"""Cross-check saved results at 500 m with a longitude sweep on Italian data."""
import argparse
from pathlib import Path
import numpy as np
from pyproj import Geod
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from examples.benchmark_distances.run import pharmacies, population


def reference(points, grid):
    geod = Geod(ellps="WGS84")
    x, y = points.to_numpy().T
    if grid is None:
        lon, lat = x, y
    else:
        lon, lat = grid.Lon.to_numpy(), grid.Lat.to_numpy()
    # A generous 0.02 degrees in each direction covers 500 m across Italy.
    assert (np.abs(y) < 50).all() and (np.abs(x) < 30).all()
    order = np.argsort(lon)
    sorted_lon = lon[order]
    edges = []
    counts = []
    for k, (a, b) in enumerate(zip(x, y)):
        lo, hi = np.searchsorted(sorted_lon, [a - .02, a + .02])
        indices = order[lo:hi]
        indices = indices[np.abs(lat[indices] - b) <= .02]
        d = geod.inv(np.full(len(indices), a), np.full(len(indices), b),
                     lon[indices], lat[indices])[2]
        hits = indices[d <= 500.000001]
        if grid is None:
            edges.extend((k, j) for j in hits)
        else:
            counts.append(np.rint(grid.Population.to_numpy()[hits]*10).astype("int64").sum() // 10)
    if grid is not None:
        return np.array(counts)
    graph = csr_matrix((np.ones(len(edges)), np.array(edges).T), shape=(len(x), len(x)))
    return connected_components(graph, directed=False)[1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pharmacies", type=Path)
    p.add_argument("parts", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    data = pharmacies(args.pharmacies)
    for case in ("groups", "regional", "national"):
        pts = data
        if case == "regional":
            pts = data[data.lon.between(10.7,11.5) & data.lat.between(43.6,44.05)]
        elif case == "national":
            pts = data.iloc[np.linspace(0,len(data)-1,32,dtype=int)]
        expected = reference(pts, None if case == "groups" else population(args.parts, case == "regional"))
        for path in sorted(args.results.glob(f"*-{case}-*.npy")):
            actual = np.load(path)
            if case == "groups":
                # Label numbers are arbitrary. Compare memberships.
                def memberships(labels):
                    groups = {}
                    for i, label in enumerate(labels):
                        groups.setdefault(label, []).append(i)
                    return set(map(tuple, groups.values()))
                common = memberships(actual) & memberships(expected)
                count = len(expected) - sum(map(len, common))
            else:
                count = int((actual != expected).sum())
            print(path.name, count)
            if path.name.startswith("new-"):
                assert count == 0
