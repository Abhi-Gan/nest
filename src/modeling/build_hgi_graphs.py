"""Build HGI state graphs from the Overture POI cache and census tract polygons."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy import sparse
from scipy.spatial import Delaunay, QhullError
import shapely

ROOT = Path(__file__).resolve().parents[2]

# Huang et al. (2023), §3.3, Eq. (2). Apply the cross-tract factor before rescaling.
POI_DISTANCE_EXPONENT = 1.5
CROSS_TRACT_EDGE_FACTOR = 0.4

# Huang et al. (2023), §3.7. Both cosine-similarity bounds are exclusive.
HARD_NEGATIVE_SIMILARITY_RANGE = (0.6, 0.8)


def normalized_graph(edges, weights, size):
    """GCN adjacency with self loops and symmetric degree normalization."""
    weights = weights.astype(np.float32, copy=False)
    rows, cols = edges.T
    graph = sparse.coo_matrix(
        (np.tile(weights, 2), (np.r_[rows, cols], np.r_[cols, rows])),
        shape=(size, size),
    ).tocsr()
    graph.setdiag(1.0)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel() ** -0.5
    return graph.multiply(degree[:, None]).multiply(degree[None, :]).tocsr()


def poi_edges(xy, regions):
    """Delaunay edges. Co-located listings share a site in the triangulation."""
    sites, first, site = np.unique(xy, axis=0, return_index=True, return_inverse=True)
    if len(sites) > 2:
        try:
            triangles = Delaunay(sites).simplices
            pairs = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [0, 2]]])
            pairs.sort(axis=1)
            pairs = np.unique(pairs, axis=0)
        except QhullError:
            # Collinear sites: np.unique orders them along their line.
            pairs = np.column_stack([np.arange(len(sites) - 1), np.arange(1, len(sites))])
    else:
        pairs = np.column_stack([np.arange(max(len(sites) - 1, 0)),
                                 np.arange(1, len(sites))])
    representatives = first[site]
    duplicates = np.flatnonzero(representatives != np.arange(len(xy)))
    edges = np.concatenate([first[pairs],
                            np.column_stack([duplicates, representatives[duplicates]])])
    distance = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
    span = np.linalg.norm(np.ptp(xy, axis=0))
    weights = np.log1p(span ** POI_DISTANCE_EXPONENT) - np.log1p(distance ** POI_DISTANCE_EXPONENT)
    same = (regions[edges[:, 0]] == regions[edges[:, 1]]) & (regions[edges[:, 0]] >= 0)
    weights *= np.where(same, 1.0, CROSS_TRACT_EDGE_FACTOR)
    if len(weights):
        low, high = weights.min(), weights.max()
        weights = (weights - low) / (high - low) if high > low else np.ones_like(weights)
    return edges, weights


def hard_negatives(region, category, n_home, n_categories):
    """Save only qualifying tract IDs, using cosine similarity on category frequencies."""
    local = (region >= 0) & (region < n_home)
    counts = np.zeros((n_home, n_categories), dtype=np.float32)
    np.add.at(counts, (region[local], category[local]), 1)
    norms = np.linalg.norm(counts, axis=1, keepdims=True)
    profiles = counts / np.maximum(norms, 1)
    low, high = HARD_NEGATIVE_SIMILARITY_RANGE
    pools, sizes = [], []
    for start in range(0, n_home, 256):
        scores = profiles[start:start + 256] @ profiles.T
        row, col = np.where((scores > low) & (scores < high))
        pools.append(col.astype(np.int32))
        sizes.extend(np.bincount(row, minlength=len(scores)))
    return np.r_[0, np.cumsum(sizes, dtype=np.int64)], np.concatenate(pools)


def home_and_context(polygons, neighbors, state):
    home = np.flatnonzero(polygons.GEOID.str[:2].to_numpy() == state)
    adjacent = np.unique(np.concatenate([neighbors[i] for i in home]))
    return home, np.setdiff1d(adjacent, home)


def save_graph(path, state, xy, categories, category_count, assigned, polygons, geometry,
               region_graph, neighbors, halo_m, semantic=None):
    """categories is always a basic_category-or-taxonomy.primary index, used for
    hard_negatives()'s tract-similarity profiles regardless of mode -- that is a
    structural part of HGI's training objective (Huang et al. 2023, §3.7), not a node
    feature, so it stays unchanged between HGI and HGI'. semantic, when given (HGI'
    mode), is the per-POI frozen name+taxonomy embedding (build_poi_semantic_features.py)
    written as each node's actual input feature instead of categories itself."""
    home, context = home_and_context(polygons, neighbors, state)
    tracts = np.r_[home, context]
    tract_index = np.full(len(polygons), -1, dtype=np.int32)
    tract_index[tracts] = np.arange(len(tracts))
    local_region = np.full(len(assigned), -1, dtype=np.int32)
    inside = assigned >= 0
    local_region[inside] = tract_index[assigned[inside]]

    # Filter by a padded polygon footprint before triangulating. The halo is
    # approximate for long Delaunay edges, especially in sparse areas.
    footprint = shapely.buffer(shapely.union_all(geometry[tracts]), halo_m)
    west, south, east, north = shapely.bounds(footprint)
    in_box = np.flatnonzero((xy[:, 0] >= west) & (xy[:, 0] <= east)
                            & (xy[:, 1] >= south) & (xy[:, 1] <= north))
    shapely.prepare(footprint)
    selected = in_box[shapely.intersects_xy(footprint, xy[in_box, 0], xy[in_box, 1])]
    selected = np.union1d(selected, np.flatnonzero(local_region >= 0))
    if not len(selected):
        raise ValueError(f"State {state} has no POIs in its padded extent")
    edges, weights = poi_edges(xy[selected], assigned[selected])
    poi_graph = normalized_graph(edges, weights, len(selected))
    pooled = local_region[selected] >= 0
    # Keep pooled nodes and their direct POI neighbors. Normalize before slicing
    # so the retained messages use their original degrees in the padded graph.
    needed = np.unique(np.r_[np.flatnonzero(pooled), poi_graph[pooled].indices])
    selected = selected[needed]
    region = local_region[selected]
    category = categories[selected]
    poi_graph = poi_graph[needed][:, needed]
    tract_graph = region_graph[tracts][:, tracts]
    pool_nodes = np.flatnonzero(region >= 0)
    pool_nodes = pool_nodes[np.argsort(region[pool_nodes], kind="stable")]
    core_counts = np.bincount(region[pool_nodes], minlength=len(tracts))[:len(home)]
    if np.count_nonzero(core_counts) < 2:
        raise ValueError(f"State {state} needs at least two home tracts with POIs")
    area = shapely.area(geometry[home])
    starts, candidates = hard_negatives(region, category, len(home), category_count)
    arrays = dict(geoid=polygons.GEOID.iloc[home].to_numpy(dtype=str),
                  region=region, area=(area / area.sum()).astype(np.float32),
                  pool_nodes=pool_nodes.astype(np.int32), core_counts=core_counts,
                  candidate_starts=starts, candidates=candidates)
    if semantic is None:
        arrays["category"] = category
    else:
        arrays["semantic"] = semantic[selected]
    for name, graph in (("poi", poi_graph), ("tract", tract_graph)):
        graph.sort_indices()
        arrays.update({f"{name}_indptr": graph.indptr, f"{name}_indices": graph.indices,
                       f"{name}_weight": graph.data})
    np.savez(path, **arrays)
    print(f"{state}: {len(home):,} tracts + {len(context):,} neighbors, "
          f"{len(category):,} POIs, {len(candidates):,} hard negative candidates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--places", type=Path,
                        default=ROOT / "data/raw/overture_poi/places_conus.parquet")
    parser.add_argument("--polygons", type=Path,
                        default=ROOT / "data/raw/ref/cb_2024_us_tract_500k.zip")
    parser.add_argument("--tracts", type=Path,
                        default=ROOT / "data/processed/ACS/acs_tracts_filtered.parquet")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--states", help="Comma-separated state FIPS for a pilot")
    parser.add_argument("--halo-km", type=float, default=25)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--semantic-features", type=Path, default=None,
                        help="HGI' mode: build_poi_semantic_features.py's lookup table "
                             "(poi_semantic_features.npz). When given, --places must be "
                             "the extended raw cache (name/brand/taxonomy.primary "
                             "columns, e.g. places_conus_semantic.parquet, not the "
                             "basic_category-only places_conus.parquet) and each state's "
                             "graph stores a continuous 'semantic' feature per POI "
                             "instead of a 'category' index. taxonomy.primary stands in "
                             "for basic_category for hard-negative bookkeeping only "
                             "(unchanged training objective, not a node feature).")
    args = parser.parse_args()
    if args.workers < 1 or args.halo_km <= 0:
        parser.error("--workers and --halo-km must be positive")
    semantic_mode = args.semantic_features is not None
    category_col = "taxonomy" if semantic_mode else "category"
    tracts = pd.read_parquet(args.tracts, columns=["GEOID"])
    ids = pd.Index(tracts.GEOID.astype(str).str.zfill(11))
    if ids.has_duplicates:
        parser.error("Tract GEOIDs must be unique")
    states = sorted(ids.str[:2].unique())
    chosen = sorted({s.strip().zfill(2) for s in args.states.split(",")}) if args.states else states
    if not set(chosen) <= set(states):
        parser.error("--states contains a FIPS code absent from --tracts")
    if args.out_dir.exists():
        parser.error("--out-dir already exists; use a new directory for this graph build")

    polygons = gpd.read_file(args.polygons, columns=["GEOID"])
    polygons["GEOID"] = polygons.GEOID.astype(str).str.zfill(11)
    polygons = polygons.set_index("GEOID").reindex(ids).rename_axis("GEOID").reset_index()
    if polygons.geometry.isna().any() or polygons.geometry.is_empty.any():
        parser.error("Tract polygons are missing for one or more requested GEOIDs")
    polygons = polygons.to_crs(5070)
    geometry = shapely.make_valid(polygons.geometry.to_numpy())
    tree = shapely.STRtree(geometry)
    left, right = tree.query(geometry, predicate="touches")
    take = left < right
    left, right = left[take], right[take]
    border = shapely.relate_pattern(geometry[left], geometry[right], "F***1****")
    edges = np.column_stack([left[border], right[border]])
    tract_graph = normalized_graph(edges, np.ones(len(edges)), len(geometry))
    neighbors = [tract_graph.indices[tract_graph.indptr[i]:tract_graph.indptr[i + 1]]
                 for i in range(len(geometry))]

    filters = None
    category_names = None
    if chosen != states:
        # Keep category IDs consistent with a full build for subset pilots.
        category_names = sorted(pd.read_parquet(args.places, columns=[category_col])
                                [category_col].dropna().unique().tolist())
        inverse = Transformer.from_crs(5070, 4326, always_xy=True)
        filters = []
        halo = args.halo_km * 1_000
        for state in chosen:
            home, context = home_and_context(polygons, neighbors, state)
            x0, y0, x1, y1 = shapely.total_bounds(geometry[np.r_[home, context]])
            west, south, east, north = inverse.transform_bounds(x0 - halo, y0 - halo,
                                                                 x1 + halo, y1 + halo)
            filters.append([("lon", ">=", west), ("lat", ">=", south),
                            ("lon", "<=", east), ("lat", "<=", north)])
    read_cols = ["lon", "lat", "name", "brand", "taxonomy"] if semantic_mode else ["lon", "lat", "category"]
    places = pd.read_parquet(args.places, columns=read_cols, filters=filters)
    # brand is legitimately null for ~91% of places (chains only) -- don't drop those rows.
    places = places.dropna(subset=[c for c in read_cols if c != "brand"])
    values = pd.Categorical(places[category_col], categories=category_names)
    category_names = values.categories.tolist()
    transform = Transformer.from_crs(4326, 5070, always_xy=True)
    xy = np.column_stack(transform.transform(places.lon.to_numpy(), places.lat.to_numpy()))

    semantic_vectors = None
    semantic_dim = None
    semantic_temp_path = None
    if semantic_mode:
        from build_poi_semantic_features import build_text  # lazy: keeps this script's
        # normal (non-semantic) path free of any extra import surface.
        text = build_text(places)
        # Free the (up to ~19.9M-row) name/brand/taxonomy columns now -- nothing past
        # this point needs `places` itself, only `text` (computed above) and `xy`
        # (already computed before this block) -- rather than holding them alive
        # through the lookup below too.
        del places

        # A plain Index.get_indexer, not a DataFrame .merge: a merge materializes a
        # second ~len(text)-row frame just to look up 128 floats per place, which at
        # full CONUS scale (not just a pilot's bbox-filtered subset) crashed a 16 GiB
        # EC2 instance for real -- get_indexer returns only a small int64 array.
        lookup = np.load(args.semantic_features, allow_pickle=True)  # text is dtype=object
        position = pd.Index(lookup["text"]).get_indexer(text)
        missing = position < 0
        if missing.any():
            parser.error(f"{int(missing.sum()):,} places have text not present in "
                         "--semantic-features; rebuild it from the same --places file")

        # Disk-backed, filled in chunks: lookup["vector"][position] in one shot
        # allocates a new len(text) x semantic_dim array (~10 GiB at full CONUS
        # scale, 128-d) on top of everything else already resident -- the other half
        # of the same crash. save_graph()'s semantic[selected] later only ever reads
        # small per-state slices, so a memmap is as cheap to use as an in-RAM array.
        semantic_dim = lookup["vector"].shape[1]
        semantic_temp_path = args.out_dir.parent / f".{args.out_dir.name}-semantic.tmp.npy"
        semantic_vectors = np.lib.format.open_memmap(semantic_temp_path, mode="w+",
                                                      dtype=np.float32,
                                                      shape=(len(position), semantic_dim))
        chunk = 1_000_000
        for start in range(0, len(position), chunk):
            stop = min(start + chunk, len(position))
            semantic_vectors[start:stop] = lookup["vector"][position[start:stop]]
        semantic_vectors.flush()
    else:
        del places
    if not len(xy) or not np.isfinite(xy).all():
        parser.error("POI input must contain finite coordinates")
    assigned = np.full(len(xy), -1, dtype=np.int32)
    for start in range(0, len(xy), 250_000):
        part = xy[start:start + 250_000]
        point, tract = tree.query(shapely.points(part), predicate="covered_by")
        # A point on a shared line is assigned deterministically by input order.
        match = np.full(len(part), len(geometry), dtype=np.int32)
        np.minimum.at(match, point, tract)
        assigned[start:start + len(part)] = np.where(match < len(geometry), match, -1)
    print(f"Assigned {(assigned >= 0).sum():,} of {len(xy):,} POIs to filtered tracts", flush=True)
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hgi-graphs-", dir=args.out_dir.parent) as folder:
        staging = Path(folder) / "graphs"
        staging.mkdir()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(save_graph, staging / f"{state}.npz", state, xy, values.codes,
                                 len(category_names), assigned, polygons, geometry, tract_graph,
                                 neighbors, args.halo_km * 1_000, semantic_vectors)
                     for state in chosen]
            for task in tasks:
                task.result()
        if semantic_temp_path is not None:  # every save_graph() call is done reading it
            del semantic_vectors
            semantic_temp_path.unlink()
        manifest = dict(states=chosen, categories=category_names, halo_km=args.halo_km,
                        places=str(args.places.resolve()), polygons=str(args.polygons.resolve()),
                        tracts=str(args.tracts.resolve()),
                        category_field=category_col,
                        semantic_features=(str(args.semantic_features.resolve())
                                          if semantic_mode else None),
                        semantic_dim=semantic_dim)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(args.out_dir)


if __name__ == "__main__":
    main()
