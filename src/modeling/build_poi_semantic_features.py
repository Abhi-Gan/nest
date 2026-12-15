#!/usr/bin/env python3
"""
build_poi_semantic_features.py -- a per-POI semantic feature lookup table, for HGI'
(the semantic-POI companion to HGI; see docs/design-decisions.md and the plan this
implements). Each unique (name, brand, taxonomy) string gets one frozen sentence
embedding, PCA'd down to --semantic-dim, so build_hgi_graphs.py's semantic variant can
attach a continuous feature to each POI node instead of a bare category index.

Pulled straight off Overture's public S3 bucket via DuckDB, same approach as
build_poi_cache.py, but with three extra columns (names.primary, brand.names.primary,
taxonomy.primary) that script never needed. Writes its own raw cache
(places_conus_semantic.parquet by default) rather than reusing build_poi_cache.py's
places_conus.parquet, which only has lon/lat/basic_category -- this script, and HGI'
built from it, are fully independent of the POI-distance feature cache and the original
(basic_category) HGI; neither is modified by this script or anything downstream of it.

Per-POI text: a natural-language clause, not a bracket tag, e.g.
"Tiya, an indian restaurant" rather than "Tiya (indian restaurant)" -- confirmed in
src/notebooks/poi_semantic_exploration.ipynb (Step 7) to give a higher same-category
nearest-neighbor rate than the bracket-tag form (96.5% vs. 95.8% on the SF sample used
there), consistent with CLIP's "a photo of a {label}" prompt-engineering precedent
(Radford et al. 2021): wrapping a bare label in natural phrasing better matches a
sentence encoder's own fine-tuning distribution than a bracketed tag does. Brand is
folded in parenthetically only when present and not already implied by the name (most
brand values are chains whose brand equals their name; brand.names.primary is ~91% null
overall, so this mostly never fires).

Embedding model: paraphrase-multilingual-MiniLM-L12-v2 (384-d), not the English-only
all-MiniLM-L6-v2 -- confirmed in the same notebook step that cross-lingual pairs
("Iglesia de Dios" <-> "Church of God": 0.786; "Templo Budista" <-> "Buddhist Temple":
0.872) score far closer than cross-category pairs (0.16-0.33), which matters concretely
here: non-English POI names (a Spanish-language congregation, a Russian-named church)
carry exactly the demographic signal this whole effort is chasing, and an English-only
encoder has no guarantee of aligning them with their English equivalents. Frozen: no
gradient ever flows into the encoder. Dedupe before embedding -- most POIs nationally
share a string with many others (chains, generic names) -- then PCA once on the full
deduped set, never touching ACS labels (same label-free discipline as every other
HGI/POI-distance feature).

Usage:
    # quick test: a small bbox, written to poi_semantic_features_dryrun/
    python build_poi_semantic_features.py --bbox=-122.52,37.70,-122.35,37.83 --dry-run

    # full build (one national pull, cached locally; then embed + PCA)
    python build_poi_semantic_features.py

    # then build_hgi_graphs.py's semantic variant joins each POI row's text against
    # this script's output lookup table (text -> reduced vector).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_ridge_baseline import git_commit, parse_list  # noqa: E402

DEFAULT_RAW_CACHE = REPO_ROOT / "data" / "raw" / "overture_poi" / "places_conus_semantic.parquet"
REAL_OUT = REPO_ROOT / "data" / "processed" / "poi_semantic_features"
DRYRUN_OUT = REPO_ROOT / "data" / "processed" / "poi_semantic_features_dryrun"
CONUS_BBOX = (-125.0, 24.0, -66.0, 50.0)  # xmin, ymin, xmax, ymax
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
RAW_EMBEDDING_DIM = 384


def latest_release() -> str:
    from overturemaps import core
    return core.get_latest_release()


def pull_places(raw_cache: Path, bbox, release: str, refresh: bool, log=print) -> pd.DataFrame:
    """CONUS places with a name, taxonomy.primary and (if present) a brand name, as
    (lon, lat, name, brand, taxonomy). Cached locally and reused unless refresh. A sibling
    of build_poi_cache.py's pull_places(), not a reuse of it: that pull only ever selects
    lon/lat/basic_category and must stay untouched for the original HGI/POI-distance."""
    if raw_cache.exists() and not refresh:
        log(f"Reusing cached places pull: {raw_cache}")
        return pd.read_parquet(raw_cache)

    import duckdb
    con = duckdb.connect()
    con.execute("install httpfs; load httpfs;")
    con.execute("SET s3_region='us-west-2';")
    path = (f"s3://overturemaps-us-west-2/release/{release}/theme=places/type=place/"
            "*.parquet")
    xmin, ymin, xmax, ymax = bbox
    q = f"""
        SELECT t.bbox.xmin AS lon, t.bbox.ymin AS lat, t.names.primary AS name,
               t.brand.names.primary AS brand, t.taxonomy.primary AS taxonomy
        FROM read_parquet('{path}', hive_partitioning=1) AS t
        WHERE t.bbox.xmin BETWEEN {xmin} AND {xmax}
          AND t.bbox.ymin BETWEEN {ymin} AND {ymax}
          AND t.taxonomy.primary IS NOT NULL
          AND t.names.primary IS NOT NULL
    """
    log(f"Pulling Overture places release {release}, bbox {bbox} ...")
    t0 = time.time()
    df = con.execute(q).fetchdf()
    log(f"  {len(df):,} places, {df['taxonomy'].nunique():,} taxonomy.primary values, "
        f"{time.time() - t0:.0f}s")
    raw_cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_cache)
    return df


def build_text(places: pd.DataFrame) -> pd.Series:
    """Natural-language clause per place: "{name}[ (brand)], {a|an} {taxonomy label}".
    Vectorized (not a per-row Python call) -- this runs over ~20M CONUS rows."""
    label = places["taxonomy"].str.replace("_", " ", regex=False)
    article = np.where(label.str[0].str.lower().isin(list("aeiou")), "an", "a")
    name_lower = places["name"].str.lower()
    brand = places["brand"].fillna("")
    redundant = pd.Series(
        [bool(b) and b.strip().lower() in n for b, n in zip(brand, name_lower)],
        index=places.index)
    has_brand = (brand.str.len() > 0) & ~redundant
    subject = np.where(has_brand, places["name"] + " (" + brand + ")", places["name"])
    return pd.Series([f"{s}, {a} {l}" for s, a, l in zip(subject, article, label)],
                     index=places.index)


def embed_and_reduce(unique_text: np.ndarray, semantic_dim: int, batch_size: int,
                     seed: int, out_dir: Path, chunk: int = 200_000, log=print):
    """Frozen sentence embeddings for each unique text, then PCA to semantic_dim.
    Never touches ACS labels -- fit on the embeddings alone, same discipline as every
    other HGI/POI-distance feature.

    Memory-bounded by construction, not just by chunking the GPU batches: at CONUS
    scale (~15.6M unique strings), the raw 384-d embedding matrix is ~22 GiB
    (15.6M x 384 x 4 bytes) -- model.encode()'s default behavior of returning one
    concatenated array crashed a 16 GiB EC2 instance for real. Both the raw embeddings
    and the PCA-reduced output are disk-backed memmaps (numpy.lib.format.open_memmap),
    filled and read back `chunk` rows at a time, so at most one chunk's worth
    (`chunk x 384 x 4` bytes, ~300 MB at the default) is ever live in RAM. IncrementalPCA
    (not PCA) is the reason this works without re-encoding: it fits from one chunk at a
    time via partial_fit, needing only that chunk in memory, at the cost of two
    sequential disk passes over the (already-computed, not re-encoded) raw embeddings
    instead of PCA's single in-memory fit_transform.

    Returns (vectors, pca_or_None, temp_paths): temp_paths are the on-disk memmap
    files backing the raw and reduced arrays -- the caller must keep them alive until
    done reading `vectors` (e.g. through np.savez) and unlink them afterward."""
    from sentence_transformers import SentenceTransformer
    from sklearn.decomposition import IncrementalPCA

    log(f"Loading {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    n = len(unique_text)
    temp_paths = []

    raw_path = out_dir / ".raw_embeddings.tmp.npy"
    raw = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32,
                                    shape=(n, RAW_EMBEDDING_DIM))
    temp_paths.append(raw_path)
    log(f"Embedding {n:,} unique strings (disk-backed, {chunk:,} rows at a time) ...")
    t0 = time.time()
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        raw[start:stop] = model.encode(unique_text[start:stop].tolist(), batch_size=batch_size,
                                       show_progress_bar=False, normalize_embeddings=True)
        log(f"  {stop:,}/{n:,} ({time.time() - t0:.0f}s)")
    raw.flush()
    log(f"  embedding done, {time.time() - t0:.0f}s")

    if semantic_dim >= RAW_EMBEDDING_DIM:
        return raw, None, temp_paths

    log(f"Fitting IncrementalPCA to {semantic_dim}-d ...")
    pca = IncrementalPCA(n_components=semantic_dim)
    for start in range(0, n, chunk):
        pca.partial_fit(raw[start:start + chunk])

    reduced_path = out_dir / ".reduced_embeddings.tmp.npy"
    reduced = np.lib.format.open_memmap(reduced_path, mode="w+", dtype=np.float32,
                                        shape=(n, semantic_dim))
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        reduced[start:stop] = pca.transform(raw[start:stop])
    reduced.flush()
    log(f"PCA to {semantic_dim}-d: {pca.explained_variance_ratio_.sum():.1%} variance retained")

    # Free the ~22 GiB raw-embeddings file now, not after the final .npz is written --
    # at CONUS scale, raw + reduced + the final .npz coexisting at once risked
    # exceeding the instance's free disk space (~37 GiB needed vs. ~33 GiB free).
    del raw
    raw_path.unlink()
    return reduced, pca, [reduced_path]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-cache", type=Path, default=DEFAULT_RAW_CACHE,
                   help="local cache of the national (name, brand, taxonomy) places pull")
    p.add_argument("--refresh-places", action="store_true",
                   help="re-pull Overture even if --raw-cache exists")
    p.add_argument("--release", default=None,
                   help="Overture release (default: the latest, via the overturemaps package)")
    p.add_argument("--bbox", default=",".join(str(x) for x in CONUS_BBOX),
                   help="xmin,ymin,xmax,ymax to pull places from (default: CONUS)")
    p.add_argument("--semantic-dim", type=int, default=128,
                   help="PCA target width (storage/GPU-memory practicality, not a ridge "
                        "input -- see build_poi_semantic_features.py's docstring). 128 "
                        "retains about 93 percent of the raw 384-d variance on a "
                        "measured sample (32-d retained only 59 percent, 64-d only 78 "
                        "percent); the semantic HGI variant's semantic_proj linear "
                        "layer handles the width mismatch down to its working width, "
                        "so this need not equal that width.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    if args.semantic_dim < 1 or args.batch_size < 1:
        p.error("--semantic-dim and --batch-size must be positive")
    if args.out_dir is None:
        args.out_dir = DRYRUN_OUT if args.dry_run else REAL_OUT

    bbox = tuple(parse_list(args.bbox, float))
    if len(bbox) != 4:
        sys.exit("--bbox must be xmin,ymin,xmax,ymax")
    release = args.release or latest_release()

    t_start = time.time()
    places = pull_places(args.raw_cache, bbox, release, args.refresh_places)
    print(f"{len(places):,} places with a name and a taxonomy.primary")

    places["text"] = build_text(places)
    # dtype=object, not dtype=str: a fixed-width numpy unicode array pads every element
    # to the length of the single longest string, so one outlier (e.g. 290 characters)
    # blows up memory across all ~15.6M CONUS-scale unique strings -- hit this for real
    # on EC2 (16.9 GiB for an otherwise-mostly-short-string array). dtype=object stores
    # each string at its own length instead (loaded back with allow_pickle=True, since
    # that's what object arrays require -- fine here, producer and consumer are both
    # our own code). Also sidesteps places["text"].unique() returning a pandas
    # pyarrow-backed ArrowStringArray rather than a plain numpy array.
    unique_text = np.array(places["text"].unique().tolist(), dtype=object)
    print(f"{len(unique_text):,} unique (name, brand, taxonomy) strings "
          f"({len(unique_text) / len(places):.1%} of all places)")

    if args.dry_run:
        print("Sample texts:")
        for t in unique_text[:10]:
            print(f"  {t!r}")
        print(f"Dry run: would embed {len(unique_text):,} unique strings. Nothing written.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vectors, pca, temp_paths = embed_and_reduce(unique_text, args.semantic_dim, args.batch_size,
                                                args.seed, args.out_dir)

    final = args.out_dir / "poi_semantic_features.npz"
    with open(final, "wb") as f:
        np.savez(f, text=unique_text, vector=vectors)
    for path in temp_paths:  # done writing the real output -- release the memmap scratch files
        path.unlink()

    manifest = {
        "kind": "poi_semantic_features", "model": MODEL_NAME,
        "raw_embedding_dim": RAW_EMBEDDING_DIM, "semantic_dim": vectors.shape[1],
        "template": "{name}[ ({brand})], {a|an} {taxonomy label}",
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()) if pca else 1.0,
        "bbox": list(bbox), "release": release,
        "n_places_pulled": int(len(places)), "n_unique_text": int(len(unique_text)),
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_cache": str(args.raw_cache), "git_commit": git_commit(),
    }
    (args.out_dir / "poi_semantic_features_manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n")

    variance_note = (f", {manifest['pca_explained_variance']:.1%} variance retained"
                     if pca else "")
    report = (
        f"POI semantic feature lookup table\n"
        f"Overture release {release}, bbox {bbox}\n"
        f"{len(places):,} CONUS places pulled; {len(unique_text):,} unique strings "
        f"({len(unique_text) / len(places):.1%})\n"
        f"model: {MODEL_NAME} ({RAW_EMBEDDING_DIM}-d) -> PCA -> {vectors.shape[1]}-d"
        f"{variance_note}\n"
        f"cache file: {final.name} ({final.stat().st_size / 1e6:.1f} MB)\n"
        f"elapsed: {time.time() - t_start:.0f}s\n"
    )
    (args.out_dir / "poi_semantic_features_report.txt").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
