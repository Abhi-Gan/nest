"""Train a shared HGI encoder on state graphs, then export tract embeddings."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


# Huang et al. (2023), §4.2. Try a hard negative when the tract has candidates.
HARD_NEGATIVE_PROBABILITY = 0.25


def chunk_bounds(sorted_groups, target_size):
    """Cut points splitting sorted_groups (already sorted, so each group's entries are
    contiguous) into chunks of about target_size entries, never splitting one group's
    entries across two chunks. A single group bigger than target_size still gets its own
    (oversized) chunk -- unavoidable without splitting it, same tradeoff as pair_batch."""
    if len(sorted_groups) == 0:
        return [0]
    group_starts = np.r_[0, np.flatnonzero(np.diff(sorted_groups)) + 1, len(sorted_groups)]
    cuts = [0]
    for start in group_starts[1:-1]:
        if start - cuts[-1] >= target_size:
            cuts.append(int(start))
    cuts.append(len(sorted_groups))
    return cuts


class StateGraph:
    def __init__(self, path, device, pool_chunk=131_072):
        with np.load(path, allow_pickle=False) as graph:
            region = graph["region"]
            home = graph["geoid"]
            self.geoid = home
            self.n_home = len(home)
            self.n_tracts = len(graph["tract_indptr"]) - 1
            # category (int index, HGI) or semantic (float embedding, HGI') -- whichever
            # this graph build stored as each POI node's input feature. HGI.node_map
            # (nn.Embedding or nn.Linear) accepts either tensor type transparently.
            if "semantic" in graph:
                self.node_feature = torch.as_tensor(graph["semantic"], device=device,
                                                    dtype=torch.float32)
            else:
                self.node_feature = torch.as_tensor(graph["category"], device=device,
                                                    dtype=torch.long)
            pooled = graph["pool_nodes"]
            self.counts = graph["core_counts"]
            self.area = torch.as_tensor(graph["area"], device=device)
            self.candidate_starts = graph["candidate_starts"]
            self.candidates = graph["candidates"]
            self.poi_adj = self.adjacency(graph, "poi", len(region), device)
            self.tract_adj = self.adjacency(graph, "tract", self.n_tracts, device)
        self.pool_nodes = torch.as_tensor(pooled, device=device, dtype=torch.long)
        self.pool_regions = torch.as_tensor(region[pooled], device=device, dtype=torch.long)
        # Chunks of whole tracts' pooled POIs (never split one tract across two chunks),
        # so HGI.pool() can process a state in bounded-memory pieces with an identical
        # result to doing it all at once -- each tract's attention softmax is fully
        # resolved within the one chunk that holds all of its POIs.
        self.pool_chunks = chunk_bounds(region[pooled], pool_chunk)
        self.starts = np.r_[0, self.counts.cumsum()]
        self.by_region = pooled[:self.starts[-1]]
        self.core_nodes = self.pool_nodes[:self.starts[-1]]
        self.core_regions = self.pool_regions[:self.starts[-1]]
        self.active = np.flatnonzero(self.counts)
        self.device = device

    @staticmethod
    def adjacency(graph, name, size, device):
        return torch.sparse_csr_tensor(
            torch.as_tensor(graph[f"{name}_indptr"], device=device),
            torch.as_tensor(graph[f"{name}_indices"], device=device),
            torch.as_tensor(graph[f"{name}_weight"], device=device),
            size=(size, size), check_invariants=False,
        )

    def sample_negatives(self, rng):
        """Draw one other POI-bearing tract for each active home tract."""
        n_active = len(self.active)
        if n_active < 2:
            raise ValueError("HGI training needs at least two home tracts with POIs")
        draws = rng.integers(n_active - 1, size=n_active)
        draws += draws >= np.arange(n_active)
        negative = self.active[draws]
        lo = self.candidate_starts[self.active]
        hi = self.candidate_starts[self.active + 1]
        hard = (rng.random(n_active) < HARD_NEGATIVE_PROBABILITY) & (hi > lo)
        negative[hard] = self.candidates[rng.integers(lo[hard], hi[hard])]
        sizes = self.counts[negative]
        offsets = np.arange(sizes.sum()) - np.repeat(sizes.cumsum() - sizes, sizes)
        nodes = self.by_region[np.repeat(self.starts[negative], sizes) + offsets]
        tracts = np.repeat(self.active, sizes)
        return (torch.as_tensor(nodes, device=self.device, dtype=torch.long),
                torch.as_tensor(tracts, device=self.device, dtype=torch.long))


class HGI(nn.Module):
    """HGI graph convolutions, attention pooling, and tract/state discriminators."""

    def __init__(self, node_dim, width, heads, semantic=False):
        super().__init__()
        # HGI (semantic=False): a lookup applies the same linear map as projecting
        # one-hot categories, node_dim is the category vocabulary size.
        # HGI' (semantic=True): a frozen name+taxonomy embedding (PCA'd to node_dim)
        # is projected into width by an ordinary learned linear layer instead -- the
        # embedding itself never receives gradient, only this projection does. Both
        # modules are called identically (self.node_map(x)) in encode() below, so
        # nothing downstream needs to know which one it is.
        if semantic:
            self.node_map = nn.Linear(node_dim, width)
        else:
            self.node_map = nn.Embedding(node_dim, width)
            nn.init.xavier_uniform_(self.node_map.weight)
        self.semantic = semantic
        self.poi_bias = nn.Parameter(torch.zeros(width))
        self.poi_activation = nn.PReLU(width)
        self.query = nn.Parameter(torch.empty(1, width))
        nn.init.xavier_uniform_(self.query)
        self.query_map = nn.Linear(width, width)
        self.keys = nn.Linear(width, width)
        self.values = nn.Linear(width, width)
        self.pool_output = nn.Linear(width, width)
        self.tract_map = nn.Linear(width, width, bias=False)
        self.tract_bias = nn.Parameter(torch.zeros(width))
        self.tract_activation = nn.PReLU(width)
        self.poi_score = nn.Linear(width, width, bias=False)
        self.state_score = nn.Linear(width, width, bias=False)
        self.heads = heads
        self.width = width

    def pool_chunk(self, poi, groups, query, n_tracts):
        """One chunk's raw (unnormalized) contribution to pooled/total. A separate method
        so it can be checkpointed per chunk in pool() below: its own activations (keys,
        scores, values, ...) are freed right after this returns, and only recomputed one
        chunk at a time during backward -- bounding peak memory to about one chunk's
        worth, not every chunk's at once. Chunking the forward pass alone (without this)
        doesn't help during training: checkpoint's backward recompute still needs every
        chunk's activations alive simultaneously if they're not each checkpointed too."""
        head_width = self.width // self.heads
        keys = self.keys(poi).view(-1, self.heads, head_width)
        scores = (keys * query).sum(dim=-1) / self.width ** 0.5
        index = groups[:, None].expand_as(scores)
        maxima = scores.new_full((n_tracts, self.heads), -torch.inf)
        maxima.scatter_reduce_(0, index, scores.detach(), reduce="amax")
        weight = (scores - maxima[groups]).exp()
        chunk_total = scores.new_zeros((n_tracts, self.heads))
        chunk_total.scatter_add_(0, index, weight)
        values = self.values(poi).view(-1, self.heads, head_width)
        chunk_pooled = values.new_zeros((n_tracts, self.heads, head_width))
        chunk_pooled.index_add_(0, groups, values * weight[..., None])
        return chunk_pooled, chunk_total

    def pool(self, poi_all, graph):
        """One learned query per head, with a separate softmax for each tract. Processed
        in graph.pool_chunks pieces (whole tracts each, never split) so pool_chunk's
        checkpointing bounds peak memory: summing each tract's raw weighted values over
        its one containing chunk, then dividing the total by the total weight at the end,
        is exactly the same computation as normalizing per-POI weights before summing in
        a single pass -- division distributes over a sum by a shared constant, so this is
        identical arithmetic, not an approximation."""
        head_width = self.width // self.heads
        query = self.query_map(self.query).view(self.heads, head_width)
        total = query.new_zeros((graph.n_tracts, self.heads))
        pooled = query.new_zeros((graph.n_tracts, self.heads, head_width))
        for lo, hi in zip(graph.pool_chunks[:-1], graph.pool_chunks[1:]):
            poi = poi_all[graph.pool_nodes[lo:hi]]
            groups = graph.pool_regions[lo:hi]
            chunk_pooled, chunk_total = checkpoint(self.pool_chunk, poi, groups, query,
                                                   graph.n_tracts, use_reentrant=False)
            pooled = pooled + chunk_pooled
            total = total + chunk_total
        has_poi = total.sum(dim=1, keepdim=True) > 0
        pooled = pooled / torch.where(total > 0, total, total.new_ones(())).unsqueeze(-1)
        pooled = pooled.reshape(graph.n_tracts, self.width) + query.flatten()
        pooled = pooled + F.relu(self.pool_output(pooled))
        # With no in-tract POI, the tract convolution can still supply context.
        return pooled * has_poi

    def encode(self, graph, node_input):
        poi = self.poi_activation(graph.poi_adj @ self.node_map(node_input) + self.poi_bias)
        pooled = self.pool(poi, graph)
        tract = self.tract_activation(graph.tract_adj @ self.tract_map(pooled) + self.tract_bias)
        return poi, tract[:graph.n_home]

    @staticmethod
    def pair_loss(poi, tract, nodes, regions, sign):
        return F.softplus(sign * (poi[nodes] * tract[regions]).sum(dim=1)).sum()

    def loss(self, graph, rng, alpha, pair_batch):
        def encode(node_input):
            return self.encode(graph, node_input)

        # Recompute these activations on backward to keep peak memory bounded.
        poi, tract = checkpoint(encode, graph.node_feature, use_reentrant=False)
        shuffled = graph.node_feature[torch.randperm(len(graph.node_feature), device=graph.device)]
        corrupt = checkpoint(lambda node_input: encode(node_input)[1], shuffled,
                             use_reentrant=False)
        context = torch.sigmoid(graph.area @ tract)
        discriminated = self.state_score(context)
        state_loss = F.softplus(-(tract @ discriminated)).mean()
        state_loss += F.softplus(corrupt @ discriminated).mean()

        scored = self.poi_score(tract)
        negative_nodes, negative_regions = graph.sample_negatives(rng)
        poi_loss = 0
        for nodes, regions, sign in ((graph.core_nodes, graph.core_regions, -1),
                                     (negative_nodes, negative_regions, 1)):
            partial = 0
            for offset in range(0, len(nodes), pair_batch):
                subset = slice(offset, offset + pair_batch)
                partial += checkpoint(self.pair_loss, poi, scored, nodes[subset],
                                      regions[subset], sign, use_reentrant=False)
            poi_loss += partial / len(nodes)
        return alpha * poi_loss + (1 - alpha) * state_loss


def atomic_save(path, data, save):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as out:
        save(out, data)
    temporary.replace(path)


def export(model, states, graph_dir, device, tracts_path, manifest, out_dir, pool_chunk):
    tracts = pd.read_parquet(tracts_path, columns=["GEOID", "lat", "lon"])
    tracts["GEOID"] = tracts.GEOID.astype(str).str.zfill(11)
    blocks = []
    model.eval()
    with torch.inference_mode():
        for state in states:
            graph = StateGraph(graph_dir / f"{state}.npz", device, pool_chunk)
            _, vectors = model.encode(graph, graph.node_feature)
            blocks.append(pd.DataFrame(vectors.cpu().numpy(), index=graph.geoid))
            del graph
    vectors = pd.concat(blocks, verify_integrity=True)
    expected = tracts[tracts.GEOID.str[:2].isin(states)].set_index("GEOID")
    if not vectors.index.sort_values().equals(expected.index.sort_values()):
        raise ValueError("Graph GEOIDs do not match the tract file for the requested states")
    vectors = vectors.loc[expected.index].to_numpy(np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("HGI produced non-finite tract embeddings")
    output = out_dir / "hgi_cache.npz"
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez(file, geoid=expected.index.to_numpy(dtype=str), embedding=vectors,
                 lat=expected.lat.to_numpy(float), lon=expected.lon.to_numpy(float),
                 manifest=np.array(json.dumps(manifest)))
    temporary.replace(output)
    print(f"Exported {vectors.shape} embeddings to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tracts", type=Path, help="Override tract data path in graph manifest")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.006)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--pair-batch", type=int, default=131_072)
    parser.add_argument("--pool-chunk", type=int, default=131_072,
                        help="POIs per attention-pooling chunk, whole tracts at a time; "
                             "lower this if pool() runs out of GPU memory on a dense state")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile-state", help="Time a few steps on one state without saving")
    parser.add_argument("--profile-steps", type=int, default=3)
    args = parser.parse_args()
    if (min(args.epochs, args.width, args.heads, args.pair_batch, args.pool_chunk,
            args.profile_steps) < 1
            or args.width % args.heads or not 0 <= args.alpha <= 1
            or args.lr <= 0 or args.warmup_steps < 0 or args.seed < 0):
        parser.error("Invalid training settings: width must be a positive multiple of heads")

    manifest_bytes = (args.graphs / "manifest.json").read_bytes()
    graphs = json.loads(manifest_bytes)
    states = graphs["states"]
    semantic_mode = graphs.get("semantic_dim") is not None
    node_dim = graphs["semantic_dim"] if semantic_mode else len(graphs["categories"])
    config = dict(width=args.width, heads=args.heads, alpha=args.alpha, lr=args.lr,
                  warmup_steps=args.warmup_steps, pair_batch=args.pair_batch,
                  pool_chunk=args.pool_chunk, seed=args.seed, semantic=semantic_mode,
                  graphs_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = HGI(node_dim, args.width, args.heads, semantic=semantic_mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def step(graph, rng, step_number):
        factor = min(1.0, step_number / max(args.warmup_steps, 1))
        optimizer.param_groups[0]["lr"] = args.lr * factor
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(graph, rng, args.alpha, args.pair_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.9, error_if_nonfinite=True)
        optimizer.step()
        return loss.item()

    if args.profile_state:
        state = args.profile_state.zfill(2)
        if state not in states:
            parser.error("--profile-state is absent from the graph build")
        graph = StateGraph(args.graphs / f"{state}.npz", device, args.pool_chunk)
        rng = np.random.default_rng(args.seed)
        for i in range(args.profile_steps):
            started = time.perf_counter()
            loss = step(graph, rng, i + 1)
            print(f"{state} step {i + 1}: {time.perf_counter() - started:.2f}s, loss {loss:.5f}")
        if device.type == "cuda":
            print(f"Peak allocated GPU memory: {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "hgi_checkpoint.pt"
    first = 0
    if args.resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            parser.error("Checkpoint graph build or training settings differ")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["epoch"]
    elif path.exists():
        parser.error("Checkpoint already exists; use --resume or a different --out-dir")
    if first > args.epochs:
        parser.error("--epochs must be at least the checkpoint epoch")

    for epoch in range(first, args.epochs):
        torch.manual_seed(args.seed + epoch)
        rng = np.random.default_rng(args.seed + epoch)
        for i, state in enumerate(rng.permutation(states), 1):
            started = time.perf_counter()
            graph = StateGraph(args.graphs / f"{state}.npz", device, args.pool_chunk)
            loss = step(graph, rng, epoch * len(states) + i)
            print(f"Epoch {epoch + 1}, state {state}: loss {loss:.5f}, "
                  f"{time.perf_counter() - started:.1f}s", flush=True)
            del graph
        atomic_save(path, dict(epoch=epoch + 1, config=config, model=model.state_dict(),
                              optimizer=optimizer.state_dict()),
                    lambda file, value: torch.save(value, file))

    provenance = dict(kind="hgi", graph_manifest=graphs, training=config, epochs=args.epochs,
                      checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    export(model, states, args.graphs, device, args.tracts or Path(graphs["tracts"]),
           provenance, args.out_dir, args.pool_chunk)


if __name__ == "__main__":
    main()
