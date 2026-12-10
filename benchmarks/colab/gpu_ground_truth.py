#!/usr/bin/env python3
"""Exact k-NN ground truth (squared L2 or cosine) with an optional GPU path.

This is benchmark tooling, NOT part of VectorForge: VectorForge itself has no
GPU code. The GPU path uses PyTorch CUDA tensors; the CPU path uses NumPy.
Both stream the base file through np.memmap in chunks, so host memory stays
bounded by --base-chunk.

    python gpu_ground_truth.py --base sift_base.fvecs --query sift_query.fvecs \
        --k 100 --out gt.ivecs [--device auto|cuda|cpu] [--queries N] [--rows N] \
        [--compare published_gt.ivecs] [--json timings.json]

Outputs an ivecs file of neighbor ids (row numbers) and a JSON record with
device, kernel vs transfer time, peak GPU memory and agreement with a
published ground truth (tie-aware: compared by distance, not only id).
"""
import argparse, json, os, platform, time
import numpy as np


def open_vecs(path, rows=None):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    dim = int(np.frombuffer(raw[:4].tobytes(), dtype=np.int32)[0])
    if path.endswith(".bvecs"):
        rec = 4 + dim
        n = raw.size // rec
        mat = raw.reshape(n, rec)[:, 4:]
    else:
        rec = 4 + 4 * dim
        n = raw.size // rec
        if raw.size % rec:
            raise SystemExit(f"{path}: size is not a multiple of the record size")
        words = np.memmap(path, dtype=np.int32, mode="r").reshape(n, 1 + dim)
        if not np.all(words[:, 0] == dim):
            raise SystemExit(f"{path}: inconsistent dimension headers")
        mat = np.memmap(path, dtype=np.float32, mode="r").reshape(n, 1 + dim)[:, 1:]
    if rows:
        mat = mat[:rows]
    return mat, dim


def write_ivecs(path, ids):
    k = ids.shape[1]
    out = np.empty((ids.shape[0], k + 1), dtype=np.int32)
    out[:, 0] = k
    out[:, 1:] = ids
    out.tofile(path + ".tmp")
    os.replace(path + ".tmp", path)


def read_ivecs(path):
    a = np.fromfile(path, dtype=np.int32)
    k = a[0]
    return a.reshape(-1, k + 1)[:, 1:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--metric", default="l2", choices=["l2", "cosine"])
    p.add_argument("--queries", type=int, default=0)
    p.add_argument("--rows", type=int, default=0)
    p.add_argument("--base-chunk", type=int, default=100_000)
    p.add_argument("--query-block", type=int, default=1000)
    p.add_argument("--compare", default="")
    p.add_argument("--json", default="")
    a = p.parse_args()

    base, dim = open_vecs(a.base, a.rows or None)
    query, qdim = open_vecs(a.query, a.queries or None)
    assert dim == qdim, "dimension mismatch"
    nq, nb, k = query.shape[0], base.shape[0], a.k

    use_cuda = False
    torch = None
    if a.device in ("auto", "cuda"):
        try:
            import torch as _t
            use_cuda = _t.cuda.is_available()
            torch = _t
        except ImportError:
            use_cuda = False
        if a.device == "cuda" and not use_cuda:
            raise SystemExit("--device cuda requested but no CUDA device is available")

    rec = {"device": "cuda" if use_cuda else "cpu", "queries": nq, "rows": nb, "dim": dim, "k": k,
           "metric": a.metric, "host": platform.node(), "transfer_s": 0.0, "kernel_s": 0.0,
           "query_block": a.query_block, "base_chunk": a.base_chunk}
    t0 = time.time()

    def load_chunk(start):
        chunk = np.ascontiguousarray(base[start:start + a.base_chunk], dtype=np.float32)
        if a.metric == "cosine":
            chunk = chunk / np.maximum(np.linalg.norm(chunk, axis=1, keepdims=True), 1e-30)
        return chunk

    q_all = np.ascontiguousarray(query, dtype=np.float32)
    if a.metric == "cosine":
        q_all = q_all / np.maximum(np.linalg.norm(q_all, axis=1, keepdims=True), 1e-30)
    result = np.empty((nq, k), dtype=np.int64)
    starts = list(range(0, nb, a.base_chunk))

    if use_cuda:
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["gpu_memory_gib"] = props.total_memory / 2**30
        rec["cuda_runtime"] = torch.version.cuda
        torch.cuda.reset_peak_memory_stats()
        ev = lambda: torch.cuda.Event(enable_timing=True)
        # Keep the whole base resident on the GPU when it uses < 40% of its memory.
        resident = nb * dim * 4 < 0.4 * props.total_memory
        rec["base_resident_on_gpu"] = bool(resident)
        cached = {}
        def gpu_chunk(start):
            if start in cached:
                return cached[start]
            host = load_chunk(start)
            s, e = ev(), ev(); s.record()
            t = torch.from_numpy(host).to(dev)
            e.record(); torch.cuda.synchronize(); rec["transfer_s"] += s.elapsed_time(e) / 1000
            pair = (t, (t * t).sum(1))
            if resident:
                cached[start] = pair
            return pair
        for qs in range(0, nq, a.query_block):
            s, e = ev(), ev(); s.record()
            qt = torch.from_numpy(q_all[qs:qs + a.query_block]).to(dev)
            e.record(); torch.cuda.synchronize(); rec["transfer_s"] += s.elapsed_time(e) / 1000
            qn = (qt * qt).sum(1, keepdim=True)
            bd = torch.full((qt.shape[0], k), float("inf"), device=dev)
            bi = torch.full((qt.shape[0], k), -1, dtype=torch.int64, device=dev)
            for start in starts:
                ct, cn = gpu_chunk(start)
                s, e = ev(), ev(); s.record()
                d = (qn - 2.0 * qt @ ct.T + cn[None, :]) if a.metric == "l2" else (1.0 - qt @ ct.T)
                ids = torch.arange(start, start + ct.shape[0], device=dev).expand(qt.shape[0], -1)
                top = torch.topk(torch.cat([bd, d], 1), k, dim=1, largest=False)
                bi = torch.gather(torch.cat([bi, ids], 1), 1, top.indices)
                bd = top.values
                e.record(); torch.cuda.synchronize(); rec["kernel_s"] += s.elapsed_time(e) / 1000
            result[qs:qs + qt.shape[0]] = bi.cpu().numpy()
        rec["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    else:
        for qs in range(0, nq, a.query_block):
            q = q_all[qs:qs + a.query_block]
            qn = (q * q).sum(1, keepdims=True)
            bd = np.full((q.shape[0], k), np.inf, dtype=np.float32)
            bi = np.full((q.shape[0], k), -1, dtype=np.int64)
            for start in starts:
                chunk = load_chunk(start)
                d = (qn - 2.0 * q @ chunk.T + (chunk * chunk).sum(1)[None, :]) if a.metric == "l2" else (1.0 - q @ chunk.T)
                alld = np.concatenate([bd, d], 1)
                alli = np.concatenate([bi, np.broadcast_to(np.arange(start, start + chunk.shape[0]), d.shape)], 1)
                part = np.argpartition(alld, k - 1, axis=1)[:, :k]
                bd = np.take_along_axis(alld, part, 1); bi = np.take_along_axis(alli, part, 1)
            order = np.argsort(bd, axis=1)
            result[qs:qs + q.shape[0]] = np.take_along_axis(bi, order, 1)
        rec["kernel_s"] = time.time() - t0
    best_i = result

    rec["total_s"] = time.time() - t0
    write_ivecs(a.out, best_i.astype(np.int32))

    if a.compare:
        pub = read_ivecs(a.compare)[:nq, :min(k, 10)]
        mine = best_i[:, :pub.shape[1]]
        # Tie-aware agreement: the k-th distance of both lists must match.
        def dist(row_ids, qi):
            v = np.asarray(base[row_ids], dtype=np.float64)
            return ((v - query[qi].astype(np.float64)) ** 2).sum(1)
        mismatch = 0
        sample = min(nq, 200)
        for qi in range(sample):
            if not np.allclose(np.sort(dist(mine[qi], qi)), np.sort(dist(pub[qi], qi)), rtol=1e-5, atol=1e-3):
                mismatch += 1
        rec["compare_queries"] = sample
        rec["compare_distance_mismatches"] = mismatch
        rec["compare_id_overlap@10"] = float(np.mean([len(set(mine[i]) & set(pub[i])) / pub.shape[1] for i in range(sample)]))
    print(json.dumps(rec, indent=2))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
