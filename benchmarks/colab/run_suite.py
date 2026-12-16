#!/usr/bin/env python3
"""Resumable VectorForge benchmark suite (used by the Colab notebook; also runs on Linux).

    python run_suite.py --build BUILD_DIR --data DATA_DIR --results RESULTS_DIR \
        --scale 100k|1m [--steps all|name,name] [--threads N]

Every step records `<results>/steps/<step>.done` plus its log and JSON
output. A rerun after a Colab runtime reset skips completed steps. Peak RSS
of each VectorForge process is measured with /usr/bin/time -v.

All steps here run VectorForge CPU code. GPU work (exact ground truth) is
done separately by gpu_ground_truth.py and is reported separately.
"""
import argparse, json, os, platform, re, shlex, shutil, subprocess, sys, time


def sh(cmd, log, env=None):
    """Run cmd under /usr/bin/time -v; return (exit code, wall seconds, peak RSS MiB)."""
    timed = ["/usr/bin/time", "-v"] + cmd
    start = time.time()
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(shlex.quote(c) for c in cmd)}\n")
        f.flush()
        proc = subprocess.run(timed, stdout=f, stderr=subprocess.STDOUT, env=env)
    wall = time.time() - start
    rss = 0.0
    with open(log) as f:
        for line in f:
            m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", line)
            if m:
                rss = int(m.group(1)) / 1024
    return proc.returncode, wall, rss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", required=True)
    p.add_argument("--data", required=True, help="directory with sift/ (SIFT1M) and segments")
    p.add_argument("--results", required=True)
    p.add_argument("--scale", default="100k", choices=["100k", "1m"])
    p.add_argument("--steps", default="all")
    p.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    p.add_argument("--budget-mb", type=int, default=256)
    a = p.parse_args()

    B, D, R = a.build, a.data, a.results
    steps_dir = os.path.join(R, "steps")
    work = os.path.join(D, "work")
    os.makedirs(steps_dir, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    rows = 100_000 if a.scale == "100k" else 1_000_000
    tag = a.scale
    sift = os.path.join(D, "sift")
    base, query = os.path.join(sift, "sift_base.fvecs"), os.path.join(sift, "sift_query.fvecs")
    gt = os.path.join(sift, "sift_groundtruth.ivecs") if rows == 1_000_000 else os.path.join(D, f"gt_{tag}_q1000_k10.ivecs")
    seg_dir = os.path.join(D, f"segments-{tag}")
    jsonl = lambda name: os.path.join(R, f"{name}.jsonl")
    T = str(a.threads)

    steps = [
        ("unit_tests", [[os.path.join(B, "vectorforge_tests")], [os.path.join(B, "vectorforge_db_tests")]]),
        ("segments", [[os.path.join(B, "vectorforge_vecs_to_segments"), "--input", base, "--out-dir", seg_dir,
                       "--rows", str(rows), "--rows-per-segment", str(rows // 4)]]),
        ("inmemory_vamana", [[os.path.join(B, "vectorforge_vamana_compare"), "--base", base, "--query", query,
                              "--rows", str(rows), "--queries", "1000", "--R", "32", "--L", "64", "--passes", "2",
                              "--threads", T, "--search-lists", "10,20,40,80,160",
                              *(["--gt", gt] if rows == 1_000_000 else ["--gt-cache", gt]),
                              "--save", os.path.join(work, f"inmem-{tag}.vfidx"),
                              "--json", jsonl("inmemory"), "--label", f"inmem-{tag}"]]),
        ("out_of_core", [[os.path.join(B, "vectorforge_build_graph"), "--segments", seg_dir,
                          "--out", os.path.join(work, f"ooc-{tag}.vfidx"), "--work-dir", os.path.join(work, f"ooc-{tag}"),
                          "--budget-mb", str(a.budget_mb), "--R", "32", "--L", "64", "--threads", T,
                          "--json", jsonl("ooc_build"), "--label", f"ooc-{tag}-{a.budget_mb}mb"]]),
        ("eval_graphs", [[os.path.join(B, "vectorforge_disk_index_eval"), "--index", os.path.join(work, f"{n}-{tag}.vfidx"),
                          "--query", query, "--gt", gt, "--queries", "1000", "--qps-threads", T,
                          "--json", jsonl("graph_eval"), "--label", f"{n}-{tag}"] for n in ("inmem", "ooc")]),
        ("db_ingest", [[os.path.join(B, "vectorforge_db"), "ingest", "--db", os.path.join(work, f"db-{tag}"),
                        "--dim", "128", "--metric", "l2", "--vecs", base, "--rows", str(rows), "--batch", "1000",
                        "--memtable-rows", str(max(rows // 8, 10_000)), "--index-min-rows", "10000"]]),
        ("db_bench_fresh", [[os.path.join(B, "vectorforge_db"), "bench", "--db", os.path.join(work, f"db-{tag}"),
                             "--query", query, "--queries", "200", "--threads", T, "--json", jsonl("db_bench"),
                             "--label", f"db-{tag}-after-ingest"]]),
        ("db_churn", [[os.path.join(B, "vectorforge_db"), "churn", "--db", os.path.join(work, f"db-{tag}"),
                       "--vecs", base, "--rows", str(rows), "--update-fraction", "0.1", "--delete-fraction", "0.1"]]),
        ("db_bench_churned", [[os.path.join(B, "vectorforge_db"), "bench", "--db", os.path.join(work, f"db-{tag}"),
                               "--query", query, "--queries", "200", "--threads", T, "--json", jsonl("db_bench"),
                               "--label", f"db-{tag}-after-churn"]]),
        ("db_compact", [[os.path.join(B, "vectorforge_db"), "compact", "--db", os.path.join(work, f"db-{tag}"), "--force", "1"]]),
        ("db_bench_compacted", [[os.path.join(B, "vectorforge_db"), "bench", "--db", os.path.join(work, f"db-{tag}"),
                                 "--query", query, "--queries", "200", "--threads", T, "--json", jsonl("db_bench"),
                                 "--label", f"db-{tag}-after-compaction"]]),
    ]
    wanted = None if a.steps == "all" else set(a.steps.split(","))
    summary_path = os.path.join(R, "steps.jsonl")
    for name, commands in steps:
        if wanted and name not in wanted:
            continue
        marker = os.path.join(steps_dir, f"{tag}-{name}.done")
        if os.path.exists(marker):
            print(f"[skip] {name} (completed earlier)")
            continue
        log = os.path.join(R, "logs", f"{tag}-{name}.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        if name == "segments" and os.path.isdir(seg_dir):
            shutil.rmtree(seg_dir)
        db_dir = os.path.join(work, f"db-{tag}")
        if name == "db_ingest" and os.path.isdir(db_dir):
            # An interrupted ingest leaves a partial database: restart from empty
            # so the measured ingest covers the whole dataset.
            shutil.rmtree(db_dir)
        print(f"[run ] {name}", flush=True)
        total_wall, peak_rss, ok = 0.0, 0.0, True
        for cmd in commands:
            rc, wall, rss = sh(cmd, log)
            total_wall += wall
            peak_rss = max(peak_rss, rss)
            if rc != 0:
                ok = False
                print(f"[FAIL] {name}: exit {rc}; see {log}", flush=True)
                break
        rec = {"scale": tag, "step": name, "ok": ok, "wall_s": round(total_wall, 2),
               "peak_rss_mib": round(peak_rss, 1), "host": platform.node(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(summary_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if not ok:
            sys.exit(1)
        open(marker, "w").write(json.dumps(rec))
        print(f"[done] {name} wall={total_wall:.1f}s peak_rss={peak_rss:.0f}MiB", flush=True)


if __name__ == "__main__":
    main()
