#!/usr/bin/env python3
"""Optimization search tree for mllib: plan, measure, keep or reject, remember why.

The tree (opt/tree.json) holds one node per optimization idea; children are alternative or
follow-up approaches. Every idea is measured on a fixed workload before and after, gated by the
correctness tests, and the outcome is recorded on the node, so nothing is tried twice blindly.
opt/plan.md is rendered from the tree: read it before optimizing.

    python3 opt/search.py bench                  # build + tests + measure, print a snapshot
    python3 opt/search.py baseline               # measure and store as the reference
    python3 opt/search.py add ID "title" --parent P --est 120 --effort 2 --idea "..."
    python3 opt/search.py next                   # best open idea (est. saving / effort)
    python3 opt/search.py start ID               # mark active, measure the "before"
    python3 opt/search.py finish ID keep|reject --notes "what happened and why"
    python3 opt/search.py note ID "lesson"       # attach a lesson to a node
    python3 opt/search.py render                 # write opt/plan.md
    python3 opt/search.py status                 # the tree, compact

Workload (fixed, so snapshots compare): examples/ngpt_arith on the iGPU, d 128, 2 blocks,
ff 512, batch 64; step time from 2 epochs x 20 steps (second epoch, warm), GPU kernel times
from a profiled epoch of 20 steps. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # mllib/
OPT = ROOT / "opt"
TREE = OPT / "tree.json"
SNAPS = OPT / "snapshots"
PLAN = OPT / "plan.md"
BUILD = ROOT / "build" / "release"
WORKLOAD = [
    "run.device=igpu",
    "model.d=128",
    "model.heads=4",
    "model.layers=2",
    "model.ff=512",
    "train.batch=64",
    "eval.batches=1",
]
STATUSES = ("todo", "active", "kept", "rejected", "blocked")
MARK = {"todo": "[ ]", "active": "[~]", "kept": "[x]", "rejected": "[-]", "blocked": "[!]"}


# ---- storage ---------------------------------------------------------------------------------


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")


def load() -> dict:
    if TREE.exists():
        return json.loads(TREE.read_text())
    return {"baseline": None, "nodes": {"root": {"parent": None, "title": "iGPU training step (ngpt_arith)",
                                                 "idea": "", "est_ms": 0, "effort": 0, "status": "kept",
                                                 "created": now(), "results": [], "notes": []}}}


def save(t: dict) -> None:
    OPT.mkdir(exist_ok=True)
    TREE.write_text(json.dumps(t, indent=2) + "\n")


def source_hash() -> str:
    h = hashlib.sha1()
    for d in ("src", "include", "kernels", "tools"):
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file():
                h.update(p.relative_to(ROOT).as_posix().encode())
                h.update(p.read_bytes())
    return h.hexdigest()[:10]


# ---- measuring -------------------------------------------------------------------------------


def run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


KERNEL_RE = re.compile(
    r"^ (\S+)\s+(\d+)\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+[\d.]+\s+[\d.]+\s+"
    r"(compute|memory \(\w+\))\s+([\d.]+)%\s+[\d.]+\s+([\d.]+)$"
)


def bench(label: str = "") -> dict:
    """Build, test, measure. Returns the snapshot (also saved under opt/snapshots/)."""
    snap = {"time": now(), "label": label, "source": source_hash(), "tests_ok": False}
    b = run(["cmake", "--preset", "release"])
    if b.returncode == 0:
        b = run(["cmake", "--build", "--preset", "release"])
    if b.returncode != 0:
        snap["error"] = "build failed:\n" + (b.stdout + b.stderr)[-2000:]
        return finish_snap(snap)
    t = run(["ctest", "--preset", "release"])
    snap["tests_ok"] = t.returncode == 0
    if not snap["tests_ok"]:
        snap["error"] = "tests failed:\n" + t.stdout[-3000:]
        return finish_snap(snap)
    exe = str(BUILD / ("ngpt_arith.exe" if sys.platform == "win32" else "ngpt_arith"))
    with tempfile.TemporaryDirectory() as d:
        # 3 epochs of 60 steps; the fastest epoch after the first (warm-up) is the step time.
        r = run([exe, f"run.dir={d}/a", "train.epochs=3", "train.steps=60", *WORKLOAD])
        steps = [float(x) for x in re.findall(r"60/60 \[=+\] - \S+ - ([\d.]+)ms/step", r.stdout)]
        snap["step_ms"] = min(steps[1:]) if len(steps) > 1 else None
        p = run([exe, f"run.dir={d}/p", "train.epochs=1", "train.steps=20", "run.profile=true", *WORKLOAD])
    kernels, in_gpu = {}, False
    for line in p.stdout.splitlines():
        if line.startswith(" iGPU kernel"):
            in_gpu = True
            continue
        if in_gpu and line.startswith(" iGPU:"):
            m = re.search(r"([\d.]+) ms executing, ([\d.]+) ms launch", line)
            if m:
                snap["gpu_exec_ms"], snap["launch_ms"] = float(m.group(1)), float(m.group(2))
            in_gpu = False
            continue
        m = KERNEL_RE.match(line) if in_gpu else None
        if m:
            kernels[m.group(1)] = {"calls": int(m.group(2)), "gpu_ms": float(m.group(3)),
                                   "gflops": float(m.group(4)), "bound": m.group(5),
                                   "roofline": float(m.group(6)), "launch_ms": float(m.group(7))}
    snap["kernels"] = kernels
    if not kernels:
        snap["error"] = "no profiler table parsed:\n" + p.stdout[-2000:] + p.stderr[-1000:]
    return finish_snap(snap)


def finish_snap(snap: dict) -> dict:
    SNAPS.mkdir(parents=True, exist_ok=True)
    name = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{snap['label']}" if snap["label"] else "")
    (SNAPS / f"{name}.json").write_text(json.dumps(snap, indent=2) + "\n")
    snap["file"] = f"snapshots/{name}.json"
    return snap


def summary(s: dict) -> str:
    if s.get("error"):
        return f"ERROR ({s['time']}): {s['error'].splitlines()[0]}"
    top = sorted(s["kernels"].items(), key=lambda kv: -kv[1]["gpu_ms"])[:6]
    tops = ", ".join(f"{k} {v['gpu_ms']:.0f}" for k, v in top)
    return (f"step {s['step_ms']} ms | gpu exec {s.get('gpu_exec_ms')} ms, launch {s.get('launch_ms')} ms "
            f"(profiled epoch) | top: {tops} | src {s['source']}")


def delta(before: dict, after: dict) -> dict:
    d = {"step_ms": None, "gpu_exec_ms": None, "kernels": {}}
    if before.get("step_ms") and after.get("step_ms"):
        d["step_ms"] = round(after["step_ms"] - before["step_ms"], 2)
    if before.get("gpu_exec_ms") and after.get("gpu_exec_ms"):
        d["gpu_exec_ms"] = round(after["gpu_exec_ms"] - before["gpu_exec_ms"], 2)
    for k in set(before.get("kernels", {})) | set(after.get("kernels", {})):
        b = before.get("kernels", {}).get(k, {}).get("gpu_ms", 0.0)
        a = after.get("kernels", {}).get(k, {}).get("gpu_ms", 0.0)
        if abs(a - b) >= 1.0:
            d["kernels"][k] = round(a - b, 2)
    return d


# ---- tree ------------------------------------------------------------------------------------


def children(t: dict, nid: str) -> list[str]:
    return sorted((k for k, n in t["nodes"].items() if n["parent"] == nid),
                  key=lambda k: -t["nodes"][k]["est_ms"])


def open_ideas(t: dict) -> list[tuple[float, str]]:
    """Best-first frontier. Nodes with children are goals; the actionable ideas are todo leaves
    whose ancestors are not rejected / blocked and whose goal is not already met by a kept
    sibling. Score = estimated saving / effort."""
    nodes = t["nodes"]
    out   = []
    for k, n in nodes.items():
        if n["status"] != "todo" or children(t, k):
            continue
        p, ok = n["parent"], True
        while p is not None and p != "root":
            if nodes[p]["status"] in ("rejected", "blocked", "kept"):
                ok = False  # kept goal: already achieved by another approach
                break
            p = nodes[p]["parent"]
        if ok:
            out.append((n["est_ms"] / max(n["effort"], 1), k))
    return sorted(out, reverse=True)


def render(t: dict) -> None:
    lines = ["# mllib optimization plan",
             "",
             "Generated by `python3 opt/search.py render` from `opt/tree.json`: edit through the script.",
             "Read this before optimizing. Every idea is measured before and after on the same workload",
             "(see `opt/search.py`), gated by the correctness tests; the result and the reason are kept here",
             "so failed ideas are not retried blindly.",
             "",
             "Markers: `[ ]` todo, `[~]` active, `[x]` kept, `[-]` rejected, `[!]` blocked.",
             "Score for `next` = estimated saving / effort (1 small .. 3 large).",
             ""]
    b = t.get("baseline")
    lines += ["## Baseline", "", summary(b) if b else "not measured yet (`python3 opt/search.py baseline`)", ""]
    lines += ["## Tree", ""]

    def walk(nid: str, depth: int) -> None:
        n = t["nodes"][nid]
        res = n["results"][-1] if n["results"] else None
        meas = ""
        if res and res.get("delta"):
            d = res["delta"]
            meas = f" | measured: step {d['step_ms']:+} ms, gpu {d['gpu_exec_ms']:+} ms" if d["step_ms"] is not None else ""
        est = f" (est. -{n['est_ms']} ms, effort {n['effort']})" if nid != "root" else ""
        lines.append(f"{'  ' * depth}- {MARK[n['status']]} **{nid}**: {n['title']}{est}{meas}")
        if n["idea"]:
            lines.append(f"{'  ' * depth}  - idea: {n['idea']}")
        for note in n["notes"]:
            lines.append(f"{'  ' * depth}  - note: {note}")
        for c in children(t, nid):
            walk(c, depth + 1)

    walk("root", 0)
    frontier = open_ideas(t)
    lines += ["", "## Next (best-first)", ""]
    lines += [f"{i + 1}. **{k}** (score {s:.0f}): {t['nodes'][k]['title']}" for i, (s, k) in enumerate(frontier[:5])] or ["nothing open"]
    lines += ["", "## Do not repeat (rejected, with the reason)", ""]
    rej = [(k, n) for k, n in t["nodes"].items() if n["status"] == "rejected"]
    lines += [f"- **{k}** {n['title']}: " + "; ".join(r.get("notes", "") for r in n["results"] if r.get("notes"))
              for k, n in rej] or ["none yet"]
    lines += ["", "## History", "", "| time | node | verdict | step ms (before -> after) | gpu ms delta | biggest kernel changes | notes |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    hist = sorted(((r["time"], k, r) for k, n in t["nodes"].items() for r in n["results"]), key=lambda x: x[0])
    for time, k, r in hist:
        d = r.get("delta") or {}
        ks = ", ".join(f"{a} {b:+.0f}" for a, b in sorted(d.get("kernels", {}).items(), key=lambda kv: kv[1])[:4])
        lines.append(f"| {time} | {k} | {r['verdict']} | {r.get('before_step')} -> {r.get('after_step')} | "
                     f"{d.get('gpu_exec_ms')} | {ks} | {r.get('notes', '')} |")
    PLAN.write_text("\n".join(lines) + "\n")


# ---- commands --------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bench")
    sub.add_parser("baseline")
    a = sub.add_parser("add")
    a.add_argument("id")
    a.add_argument("title")
    a.add_argument("--parent", default="root")
    a.add_argument("--est", type=float, default=0, help="estimated saving, GPU ms per profiled epoch")
    a.add_argument("--effort", type=int, default=2, choices=(1, 2, 3))
    a.add_argument("--idea", default="")
    sub.add_parser("next")
    s = sub.add_parser("start")
    s.add_argument("id")
    f = sub.add_parser("finish")
    f.add_argument("id")
    f.add_argument("verdict", choices=("keep", "reject", "block"))
    f.add_argument("--notes", default="")
    f.add_argument("--no-bench", action="store_true", help="record without measuring (e.g. abandoned)")
    f.add_argument("--force", action="store_true", help="keep even when the change is within noise")
    n = sub.add_parser("note")
    n.add_argument("id")
    n.add_argument("text")
    sub.add_parser("render")
    sub.add_parser("status")
    args = ap.parse_args()

    t = load()
    if args.cmd == "bench":
        print(summary(bench("bench")))
        return 0
    if args.cmd == "baseline":
        b = bench("baseline")
        print(summary(b))
        if b.get("error"):
            return 1
        t["baseline"] = b
    elif args.cmd == "add":
        if args.id in t["nodes"]:
            sys.exit(f"node {args.id} exists")
        if args.parent not in t["nodes"]:
            sys.exit(f"no parent {args.parent}")
        t["nodes"][args.id] = {"parent": args.parent, "title": args.title, "idea": args.idea,
                               "est_ms": args.est, "effort": args.effort, "status": "todo",
                               "created": now(), "results": [], "notes": []}
    elif args.cmd == "next":
        for score, k in open_ideas(t)[:5]:
            print(f"{score:8.1f}  {k}: {t['nodes'][k]['title']}")
        return 0
    elif args.cmd == "start":
        node = t["nodes"][args.id]
        if node["status"] == "rejected":
            sys.exit(f"{args.id} was rejected before: " + "; ".join(r.get("notes", "") for r in node["results"])
                     + "\nadd a child node with a different approach instead")
        before = bench(f"before-{args.id}")
        print("before:", summary(before))
        base_src = (t.get("baseline") or {}).get("source")
        if base_src and before.get("source") != base_src:
            print(f"WARNING: source {before.get('source')} differs from the baseline ({base_src}): "
                  "start must run before editing, or this 'before' already includes the change")
        if before.get("error"):
            return 1
        node["status"], node["before"] = "active", before
    elif args.cmd == "finish":
        node = t["nodes"][args.id]
        verdict = {"keep": "kept", "reject": "rejected", "block": "blocked"}[args.verdict]
        res = {"time": now(), "verdict": verdict, "notes": args.notes}
        if not args.no_bench:
            after = bench(f"after-{args.id}")
            print("after: ", summary(after))
            if after.get("error"):
                verdict, res["verdict"] = "rejected", "rejected"
                res["notes"] = (args.notes + " | " if args.notes else "") + after["error"].splitlines()[0]
            before = node.get("before") or t.get("baseline") or {}
            res.update(before_step=before.get("step_ms"), after_step=after.get("step_ms"),
                       delta=delta(before, after), snapshot=after.get("file"))
            d_step = (after.get("step_ms") or 0) - (before.get("step_ms") or 0)
            d_gpu = (after.get("gpu_exec_ms") or 0) - (before.get("gpu_exec_ms") or 0)
            if verdict == "kept" and not after.get("error") and d_step > -0.3 and d_gpu > -15.0 \
                    and not args.force:
                verdict, res["verdict"] = "rejected", "rejected"
                res["notes"] = (args.notes + " | " if args.notes else "") + \
                    f"auto-rejected: within noise (step {d_step:+.1f} ms, gpu {d_gpu:+.1f} ms); revert the code" \
                    " or finish again with --force"
                print("within noise: recorded as rejected; revert the code (or use --force)")
            if verdict == "kept" and not after.get("error"):
                t["baseline"] = after
                parent = node["parent"]
                if parent not in (None, "root"):  # the goal is met by this approach
                    t["nodes"][parent]["status"] = "kept"
            print("delta: ", json.dumps(res["delta"]))
        node["status"] = verdict
        node["results"].append(res)
    elif args.cmd == "note":
        t["nodes"][args.id]["notes"].append(args.text)
    elif args.cmd == "status":
        def walk(nid: str, depth: int) -> None:
            nd = t["nodes"][nid]
            print(f"{'  ' * depth}{MARK[nd['status']]} {nid}: {nd['title']}"
                  + (f" (est {nd['est_ms']}, effort {nd['effort']})" if nid != "root" else ""))
            for c in children(t, nid):
                walk(c, depth + 1)
        walk("root", 0)
        return 0
    save(t)
    render(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
