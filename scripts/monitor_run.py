"""Live-tail a MACU run directory and render progress in the terminal.

Unlike scripts/visualize_run.py (which builds a static HTML player from a
*completed* run), this polls an *in-flight* run directory and re-renders on an
interval: the current dependency-graph DAG, each subagent's live state and
step count, the latest action, and replan events as they fire. When
final_results.json appears it prints the aggregator's final answer and exits.

Reads only files MACU writes incrementally, so it needs no OSWorld/VM/API
access and can run in a separate shell while a run is going:

    python scripts/monitor_run.py runs/my_run            # live, refresh every 2s
    python scripts/monitor_run.py runs/my_run --once     # render once and exit
    python scripts/monitor_run.py runs/my_run -i 1.0     # 1s interval

State per subagent is inferred from disk signals (no authoritative per-subtask
'done' file exists before the run finishes):
  PENDING  no <subtask>/ dir yet
  RUNNING  dir present and a screenshot/traj updated within the staleness window
  IDLE     dir present but no recent file activity (likely between steps or done)
  DONE/ERR taken from final_results.json once the run completes
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

RESET = "\033[0m"
DIM = "\033[2m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"
GREY = "\033[90m"

ICON = {
    "PENDING": (GREY, "○", "PENDING"),
    "RUNNING": (GREEN, "●", "RUNNING"),
    "IDLE": (YELLOW, "◐", "IDLE   "),
    "DONE": (CYAN, "✓", "DONE   "),
    "ERROR": (RED, "✗", "ERROR  "),
}

_STEP_RE = re.compile(r"step_(\d+)_")


def find_task_dir(run_dir: Path) -> Path:
    """A task dir has graph_snapshots/ or final_results.json. Accept either the
    result-dir wrapper or the inner task dir."""
    def is_task_dir(d: Path) -> bool:
        return (d / "graph_snapshots").is_dir() or (d / "final_results.json").exists()

    if is_task_dir(run_dir):
        return run_dir
    cands = [d for d in run_dir.iterdir() if d.is_dir() and is_task_dir(d)]
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise FileNotFoundError(
            f"No graph_snapshots/ or final_results.json under {run_dir} (has the run started?)"
        )
    same = [d for d in cands if d.name == run_dir.name]
    if same:
        return same[0]
    raise RuntimeError(f"Multiple task dirs under {run_dir}: {[d.name for d in cands]}; pass one.")


def latest_snapshot(task_dir: Path) -> Optional[dict]:
    snaps = sorted((task_dir / "graph_snapshots").glob("dependency_graph_*.json"))
    if not snaps:
        return None
    return json.loads(snaps[-1].read_text())


def snapshot_count(task_dir: Path) -> int:
    return len(list((task_dir / "graph_snapshots").glob("dependency_graph_*.json")))


def screenshot_dir(task_dir: Path, sid: str) -> Optional[Path]:
    base = task_dir / sid / "results" / "pyautogui" / "screenshot"
    if not base.exists():
        return None
    for p in base.rglob("step_*.png"):
        return p.parent
    return None


def subtask_progress(task_dir: Path, sid: str) -> dict:
    """Return {launched, steps, last_mtime, last_action}."""
    sub = task_dir / sid
    if not sub.exists():
        return {"launched": False, "steps": 0, "last_mtime": 0.0, "last_action": ""}
    sd = screenshot_dir(task_dir, sid)
    steps, last_mtime, last_action = 0, 0.0, ""
    if sd is not None:
        shots = list(sd.glob("step_*.png"))
        steps = len(shots)
        if shots:
            last_mtime = max(p.stat().st_mtime for p in shots)
        traj = sd / "traj.jsonl"
        if traj.exists():
            last_mtime = max(last_mtime, traj.stat().st_mtime)
            last_action = _last_traj_action(traj)
    # Fall back to the subprocess log mtime so a just-launched subtask with no
    # screenshot yet still registers as active.
    log = sub / "subprocess.log"
    if log.exists():
        last_mtime = max(last_mtime, log.stat().st_mtime)
    return {"launched": True, "steps": steps, "last_mtime": last_mtime, "last_action": last_action}


def _last_traj_action(traj: Path) -> str:
    last = ""
    try:
        for line in traj.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = (d.get("response") or "").strip()
            head = resp.split("<", 1)[0].split("\n", 1)[0].strip()
            for pre in ("Action:", "ACTION:", "action:"):
                if head.startswith(pre):
                    head = head[len(pre):].strip()
                    break
            if head:
                last = head
    except OSError:
        pass
    return last


def topo_order(subtasks: list[dict]) -> list[dict]:
    by_id = {s["id"]: s for s in subtasks}
    order, seen = [], set()

    def visit(sid: str):
        if sid in seen or sid not in by_id:
            return
        seen.add(sid)
        for dep in by_id[sid].get("dependencies", []):
            visit(dep)
        order.append(by_id[sid])

    for s in subtasks:
        visit(s["id"])
    return order


def classify(sid: str, prog: dict, finals: Optional[dict], now: float, stale: float) -> str:
    if finals is not None:
        # Run has finished: nothing is pending/running anymore. Use the recorded
        # status when present (the aggregation node may not appear in the map).
        if sid in finals:
            return "ERROR" if finals[sid].get("status") == "error" else "DONE"
        return "DONE"
    if not prog["launched"]:
        return "PENDING"
    if prog["last_mtime"] and (now - prog["last_mtime"]) <= stale:
        return "RUNNING"
    return "IDLE"


def fmt_age(seconds: float) -> str:
    if seconds < 0:
        return "--"
    if seconds < 90:
        return f"{int(seconds)}s"
    if seconds < 5400:
        return f"{int(seconds // 60)}m"
    return f"{seconds / 3600:.1f}h"


def truncate(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def render(task_dir: Path, stale: float) -> bool:
    """Render one frame. Return True if the run has completed."""
    snap = latest_snapshot(task_dir)
    finals_path = task_dir / "final_results.json"
    finals_doc = json.loads(finals_path.read_text()) if finals_path.exists() else None
    finals = finals_doc.get("subtask_results") if finals_doc else None

    if snap is None:
        print(f"{DIM}waiting for graph_snapshots/ in {task_dir}…{RESET}")
        return False

    dg = snap["dependency_graph"]
    subtasks = dg.get("subtasks", [])
    agg = dg.get("aggregation")
    task_text = snap.get("task_text") or (finals_doc or {}).get("task_text") or ""
    now = time.time()

    init = task_dir / "graph_snapshots" / "dependency_graph_000_initial.json"
    start_mtime = init.stat().st_mtime if init.exists() else now
    elapsed = now - start_mtime
    nsnaps = snapshot_count(task_dir)

    out = []
    out.append(f"{BOLD}{CYAN}MACU live monitor{RESET}  {DIM}{task_dir.name}{RESET}")
    out.append(f"{DIM}task:{RESET} {truncate(task_text, 96)}")
    head = f"{DIM}elapsed{RESET} {fmt_age(elapsed)}   {DIM}replans{RESET} {max(0, nsnaps - 1)}   {DIM}latest{RESET} {snap.get('replan_label', '?')}"
    if finals_doc is not None:
        head += f"   {GREEN}{BOLD}COMPLETE{RESET}"
    out.append(head)
    out.append(f"{DIM}{'─' * 92}{RESET}")
    out.append(f"  {'STATE':<9}{'SUBAGENT':<26}{'STEPS':>6}  {'ACTIVITY':>8}  ACTION")

    rows = topo_order(subtasks)
    if agg:
        rows = rows + [agg]
    for st in rows:
        sid = st["id"]
        prog = subtask_progress(task_dir, sid)
        state = classify(sid, prog, finals, now, stale)
        color, glyph, word = ICON[state]
        label = truncate(st.get("description") or sid, 24)
        steps = str(prog["steps"]) if prog["steps"] else ("-" if state == "PENDING" else "0")
        age = fmt_age(now - prog["last_mtime"]) if prog["last_mtime"] else "--"
        action = truncate(prog["last_action"], 34) if prog["last_action"] else ""
        deps = st.get("dependencies") or []
        dep_note = f"{DIM} ⤺ {','.join(deps)}{RESET}" if deps else ""
        out.append(
            f"  {color}{glyph} {word}{RESET} {label:<25}{steps:>6}  {age:>8}  {DIM}{action}{RESET}{dep_note}"
        )

    if finals_doc is not None:
        out.append(f"{DIM}{'─' * 92}{RESET}")
        resp = (finals_doc.get("final_response") or "").strip()
        cost = finals_doc.get("total_cost_usd")
        dur = finals_doc.get("total_duration_seconds")
        meta = []
        if dur is not None:
            meta.append(f"{fmt_age(float(dur))} wall")
        if cost is not None:
            meta.append(f"${cost}")
        out.append(f"{BOLD}{GREEN}Final answer{RESET}  {DIM}{'  '.join(meta)}{RESET}")
        for line in (truncate(resp, 88 * 6).split(". ")):
            if line.strip():
                out.append(f"  {line.strip()}")

    sys.stdout.write("\033[2J\033[H")  # clear + home
    sys.stdout.write("\n".join(out) + "\n")
    sys.stdout.flush()
    return finals_doc is not None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="MACU result-dir or inner task dir")
    ap.add_argument("-i", "--interval", type=float, default=2.0, help="refresh seconds (default 2)")
    ap.add_argument("--stale", type=float, default=20.0,
                    help="a subagent is RUNNING if a file changed within this many seconds (default 20)")
    ap.add_argument("--once", action="store_true", help="render a single frame and exit")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        ap.error(f"run_dir does not exist: {run_dir}")

    # Wait for the run to create its task dir.
    task_dir = None
    while task_dir is None:
        try:
            task_dir = find_task_dir(run_dir)
        except FileNotFoundError as e:
            if args.once:
                ap.error(str(e))
            print(f"{DIM}{e} — polling…{RESET}")
            time.sleep(args.interval)

    if args.once:
        render(task_dir, args.stale)
        return

    try:
        while True:
            done = render(task_dir, args.stale)
            if done:
                print(f"\n{DIM}run complete — exiting.{RESET}")
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print(f"\n{DIM}monitor stopped.{RESET}")


if __name__ == "__main__":
    main()
