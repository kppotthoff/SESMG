"""
Minimaler Run-Logger fuer das Benders-Prototyping.

Schreibt pro Lauf eine JSON-Zeile in ``runs.jsonl`` und pro
Benders-Iteration eine Zeile in ``iterations.jsonl`` (verknuepft ueber
``run_id``). Auswertung z. B. mit ``pandas.read_json(path, lines=True)``.
"""
import json
import platform
import secrets
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def _git_info(repo_dir: Path) -> dict:
    """Kurzer Commit-Hash und ob uncommittete Aenderungen existieren."""
    try:
        def git(*args):
            return subprocess.run(
                ["git", *args], cwd=repo_dir, capture_output=True,
                text=True, check=True).stdout.strip()
        return {"commit": git("rev-parse", "--short", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty": None}


def _to_jsonable(obj):
    """Fallback fuer numpy-/Pyomo-Zahlen, Pfade, Enums usw."""
    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)


class RunLogger:
    def __init__(self, out_dir, repo_dir="."):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.repo_dir = Path(repo_dir)
        self.record = None
        self._t0 = None

    # ------------------------------------------------------------------
    def start_run(self, run_type: str, model: str, notes: str = "",
                  **meta) -> str:
        # Notebook-Fall: vorheriger Lauf wurde nie beendet (Zelle abgebrochen)
        if self.record is not None:
            self.finish("abandoned")
        now = datetime.now(timezone.utc)
        run_id = f"{now:%Y%m%d-%H%M%S}_{secrets.token_hex(3)}"
        self.record = {
            "run_id": run_id,
            "start_utc": now.isoformat(timespec="seconds"),
            "run_type": run_type,
            "model": model,
            "notes": notes,
            "host": platform.node(),
            "git": _git_info(self.repo_dir),
            "times": {},
            **meta,
        }
        self._t0 = time.perf_counter()
        return run_id

    @contextmanager
    def timer(self, name: str):
        """Misst die Dauer des Blocks und speichert sie unter times[name]."""
        t = time.perf_counter()
        try:
            yield
        finally:
            self.record["times"][name] = time.perf_counter() - t

    def update(self, **fields):
        self.record.update(fields)

    def solver_logfile(self) -> str:
        return str(self.out_dir / f"{self.record['run_id']}_solver.log")

    def log_iteration(self, **fields):
        self._append("iterations.jsonl",
                     {"run_id": self.record["run_id"], **fields})

    def finish(self, status: str = None):
        self.record["status"] = status or self.record.get("status", "ok")
        # Wanduhrzeit von start_run bis finish; im Notebook inkl. Leerlauf
        # zwischen den Zellen -> fuer Auswertungen die Timer nutzen
        self.record["wall_clock"] = time.perf_counter() - self._t0
        self._append("runs.jsonl", self.record)
        self.record = None

    # ------------------------------------------------------------------
    @contextmanager
    def run(self, run_type: str, model: str, **meta):
        """start_run + finish; protokolliert auch Abbrueche und Fehler."""
        self.start_run(run_type, model, **meta)
        try:
            yield self
        except KeyboardInterrupt:
            self.finish("interrupted")
            raise
        except Exception as err:
            self.update(error=repr(err))
            self.finish("failed")
            raise
        else:
            self.finish()

    def _append(self, filename: str, data: dict):
        with open(self.out_dir / filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, default=_to_jsonable,
                               ensure_ascii=False) + "\n")
