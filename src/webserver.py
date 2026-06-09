"""Breathwork session viewer — stdlib-only HTTP server.

Serves a single-page app at `/` and a small JSON API + audio streaming. The
client knows the full timeline up front and drives all real-time state from
the audio element's current playback position — there is no server-pushed
state, no websockets.

Routes:
  GET /                         -> static/index.html
  GET /static/<file>            -> static asset
  GET /api/sessions             -> list of sessions (summary rows)
  GET /api/session/<id>         -> full session bundle
  GET /api/session/<id>/waveform?buckets=N
                                -> downsampled RMS envelope for visual timeline
  GET /api/audio/<file_pair_id> -> MP3 with HTTP Range support
  POST /api/ingest              -> trigger ingest pipeline (force optional)
  GET  /api/ingest/status       -> poll ingest progress
  DELETE /api/session/<id>      -> delete a session
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


log = logging.getLogger(__name__)


STATIC_DIR = Path(__file__).resolve().parent / "static"


def _read_log_tail(lines: int = 20) -> str:
    """Read last N lines of the server log if it exists."""
    import os
    log_path = os.environ.get("BREATHWORK_SERVER_LOG", "")
    if not log_path:
        return "(no log file configured)"
    try:
        with open(log_path) as f:
            all_lines = f.readlines()
            return "".join(all_lines[-lines:])
    except Exception:
        return "(could not read log)"


# ── Background ingest manager ──────────────────────────────────────


@dataclass
class PairProgress:
    """Per-pair progress within an ingest run."""
    basename: str = ""
    stage: str = "pending"       # pending | audio | llm | analyze | persist | done | failed | skipped
    detail: str = ""
    error: str = ""


@dataclass
class IngestState:
    running: bool = False
    force: bool = False
    stage: str = "idle"
    detail: str = ""
    max_workers: int = 4
    total_pairs: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)
    pairs: list[PairProgress] = field(default_factory=list)
    started_at: float | None = None
    finished_at: float | None = None
    # Detailed log fields
    transport_cmd: str = ""
    prompt_size_bytes: int = 0
    subprocess_pid: int | None = None
    stderr_tail: str = ""


class IngestManager:
    """Runs the ingest pipeline in a background thread and exposes progress."""

    def __init__(
        self,
        db_path: Path,
        clips_dir: Path,
        progress_path: Path,
        *,
        llm_cmd: str | None = None,
        prompt_mode: str | None = None,
    ) -> None:
        self.db_path = db_path
        self.clips_dir = clips_dir
        self.progress_path = progress_path
        self.llm_cmd = llm_cmd
        self.prompt_mode = prompt_mode
        self.state = IngestState()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None

    def start(self, *, force: bool = False, max_workers: int = 4) -> dict[str, Any]:
        with self._lock:
            if self.state.running:
                return {"ok": False, "error": "Ingest already running"}
            self.state = IngestState(
                running=True, force=force, stage="starting",
                max_workers=max_workers,
                started_at=__import__("time").time(),
            )
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return {"ok": True, "message": "Ingest started"}

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if not self.state.running:
                return {"ok": False, "error": "No ingest running"}
            if self._cancel_event:
                self._cancel_event.set()
            self.state.stage = "done"
            self.state.running = False
            self.state.finished_at = __import__("time").time()
        return {"ok": True, "message": "Cancel requested"}

    def status(self) -> dict[str, Any]:
        with self._lock:
            s = self.state
            elapsed = 0.0
            if s.started_at is not None:
                elapsed = __import__("time").time() - s.started_at
            pairs_json = [
                {"basename": p.basename, "stage": p.stage, "detail": p.detail, "error": p.error}
                for p in s.pairs
            ]
            return {
                "running": s.running,
                "force": s.force,
                "stage": s.stage,
                "detail": s.detail,
                "max_workers": s.max_workers,
                "total_pairs": s.total_pairs,
                "processed": s.processed,
                "skipped": s.skipped,
                "failed": s.failed,
                "errors": list(s.errors),
                "pairs": pairs_json,
                "started_at": s.started_at,
                "elapsed_seconds": round(elapsed, 1),
                "finished_at": s.finished_at,
                "transport_cmd": s.transport_cmd,
                "prompt_size_bytes": s.prompt_size_bytes,
                "subprocess_pid": s.subprocess_pid,
                "stderr_tail": s.stderr_tail[-500:] if s.stderr_tail else "",
            }

    def log(self) -> dict[str, Any]:
        """Detailed log including any stderr from the LLM subprocess."""
        return self.status()

    def _run(self) -> None:
        try:
            # Late imports so the server module loads fast.
            from db import BreathworkDatabase
            from ingest import Ingestor
            from llm_transport import transport_from_args

            with self._lock:
                self.state.stage = "scanning"
                self._cancel_event = threading.Event()

            transport = transport_from_args(
                llm_cmd=self.llm_cmd, use_default=True,
                prompt_mode=self.prompt_mode,
                failure_log_dir=self.db_path.parent / "llm-failures",
            )
            db = BreathworkDatabase(self.db_path)
            try:
                ingestor = Ingestor(
                    db=db,
                    clips_dir=self.clips_dir,
                    progress_path=self.progress_path,
                    transport=transport,
                    max_workers=self.state.max_workers,
                )
                # ── progress callbacks ────────────────────────────
                # Global stage (scanning, done, etc.)
                def _on_global(stage: str, detail: str) -> None:
                    with self._lock:
                        self.state.stage = stage
                        self.state.detail = detail

                # Per-pair progress
                def _on_pair(basename: str, stage: str, detail: str) -> None:
                    with self._lock:
                        for p in self.state.pairs:
                            if p.basename == basename:
                                p.stage = stage
                                p.detail = detail
                                break

                # Pairs discovered after scanning
                def _on_pairs_discovered(pair_names: list[str]) -> None:
                    with self._lock:
                        self.state.total_pairs = len(pair_names)
                        self.state.pairs = [
                            PairProgress(basename=name) for name in pair_names
                        ]

                # Pair completed
                def _on_pair_done(basename: str, outcome: str, error: str = "") -> None:
                    with self._lock:
                        for p in self.state.pairs:
                            if p.basename == basename:
                                p.stage = outcome
                                p.detail = ""
                                p.error = error
                                break

                result = ingestor.ingest(
                    force=self.state.force,
                    on_global=_on_global,
                    on_pair=_on_pair,
                    on_pairs_discovered=_on_pairs_discovered,
                    on_pair_done=_on_pair_done,
                    cancel_event=self._cancel_event,
                )

                with self._lock:
                    self.state.processed = result.get("processed", 0)
                    self.state.skipped = result.get("skipped", 0)
                    self.state.failed = result.get("failed", 0)
                    self.state.errors = result.get("errors", [])
                    self.state.stage = "done"
                    self.state.running = False
                    self.state.finished_at = __import__("time").time()
            finally:
                db.close()
        except Exception as exc:
            with self._lock:
                self.state.stage = "error"
                self.state.running = False
                self.state.errors.append({"stage": "ingest", "error": str(exc)})
                self.state.finished_at = __import__("time").time()


# ── Repository (read-only views for the API) ───────────────────────


class ViewerRepository:
    """Read-only access to the breathwork DB for the viewer.

    Each method opens a short-lived connection so the server stays
    thread-safe under ThreadingHTTPServer.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, file_pair_id, basename, technique_family, technique_name, "
                "intent, intended_rounds, started_at, ended_at, "
                "duration_seconds, llm_model, llm_confidence, canonical_notation, "
                "created_at "
                "FROM sessions ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session_bundle(self, session_id: int) -> dict[str, Any] | None:
        with self._conn() as c:
            session = c.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if session is None:
                return None
            sections = c.execute(
                "SELECT * FROM session_sections WHERE session_id = ? "
                "ORDER BY sort_order",
                (session_id,),
            ).fetchall()
            round_pattern = c.execute(
                "SELECT * FROM intended_round_patterns WHERE session_id = ? "
                "ORDER BY phase_index",
                (session_id,),
            ).fetchall()
            terms = c.execute(
                "SELECT term, definition, symbol FROM session_terms "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
            validations = c.execute(
                "SELECT * FROM audio_validations WHERE session_id = ? "
                "ORDER BY section_index, id",
                (session_id,),
            ).fetchall()
            rhythm = c.execute(
                "SELECT * FROM rhythm_analyses WHERE session_id = ?",
                (session_id,),
            ).fetchone()

        return {
            "session": _row_with_json(dict(session), [
                "posture_cues_json",
                "safety_notes_json",
                "contraindications_json",
            ]),
            "sections": [
                _row_with_json(dict(r), ["modifiers_json", "quoted_cues_json"])
                for r in sections
            ],
            "round_pattern": [
                _row_with_json(dict(r), ["modifiers_json"]) for r in round_pattern
            ],
            "terms": [dict(r) for r in terms],
            "validations": [
                _row_with_json(dict(r), ["expected_json", "observed_json", "flags_json"])
                for r in validations
            ],
            "rhythm": (
                _row_with_json(dict(rhythm), [
                    "phase_rhythms_json",
                    "round_rhythms_json",
                    "session_metrics_json",
                    "section_breakdown_json",
                    "evidence_json",
                ])
                if rhythm
                else None
            ),
        }

    def waveform(self, session_id: int, buckets: int) -> dict[str, Any] | None:
        with self._conn() as c:
            session = c.execute(
                "SELECT file_pair_id, duration_seconds FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if session is None:
                return None
            file_pair_id = int(session["file_pair_id"])
            duration = float(session["duration_seconds"]) or 1.0

            rows = c.execute(
                "SELECT window_start, rms_energy FROM audio_features "
                "WHERE file_pair_id = ? ORDER BY window_start",
                (file_pair_id,),
            ).fetchall()

        if not rows:
            return {"duration": duration, "buckets": 0, "rms": []}

        # Downsample to `buckets` by taking max RMS per bucket (better visual
        # peak detail than mean for waveform glyphs).
        buckets = max(1, min(buckets, 2000))
        bucket_size = duration / buckets
        envelope = [0.0] * buckets
        for row in rows:
            t = float(row["window_start"])
            idx = int(t / bucket_size)
            if 0 <= idx < buckets:
                v = float(row["rms_energy"])
                if v > envelope[idx]:
                    envelope[idx] = v
        return {
            "duration": duration,
            "buckets": buckets,
            "rms": [round(v, 5) for v in envelope],
        }

    def audio_path(self, file_pair_id: int) -> Path | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT audio_path FROM file_pairs WHERE id = ?", (file_pair_id,)
            ).fetchone()
        if row is None:
            return None
        path = Path(row["audio_path"])
        return path if path.exists() else None


def _row_with_json(row: dict[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    """Decode each *keys* JSON-encoded column. Adds the decoded value under
    the suffix-stripped key and removes the raw `_json` column from the
    response. On parse error, the decoded slot gets the raw string."""
    for k in keys:
        raw = row.pop(k, None)
        target = k.removesuffix("_json")
        if raw is None or raw == "":
            row[target] = None
            continue
        try:
            row[target] = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            row[target] = raw
    return row


# ── HTTP handler ───────────────────────────────────────────────────


class _Handler(BaseHTTPRequestHandler):
    server_version = "Breathwork/3"
    repo: ViewerRepository  # set by factory below
    ingest_mgr: IngestManager | None = None  # set by factory
    db_path: Path | None = None  # for direct DB access (delete)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if log.isEnabledFor(logging.INFO):
            log.info("%s - %s", self.address_string(), format % args)

    # ── Routing ────────────────────────────────────────────────

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._route_get()
        except BrokenPipeError:
            pass
        except Exception as exc:  # noqa: BLE001
            log.exception("error handling %s", self.path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._route_post()
        except Exception as exc:  # noqa: BLE001
            log.exception("error handling POST %s", self.path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            self._route_delete()
        except Exception as exc:  # noqa: BLE001
            log.exception("error handling DELETE %s", self.path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _route_get(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return
        if path == "/api/sessions":
            self._send_json(self.repo.list_sessions())
            return
        if path == "/api/ingest/status":
            self._serve_ingest_status()
            return
        if path == "/api/ingest/log":
            self._serve_ingest_log()
            return
        if path.startswith("/api/session/"):
            tail = path[len("/api/session/"):]
            if "/" in tail:
                sid_str, rest = tail.split("/", 1)
                if rest == "waveform":
                    self._serve_waveform(sid_str, query)
                    return
            else:
                self._serve_session(tail)
                return
        if path.startswith("/api/audio/"):
            self._serve_audio(path[len("/api/audio/"):])
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"not found: {path}")

    def _route_post(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/ingest":
            self._handle_ingest()
            return
        if path == "/api/ingest/abort":
            self._handle_ingest_abort()
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"not found: {path}")

    def _route_delete(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/session/"):
            sid_str = path[len("/api/session/"):]
            self._handle_delete_session(sid_str)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"not found: {path}")

    # ── Handlers ──────────────────────────────────────────────

    def _serve_static(self, rel: str) -> None:
        target = (STATIC_DIR / rel).resolve()
        try:
            target.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_error_json(HTTPStatus.FORBIDDEN, "forbidden")
            return
        if not target.exists() or not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, f"static asset missing: {rel}")
            return
        content_type, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(data)

    def _serve_session(self, sid_str: str) -> None:
        try:
            sid = int(sid_str)
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid session id")
            return
        data = self.repo.get_session_bundle(sid)
        if data is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"no session {sid}")
            return
        self._send_json(data)

    def _serve_ingest_status(self) -> None:
        if self.ingest_mgr is None:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, "ingest not available")
            return
        self._send_json(self.ingest_mgr.status())

    def _serve_ingest_log(self) -> None:
        """Detailed log: status + live subprocess info for debugging stuck runs."""
        if self.ingest_mgr is None:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, "ingest not available")
            return
        base = self.ingest_mgr.status()

        # Gather live subprocess info
        pid = base.get("subprocess_pid")
        import subprocess
        try:
            import time
            if pid:
                proc = subprocess.run(
                    ["ps", "-o", "pid,cputime,etime,rss,command", "-p", str(pid)],
                    capture_output=True, text=True, timeout=3,
                )
                base["ps_output"] = proc.stdout.strip()
                # Try to grab any partial output from the LLM
                base["server_log_tail"] = _read_log_tail()
                base["wall_clock"] = time.strftime("%H:%M:%S")
        except Exception:
            base["ps_output"] = "(could not read process info)"

        self._send_json(base)

    def _handle_ingest(self) -> None:
        if self.ingest_mgr is None:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, "ingest not available")
            return

        body = self._read_body()
        force = False
        max_workers = 4
        if body:
            try:
                payload = json.loads(body)
                force = bool(payload.get("force", False))
                max_workers = max(1, min(8, int(payload.get("max_workers", 4))))
            except (json.JSONDecodeError, ValueError):
                pass

        result = self.ingest_mgr.start(force=force, max_workers=max_workers)
        status_code = HTTPStatus.OK if result.get("ok") else HTTPStatus.CONFLICT
        self._send_json(result, status=status_code)

    def _handle_ingest_abort(self) -> None:
        if self.ingest_mgr is None:
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, "ingest not available")
            return
        result = self.ingest_mgr.cancel()
        status_code = HTTPStatus.OK if result.get("ok") else HTTPStatus.CONFLICT
        self._send_json(result, status=status_code)

    def _handle_delete_session(self, sid_str: str) -> None:
        try:
            sid = int(sid_str)
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid session id")
            return
        if self.db_path is None:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "db_path not configured")
            return

        try:
            from db import BreathworkDatabase
            db = BreathworkDatabase(self.db_path)
            try:
                deleted = db.delete_session(sid)
                if deleted:
                    self._send_json({"ok": True, "deleted": sid})
                else:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"no session {sid}")
            finally:
                db.close()
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))

    def _read_body(self) -> str:
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return ""
        return self.rfile.read(length).decode("utf-8")

    def _serve_waveform(self, sid_str: str, query: dict[str, list[str]]) -> None:
        try:
            sid = int(sid_str)
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid session id")
            return
        buckets = 600
        if "buckets" in query and query["buckets"]:
            try:
                buckets = int(query["buckets"][0])
            except ValueError:
                buckets = 600
        data = self.repo.waveform(sid, buckets)
        if data is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"no session {sid}")
            return
        self._send_json(data)

    def _serve_audio(self, fpid_str: str) -> None:
        try:
            fpid = int(fpid_str)
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid file pair id")
            return
        audio_path = self.repo.audio_path(fpid)
        if audio_path is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, "audio not found")
            return
        self._serve_range_file(audio_path, "audio/mpeg")

    # ── Range-aware file serving ──────────────────────────────

    def _serve_range_file(self, path: Path, content_type: str) -> None:
        size = path.stat().st_size
        range_header = self.headers.get("Range")

        if range_header and range_header.startswith("bytes="):
            spec = range_header[len("bytes="):].split(",", 1)[0]
            try:
                start_s, end_s = spec.split("-", 1)
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
            except ValueError:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            if start >= size or start < 0:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            end = min(end, size - 1)
            length = end - start + 1

            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self._stream_range(path, start, length)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self._stream_range(path, 0, size)

    def _stream_range(self, path: Path, start: int, length: int) -> None:
        with path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    # ── Response helpers ──────────────────────────────────────

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


# ── Public entry points ────────────────────────────────────────────


def make_server(
    repo: ViewerRepository,
    host: str = "127.0.0.1",
    port: int = 8788,
    *,
    ingest_mgr: IngestManager | None = None,
    db_path: Path | None = None,
) -> ThreadingHTTPServer:
    handler_cls = type("BoundHandler", (_Handler,), {
        "repo": repo,
        "ingest_mgr": ingest_mgr,
        "db_path": db_path,
    })
    return ThreadingHTTPServer((host, port), handler_cls)


def run(
    db_path: Path,
    host: str = "127.0.0.1",
    port: int = 8788,
    *,
    clips_dir: Path | None = None,
    progress_path: Path | None = None,
    llm_cmd: str | None = None,
    prompt_mode: str | None = None,
) -> None:
    repo = ViewerRepository(db_path)

    ingest_mgr = None
    if clips_dir and progress_path and clips_dir.exists() and progress_path.parent.exists():
        ingest_mgr = IngestManager(
            db_path=db_path,
            clips_dir=clips_dir,
            progress_path=progress_path,
            llm_cmd=llm_cmd,
            prompt_mode=prompt_mode,
        )

    server = make_server(repo, host=host, port=port, ingest_mgr=ingest_mgr, db_path=db_path)
    features = ["viewer"]
    if ingest_mgr:
        features.append("ingest")
    print(f"breathwork viewer running on http://{host}:{port}  ({', '.join(features)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
