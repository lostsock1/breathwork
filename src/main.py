"""Breathwork v2 CLI.

Subcommands:
  init                  Create v2 DB schema and seed default techniques.
  pairs                 Scan clips/ for .mp3+.vtt pairs (no DB writes).
  ingest                Run the full pipeline: LLM analyze -> audio -> cross-validate -> store.
  status                Show per-file processing state + DB counts.
  sessions              List sessions (one row per analyzed pair).
  session ID            Show one session, its sections, intended round pattern, validations, terms.
  sections --session ID Per-section timeline of one session.
  rhythm --session ID   Rhythm analysis for one session.
  validations --session ID  Audio cross-checks for one session.
  terms                 List pending (LLM-emitted, not-yet-approved) terms.
  approve-term TERM SYMBOL NAME    Approve a term.
  reject-term TERM      Reject a term.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from db import BreathworkDatabase
from ingest import Ingestor
from llm_transport import (
    InMemoryTransport,
    SubprocessTransport,
    TransportError,
    transport_from_args,
)
from pairing import PairScanner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "data" / "breathwork.sqlite"
DEFAULT_PROGRESS = PROJECT_ROOT / "data" / "progress.json"
DEFAULT_CLIPS = PROJECT_ROOT / "clips"
DEFAULT_LLM_TIMEOUT = 600


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Breathwork pattern ingestor — LLM-driven structured analysis",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB))
    parser.add_argument("--clips", default=str(DEFAULT_CLIPS))
    parser.add_argument("--progress", default=str(DEFAULT_PROGRESS))
    sub = parser.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init", help="create v2 schema + launch web viewer")
    init_p.add_argument("--host", default="127.0.0.1")
    init_p.add_argument("--port", type=int, default=8788)
    init_p.add_argument(
        "--no-serve", action="store_true",
        help="Init DB only; do not start the web viewer",
    )
    init_p.add_argument(
        "--llm-cmd", default=None,
        help="Shell command for LLM. Default: $BREATHWORK_LLM_CMD or built-in opencode fallback",
    )
    init_p.add_argument(
        "--prompt-mode", default=None, choices=["stdin", "arg"],
        help="Prompt delivery mode: 'stdin' (pipe) or 'arg' (positional). Auto-detected if omitted.",
    )
    sub.add_parser("pairs", help="scan clips/ for .mp3+.vtt pairs")

    serve_p = sub.add_parser("serve", help="launch the session viewer web app")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8788)
    serve_p.add_argument(
        "--llm-cmd", default=None,
        help="Shell command for LLM. Default: $BREATHWORK_LLM_CMD or built-in opencode fallback",
    )
    serve_p.add_argument(
        "--prompt-mode", default=None, choices=["stdin", "arg"],
        help="Prompt delivery mode: 'stdin' (pipe) or 'arg' (positional). Auto-detected if omitted.",
    )

    ingest_p = sub.add_parser("ingest", help="run the full pipeline")
    ingest_p.add_argument(
        "--llm-cmd",
        default=None,
        help="Shell command for LLM analysis. "
             "Default: $BREATHWORK_LLM_CMD",
    )
    ingest_p.add_argument(
        "--prompt-mode",
        default=None,
        choices=["stdin", "arg"],
        help="How to deliver the prompt: 'stdin' (pipe) or 'arg' (positional arg). "
             "Auto-detected from command if omitted.",
    )
    ingest_p.add_argument(
        "--llm-timeout",
        type=int,
        default=DEFAULT_LLM_TIMEOUT,
        help=f"Subprocess timeout in seconds (default: {DEFAULT_LLM_TIMEOUT})",
    )
    ingest_p.add_argument("--force", action="store_true")

    sub.add_parser("status")
    sub.add_parser("sessions")

    session_p = sub.add_parser("session", help="full detail for one session")
    session_p.add_argument("id", type=int)

    sections_p = sub.add_parser("sections")
    sections_p.add_argument("--session", type=int, required=True)

    rhythm_p = sub.add_parser("rhythm")
    rhythm_p.add_argument("--session", type=int, required=True)

    val_p = sub.add_parser("validations")
    val_p.add_argument("--session", type=int, required=True)

    sub.add_parser("terms")

    approve_p = sub.add_parser("approve-term")
    approve_p.add_argument("term")
    approve_p.add_argument("symbol")
    approve_p.add_argument("name")
    approve_p.add_argument("--description", default="")
    approve_p.add_argument("--type", default="technique")

    reject_p = sub.add_parser("reject-term")
    reject_p.add_argument("term")

    args = parser.parse_args(argv)

    Path(args.clips).mkdir(parents=True, exist_ok=True)
    Path(args.progress).parent.mkdir(parents=True, exist_ok=True)

    db = BreathworkDatabase(args.db)
    try:
        db.init_schema()
        db.init_default_techniques()
        return _dispatch(args, db)
    finally:
        db.close()


def _dispatch(args: argparse.Namespace, db: BreathworkDatabase) -> int:
    if args.command == "init":
        print(f"Initialized database: {args.db}")
        print(f"Drop MP3+VTT pairs into: {args.clips}")
        if args.no_serve:
            return 0
        print(f"Launching web viewer at http://{args.host}:{args.port}")
        from webserver import run as run_server
        run_server(
            Path(args.db),
            host=args.host,
            port=args.port,
            clips_dir=Path(args.clips),
            progress_path=Path(args.progress),
            llm_cmd=args.llm_cmd,
            prompt_mode=args.prompt_mode,
        )
        return 0

    if args.command == "serve":
        from webserver import run as run_server
        run_server(
            Path(args.db),
            host=args.host,
            port=args.port,
            clips_dir=Path(args.clips),
            progress_path=Path(args.progress),
            llm_cmd=args.llm_cmd,
            prompt_mode=args.prompt_mode,
        )
        return 0

    if args.command == "pairs":
        scan = PairScanner(Path(args.clips)).scan()
        print(json.dumps({
            "pairs": [
                {"basename": p.basename, "audio": str(p.audio_path), "vtt": str(p.vtt_path)}
                for p in scan.pairs
            ],
            "missing": [
                {"basename": m.basename, "has_audio": m.audio_path is not None, "has_vtt": m.vtt_path is not None}
                for m in scan.missing
            ],
        }, indent=2))
        return 0

    if args.command == "ingest":
        try:
            transport = transport_from_args(
                args.llm_cmd, timeout_seconds=args.llm_timeout,
                use_default=True, prompt_mode=args.prompt_mode,
                failure_log_dir=PROJECT_ROOT / "data" / "llm-failures",
            )
        except TransportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        ingestor = Ingestor(db, args.clips, args.progress, transport)
        result = ingestor.ingest(force=args.force)
        print(json.dumps(result, indent=2))
        return 0 if result["failed"] == 0 else 1

    if args.command == "status":
        ingestor_status = _load_progress_summary(args.progress)
        print(json.dumps(
            {"progress": ingestor_status, "database": db.counts()},
            indent=2,
        ))
        return 0

    if args.command == "sessions":
        print(json.dumps(db.list_sessions(), indent=2, default=str))
        return 0

    if args.command == "session":
        session = db.get_session(args.id)
        if not session:
            print(f"session {args.id} not found", file=sys.stderr)
            return 1
        payload = {
            "session": session,
            "intended_round_pattern": db.list_round_pattern(args.id),
            "sections": db.list_sections(args.id),
            "validations": db.list_validations(args.id),
            "terms": db.list_session_terms(args.id),
            "rhythm": db.get_rhythm_analysis(args.id),
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if args.command == "sections":
        print(json.dumps(db.list_sections(args.session), indent=2, default=str))
        return 0

    if args.command == "rhythm":
        result = db.get_rhythm_analysis(args.session)
        if result is None:
            print(f"no rhythm analysis for session {args.session}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, default=str))
        return 0

    if args.command == "validations":
        print(json.dumps(db.list_validations(args.session), indent=2, default=str))
        return 0

    if args.command == "terms":
        print(json.dumps(db.pending_terms(), indent=2, default=str))
        return 0

    if args.command == "approve-term":
        db.approve_term(args.term, args.symbol, args.name, args.description, args.type)
        print(f"approved: {args.term} -> {args.symbol}")
        return 0

    if args.command == "reject-term":
        db.reject_term(args.term)
        print(f"rejected: {args.term}")
        return 0

    print(f"unknown command: {args.command}", file=sys.stderr)
    return 2


def _load_progress_summary(progress_path: str) -> dict:
    from progress import ProgressTracker
    return ProgressTracker(progress_path).summary()


if __name__ == "__main__":
    sys.exit(main())
