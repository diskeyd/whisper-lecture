"""gwscli glue: error text, Drive search paging, title queries, upload outcomes.

gwscli output shapes were measured live on 2026-11-30 (gwscli 1.0.6). Its guide
warns the schemas may change without notice, so these pin what the code expects.
"""

import io
import json
import subprocess
import sys
import types
import unicodedata
from pathlib import Path

import pytest

# Runs on its own too: stub mlx (transcribe_whisper exits without it) and put the
# repo root on sys.path, as test_plan.py does.
sys.modules.setdefault("mlx_whisper", types.ModuleType("mlx_whisper"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fetch

import transcribe_whisper as tw

# ─── stdin is closed for every CLI call ──────────────────────────────────────
# gwscli waits on stdin for approval on sensitive actions; an open stdin would
# hang an unattended upload until the timeout (up to 1800 s in fetch).


def _record_run(seen):
    def run(cmd, **kw):
        seen.append(kw)
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    return run


def test_run_cli_closes_stdin(monkeypatch):
    seen = []
    monkeypatch.setattr(tw.subprocess, "run", _record_run(seen))
    tw.run_cli(["gwscli", "auth", "status"], 5)
    assert seen[0]["stdin"] is subprocess.DEVNULL


def test_fetch_gwscli_closes_stdin(monkeypatch):
    seen = []
    monkeypatch.setattr(fetch.subprocess, "run", _record_run(seen))
    fetch.gwscli(["drive", "list_recent_files"])
    assert seen[0]["stdin"] is subprocess.DEVNULL


# ─── auth error detection and re-login ───────────────────────────────────────


@pytest.mark.parametrize(
    "message",
    [
        "Error: no valid refresh token found",
        "no OAuth client credentials configured; run 'gwscli auth setup …'",
        "Request had insufficient authentication scopes.",
        "failed to get token: oauth2: invalid_grant",
    ],
)
def test_gwscli_auth_failures_are_recognised(message):
    assert tw.looks_like_auth_error(message)


def test_relogin_suggests_gwscli_login_when_not_interactive(monkeypatch, capsys):
    monkeypatch.setattr(tw.sys, "stdin", io.StringIO())  # not a tty
    assert tw.relogin("gwscli", "no valid refresh token found") is False
    assert "gwscli auth login drive" in capsys.readouterr().out

# ─── cli_error_text ───────────────────────────────────────────────────────────


def test_error_text_reads_the_gwscli_json_content():
    err = '{\n  "content": [\n    {"text": "Entity not found.", "type": "text"}\n  ],\n  "isError": true\n}'
    assert tw.cli_error_text(err, 1) == "Entity not found."


def test_error_text_falls_back_to_the_last_line_for_plain_text():
    assert tw.cli_error_text("starting\nerror: boom", 1) == "error: boom"


def test_error_text_survives_empty_and_malformed_output():
    assert tw.cli_error_text("", 3) == "exit 3"
    # content that is not a list must not raise inside the error path
    assert tw.cli_error_text('{"content": 5, "isError": true}', 1) == '{"content": 5, "isError": true}'


# ─── fetch.search_files / title_clause ────────────────────────────────────────


def test_search_files_follows_page_tokens_and_maps_fields(monkeypatch):
    pages = {
        None: {"files": [{"id": "a", "title": "x.m4a", "fileSize": "10"}], "nextPageToken": "t2"},
        "t2": {"files": [{"id": "b", "title": "y.m4a", "fileSize": "20"}]},
    }
    seen = []

    def fake(args):
        token = args[args.index("--pageToken") + 1] if "--pageToken" in args else None
        seen.append(token)
        return json.dumps(pages[token])

    monkeypatch.setattr(fetch, "gwscli", fake)
    got = fetch.search_files("parentId = 'f'")
    assert seen == [None, "t2"]
    assert got == [{"id": "a", "name": "x.m4a", "size": "10"}, {"id": "b", "name": "y.m4a", "size": "20"}]


def test_title_clause_covers_nfc_and_nfd_and_escapes_quotes():
    name = "260902 시스템보안's (2).m4a"
    clause = fetch.title_clause(name)
    assert unicodedata.normalize("NFC", name).replace("'", "\\'") in clause
    assert unicodedata.normalize("NFD", name).replace("'", "\\'") in clause
    assert clause.count("title = ") == 2


def test_title_clause_has_one_term_for_ascii_names():
    assert fetch.title_clause("a.m4a") == "title = 'a.m4a'"


# ─── transcribe_whisper Drive upload ─────────────────────────────────────────


def _cli(responses, calls):
    def run(cmd, timeout):
        calls.append(cmd)
        return responses.pop(0)

    return run


def test_drive_existing_id_queries_the_folder_by_both_spellings(monkeypatch):
    calls = []
    monkeypatch.setattr(tw, "DRIVE_FOLDER_ID", "FOLDER")
    monkeypatch.setattr(tw, "run_cli", _cli([(True, '{"files": [{"id": "z"}]}', "")], calls))
    name = unicodedata.normalize("NFD", "261127 오픈소스플랫폼w13.m4a")
    assert tw.drive_existing_id(name) == "z"
    query = calls[0][calls[0].index("--query") + 1]
    assert query.startswith("parentId = 'FOLDER' and (")
    assert query.count("title = ") == 2


def test_upload_returns_the_new_file_id(monkeypatch, tmp_path):
    calls = []
    p = tmp_path / "a.m4a"
    p.write_bytes(b"x")
    monkeypatch.setattr(tw, "DRIVE_FOLDER_ID", "FOLDER")
    monkeypatch.setattr(tw, "drive_existing_id", lambda name: None)
    monkeypatch.setattr(tw, "run_cli", _cli([(True, '{"id": "new1", "title": "a.m4a"}', "")], calls))
    assert tw.upload_to_drive(p) == ("new1", "업로드")
    cmd = calls[0]
    assert cmd[:3] == ["gwscli", "drive", "create_file"]
    assert cmd[cmd.index("--parentId") + 1] == "FOLDER"
    assert "--disableConversionToGoogleType" in cmd


def test_upload_retries_once_on_5xx(monkeypatch, tmp_path):
    calls = []
    p = tmp_path / "a.m4a"
    p.write_bytes(b"x")
    monkeypatch.setattr(tw, "DRIVE_FOLDER_ID", "FOLDER")
    monkeypatch.setattr(tw, "drive_existing_id", lambda name: None)
    monkeypatch.setattr(tw.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        tw, "run_cli", _cli([(False, "", "HTTP 502 Bad Gateway"), (True, '{"id": "r"}', "")], calls)
    )
    assert tw.upload_to_drive(p) == ("r", "업로드")
    assert len(calls) == 2


def test_upload_reports_the_reason_when_not_an_auth_error(monkeypatch, tmp_path):
    p = tmp_path / "a.m4a"
    p.write_bytes(b"x")
    monkeypatch.setattr(tw, "DRIVE_FOLDER_ID", "FOLDER")
    monkeypatch.setattr(tw, "drive_existing_id", lambda name: None)
    monkeypatch.setattr(tw, "run_cli", _cli([(False, "", "Entity not found.")], []))
    assert tw.upload_to_drive(p) == (None, "Entity not found.")


def test_auth_check_accepts_an_empty_drive(monkeypatch):
    monkeypatch.setattr(tw, "run_cli", lambda cmd, t: (True, "{}", ""))
    assert tw.auth_is_valid("gwscli") is True
    monkeypatch.setattr(tw, "run_cli", lambda cmd, t: (False, "", "no valid refresh token found"))
    assert tw.auth_is_valid("gwscli") is False
