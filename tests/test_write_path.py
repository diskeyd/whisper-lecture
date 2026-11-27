"""transcribe_file's write path: Raw frontmatter for a matched course, and a metadata error
never costs the finished transcript. mlx is stubbed; synthetic text only."""

import sys
import types
from pathlib import Path

import pytest

sys.modules.setdefault("mlx_whisper", types.ModuleType("mlx_whisper"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import raw_frontmatter
from textnorm import split_raw

import transcribe_whisper as tw

SEGMENTS = [{"start": float(i * 20), "end": float(i * 20 + 15), "text": f"문장 {i} 입니다"} for i in range(30)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(tw, "FILES_ROOT", tmp_path / "raw")
    monkeypatch.setattr(tw, "REVIEW_ROOT", tmp_path / "review")
    monkeypatch.setattr(tw, "MOC_SECURITY", tmp_path / "MOC-Security.md")
    monkeypatch.setattr(tw, "MAIN_VAULT_ROOT", tmp_path / "main")
    monkeypatch.setattr(tw, "get_duration", lambda p: 600.0)
    monkeypatch.setattr(tw, "send_notification", lambda *a: None)
    monkeypatch.setattr(tw, "record_run", lambda e: None)
    monkeypatch.setattr(tw, "load_spelling_map", lambda c=None: [])
    monkeypatch.setattr(
        tw.mlx_whisper, "transcribe", lambda *a, **k: {"segments": [dict(s) for s in SEGMENTS]},
        raising=False,
    )
    return tmp_path


def run(path):
    return tw.transcribe_file(path, language="ko", upload=False)


def test_matched_course_gets_frontmatter_over_the_unchanged_body(env):
    audio = env / "260901 암호학w1-1.m4a"
    audio.write_bytes(b"")
    ok, _ = run(audio)
    out = env / "raw" / "201.74 암호학" / "260901 암호학w1-1.md"
    head, body = split_raw(out.read_text(encoding="utf-8"))
    assert ok and head.endswith("---\n## Original Content\n\n")
    assert body == tw.clean_and_group_segments([dict(s) for s in SEGMENTS])
    assert 'collectionPurpose: "미정"' in head and "mainVaultRelated: []" in head


def test_metadata_error_still_writes_the_bare_transcript(env, monkeypatch, capsys):
    def boom(*a, **k):
        raise ValueError("moc broken")

    monkeypatch.setattr(raw_frontmatter, "wrap", boom)
    audio = env / "260901 암호학w1-2.m4a"
    audio.write_bytes(b"")
    ok, _ = run(audio)
    text = (env / "raw" / "201.74 암호학" / "260901 암호학w1-2.md").read_text(encoding="utf-8")
    assert ok and text.startswith("**0:00 - ")
    assert "Raw frontmatter 생략(moc broken)" in capsys.readouterr().out


def test_unmatched_course_is_written_bare_next_to_the_input(env):
    audio = env / "회의 녹음.m4a"
    audio.write_bytes(b"")
    run(audio)
    assert (env / "회의 녹음.md").read_text(encoding="utf-8").startswith("**0:00 - ")
