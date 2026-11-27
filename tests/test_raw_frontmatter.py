"""Satellite Raw frontmatter for fresh transcripts (scripts/raw_frontmatter.py).

Synthetic text only — no lecture content.
"""

import unicodedata

import pytest
from raw_frontmatter import course_purpose, merge, render, wrap
from textnorm import split_raw

COURSE = "201.74 암호학"
LONG = "".join(f"**{i}:00 - {i + 1}:00**\n문장 {i} 입니다.\n\n" for i in range(12))  # 24 lines
SHORT = "**0:00 - 1:00**\n한 줄짜리 조각\n"
NOW = "2026-11-27T14:00"
MODEL = "mlx-community/whisper-large-v3-mlx"

MOC = """# MOC

## Raw Sources — 컴파일 대기

| 폴더 (`10. Raw Sources/`) | 도메인 | 기본 수집 목적 |
| ----- | ----- | ----- |
| `201.69 정보보호` | 보안 일반 | 미정 |
| `201.62 시스템보안` | 시스템 | (1) 보안 학습 — 2026-11-23 Supplement 이관 때 정함 |
| `201.74 암호학` | 암호 | (1) 보안 학습 + (2) 전공 CS 기반 |

## Related MOCs

| `201.75 알고리즘` | x | 다른 표의 같은 모양 행 |
"""


def head_of(text):
    return split_raw(text)[0]


def test_render_puts_the_body_unchanged_under_the_heading():
    out = render(COURSE, "261117 암호학w12-1", LONG, NOW, "p", "30. Permanent Notes/201.74 암호학.md", MODEL)
    assert out.endswith("---\n## Original Content\n\n" + LONG)
    head, body = split_raw(out)
    assert body == LONG and head + body == out
    assert head.count("\n") == 25  # the uniform prefix the migration's line-cite remap relies on
    assert "shortSource" not in head
    assert head.count("## Original Content") == 1


def test_render_values_follow_variant_w():
    out = render(COURSE, "x", LONG, NOW, "(1) 보안 학습", "30. Permanent Notes/201.74 암호학.md", MODEL)
    lines = head_of(out).splitlines()
    assert lines[0] == "---" and "\t" not in head_of(out)
    assert lines[3] == (
        'description: "Machine transcript (mlx-whisper large-v3) of the 암호학 recording \'x\', '
        'kept verbatim in 1-minute timestamp blocks; not proofread."'
    )
    assert '  - "암호학 강의자"' in lines
    assert f"model: {MODEL}" in lines and "effort: default" in lines
    assert f'source: "강의 녹음 자동 전사 — transcribe_whisper.py ({MODEL}), 1분 타임스탬프 블록"' in lines
    assert 'collectionPurpose: "(1) 보안 학습"' in lines
    assert (
        '  - "[201.74 암호학](obsidian://advanced-uri?vault=NullSurface&filepath='
        '30.%20Permanent%20Notes%2F201.74%20%EC%95%94%ED%98%B8%ED%95%99.md)"'
    ) in lines
    assert lines[-3:] == ["---", "## Original Content", ""]


def test_render_seminar_speaker_short_body_and_missing_subject_note():
    rel = "30. Permanent Notes/201.19 월간 Obsidian.md"
    head = head_of(render("201.19 월간 Obsidian", "x", SHORT, NOW, "p", rel, MODEL))
    assert '  - "구요한 (CMDSPACE)"' in head
    assert "status: ingested\nshortSource: true\nsource-vault: NullSurface\n" in head
    assert head.count("\n") == 26
    bare = head_of(render("201.19 월간 Obsidian", "x", SHORT, NOW, "p", None, MODEL))
    assert "mainVaultRelated: []\n" in bare and bare.count("\n") == 25


def test_render_escapes_quotes_and_backslashes_and_nfc_stem():
    stem = unicodedata.normalize("NFD", 'a"b\\c 암호학')
    head = head_of(render(COURSE, stem, LONG, NOW, 'say "hi"', None, MODEL))
    assert "recording 'a\\\"b\\\\c 암호학'" in head
    assert 'collectionPurpose: "say \\"hi\\""' in head


def test_render_frontmatter_parses_as_yaml():
    yaml = pytest.importorskip("yaml")
    out = render(COURSE, "x: y", LONG, NOW, "a — b", "30. Permanent Notes/201.74 암호학.md", MODEL)
    fm = yaml.safe_load(out.split("---\n")[1])
    assert fm["type"] == "raw-source" and fm["category"] == "Transcripts"
    assert fm["mainVaultCmds"] == "[[🗿 201 Learning]]"


def test_course_purpose_reads_the_moc_table(tmp_path):
    moc = tmp_path / "MOC-Security.md"
    moc.write_text(MOC, encoding="utf-8")
    assert course_purpose(moc, "201.62 시스템보안") == "(1) 보안 학습"
    assert course_purpose(moc, "201.74 암호학") == "(1) 보안 학습 + (2) 전공 CS 기반"
    assert course_purpose(moc, unicodedata.normalize("NFD", "201.74 암호학")).startswith("(1)")
    assert course_purpose(moc, "201.69 정보보호") == "미정"
    assert course_purpose(moc, "201.75 알고리즘") == "미정"  # a row outside the section
    assert course_purpose(moc, "201.19 월간 Obsidian") == "CMDS 시스템"  # migration fallback
    moc.write_text(
        MOC.replace(
            "| `201.69 정보보호`",
            "| `201.19 월간 Obsidian` | PKM | 5. AI·PKM 시스템 구축 — 월간 Obsidian 강의 전사·자료 보관 |\n"
            "| `201.69 정보보호`",
        ),
        encoding="utf-8",
    )
    assert course_purpose(moc, "201.19 월간 Obsidian") == "5. AI·PKM 시스템 구축"
    assert course_purpose(tmp_path / "missing.md", "201.62 시스템보안") == "미정"


def test_merge_keeps_the_old_head_and_refreshes_dates_and_short_flag():
    old = render(COURSE, "x", SHORT, "2026-11-01T09:00", "내 목적", None, MODEL)
    old = old.replace("  - transcript\n", "  - transcript\n  - 손으로 단 태그\n")
    new = render(COURSE, "x", LONG, NOW, "(1) 보안 학습", None, MODEL)
    out = merge(old, new, NOW)
    head, body = split_raw(out)
    assert body == LONG
    assert 'collectionPurpose: "내 목적"' in head and "손으로 단 태그" in head
    assert f"date modified: {NOW}" in head and "date created: 2026-11-01T09:00" in head
    assert "shortSource" not in head
    back = merge(out, render(COURSE, "x", SHORT, NOW, "p", None, MODEL), NOW)
    assert "status: ingested\nshortSource: true\n" in head_of(back) and back.endswith(SHORT)


def test_merge_over_a_bare_old_transcript_takes_the_new_head():
    new = render(COURSE, "x", LONG, NOW, "p", None, MODEL)
    assert merge(LONG, new, NOW) == new
    assert merge("", new, NOW) == new


def test_wrap_links_the_subject_note_only_when_it_exists(tmp_path):
    vault = tmp_path / "main"
    (vault / "30. Permanent Notes").mkdir(parents=True)
    moc = tmp_path / "MOC-Security.md"
    moc.write_text(MOC, encoding="utf-8")
    out_md = tmp_path / "raw" / "261117 암호학w12-1.md"
    out_md.parent.mkdir()
    kw = {"now": NOW, "moc_path": moc, "main_vault": vault, "model": MODEL}
    assert "mainVaultRelated: []" in wrap(COURSE, out_md, LONG, **kw)
    (vault / "30. Permanent Notes" / f"{COURSE}.md").write_text("x", encoding="utf-8")
    first = wrap(COURSE, out_md, LONG, **kw)
    assert "advanced-uri" in first and 'collectionPurpose: "(1) 보안 학습 + (2) 전공 CS 기반"' in first
    assert "'261117 암호학w12-1'" in first
    out_md.write_text(first.replace("(1) 보안 학습 + (2) 전공 CS 기반", "손으로 고친 목적"), encoding="utf-8")
    again = wrap(COURSE, out_md, SHORT, **kw)
    assert 'collectionPurpose: "손으로 고친 목적"' in again and again.endswith(SHORT)
