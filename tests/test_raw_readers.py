"""Readers strip a satellite Raw frontmatter: textnorm.read_body/blocks/load_body and fix_terms.

Synthetic text only — no lecture content.
"""

import sys

import fix_terms
from textnorm import blocks, load_body, read_body, split_raw

BODY = "**0:00 - 1:00**\n세커먼트를 보냅니다.\n\n**1:00 - 2:00**\n다음 블록\n"
HEAD = (
    '---\ntype: raw-source\ndescription: "세커먼트를 설명하는 머리말"\n'
    "status: ingested\n---\n## Original Content\n\n"
)
# A Clova export that keeps its frontmatter: an agent-written upper section sits between
# the frontmatter and the heading, and the verbatim text has no one-minute block headers.
CLOVA = (
    "---\ntype: raw-source\n---\n> 원문: 세커먼트를 다룬 요약\n\n## Original Content\n\n"
    "참석자 1 00:00\n세커먼트를 봅니다.\n"
)


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_read_body_is_a_no_op_on_bare_files(tmp_path):
    assert read_body(write(tmp_path, "bare.md", BODY)) == BODY
    assert split_raw(BODY) == ("", BODY)


def test_frontmatter_file_reads_like_the_bare_file(tmp_path):
    bare, fm = write(tmp_path, "bare.md", BODY), write(tmp_path, "fm.md", HEAD + BODY)
    assert read_body(fm) == BODY
    assert blocks(fm) == blocks(bare) == [("0:00", "세커먼트를 보냅니다."), ("1:00", "다음 블록")]
    assert load_body(fm) == load_body(bare)
    assert "머리말" not in load_body(fm)


def test_upper_section_goes_with_the_head(tmp_path):
    body = read_body(write(tmp_path, "clova.md", CLOVA))
    assert body == "참석자 1 00:00\n세커먼트를 봅니다.\n"


def test_frontmatter_without_heading_is_stripped_too(tmp_path):
    p = write(tmp_path, "old.md", "---\ntype: raw-source\n---\n" + BODY)
    assert read_body(p) == BODY


def run_fix_terms(monkeypatch, *args):
    monkeypatch.setattr(fix_terms, "load_mapping", lambda: [("세커먼트", "세그먼트")])
    monkeypatch.setattr(sys, "argv", ["fix_terms.py", *map(str, args)])
    return fix_terms.main()


def test_fix_terms_rewrites_the_body_only(tmp_path, monkeypatch, capsys):
    fm = write(tmp_path, "fm.md", HEAD + BODY)
    bare = write(tmp_path, "bare.md", BODY)
    assert run_fix_terms(monkeypatch, "--write", tmp_path) == 0
    fixed = BODY.replace("세커먼트를", "세그먼트를")
    assert fm.read_text(encoding="utf-8") == HEAD + fixed  # the head is byte-identical
    assert bare.read_text(encoding="utf-8") == fixed
    assert "바꿀 파일 2 개" in capsys.readouterr().out


def test_fix_terms_skips_files_without_block_headers(tmp_path, monkeypatch, capsys):
    clova = write(tmp_path, "clova.md", CLOVA)
    handout = write(tmp_path, "handout.md", "# 강의자료\n세커먼트를 정의한다.\n")
    run_fix_terms(monkeypatch, "--write", tmp_path)
    assert clova.read_text(encoding="utf-8") == CLOVA
    assert handout.read_text(encoding="utf-8") == "# 강의자료\n세커먼트를 정의한다.\n"
    assert "건너뜀 2 개" in capsys.readouterr().out


def test_fix_terms_dry_run_reports_body_context(tmp_path, monkeypatch, capsys):
    fm = write(tmp_path, "fm.md", HEAD + BODY)
    run_fix_terms(monkeypatch, fm)
    out = capsys.readouterr().out
    assert fm.read_text(encoding="utf-8") == HEAD + BODY
    assert "fm.md  0:00 …" in out and "세커먼트를 보냅니다" in out and "머리말" not in out
