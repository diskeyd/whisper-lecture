"""Satellite-vault Raw frontmatter for a fresh lecture transcript.

transcribe_whisper.py calls wrap() just before it writes a transcript into the LLM-Wiki
`10. Raw Sources/<course>/` folder. The vault's Raw layer requires a frontmatter and a
"## Original Content" heading above the verbatim text (2026-11-27 lecture-Raw
normalization, variant W). The migration of the existing transcripts writes the same keys
with the same rules, so a re-transcribed file and a migrated one look alike.

The body is never touched: it goes under the heading exactly as clean_and_group_segments
built it (after the spelling replacement). Readers strip the head again with
textnorm.read_body (this repo) and gate.load_tr (lecture-note skill).

Pure functions, no mlx — so pytest can import this module; transcribe_whisper.py cannot be
imported without its mlx stub.
"""

import re
import unicodedata
import urllib.parse
from pathlib import Path

from textnorm import split_raw

# The 201.19 seminar has one speaker; every other folder is a course with an unrecorded
# instructor, so `author` is a role ("{과목} 강의자").
SPEAKER = {"201.19 월간 Obsidian": "구요한 (CMDSPACE)"}
# Same fallback as the migration when MOC-Security has no usable cell for the course.
FALLBACK_PURPOSE = {"201.19 월간 Obsidian": "CMDS 시스템"}
SHORT_LINES = 20  # fewer non-empty lines than this → shortSource: true (validate-raw-source.sh)
SUBJECT_FOLDER = "30. Permanent Notes"  # main-vault Subject notes, one per course id


def nfc(s):
    return unicodedata.normalize("NFC", s)


def q(s):
    """A double-quoted YAML scalar (the vault's Description Rule quotes every string value)."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def nonempty(body):
    return sum(1 for line in body.splitlines() if line.strip())


def course_purpose(moc_path, course_id):
    """Default collectionPurpose of a course, from MOC-Security's 「기본 수집 목적」 column.

    The row is `| `{course_id}` | 도메인 | {cell} |` in the `## Raw Sources` section; the
    value is the cell text before the first " — ". The migration uses the same rule:
    no row, an empty cell or `미정` → FALLBACK_PURPOSE → `미정`.
    """
    key = "`" + nfc(course_id) + "`"
    try:
        text = nfc(Path(moc_path).read_text(encoding="utf-8"))
    except OSError:
        text = ""
    section = False
    for line in text.splitlines():
        if line.startswith("## "):
            section = line.startswith("## Raw Sources")
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if section and len(cells) >= 3 and cells[0] == key:
            value = cells[2].split(" — ")[0].strip()
            if value and value != "미정":
                return value
            break
    return FALLBACK_PURPOSE.get(nfc(course_id), "미정")


def render(course_id, stem, body, now, purpose, subject_rel, model):
    """Frontmatter + "## Original Content" + one empty line + body (unchanged).

    The prefix is 25 lines, 26 with shortSource. subject_rel is the main-vault Subject
    note path relative to the vault root, or None when that note does not exist.
    """
    course_id, stem = nfc(course_id), nfc(stem)
    name = course_id.split(" ", 1)[-1]
    desc = (
        f"Machine transcript (mlx-whisper large-v3) of the {name} recording '{stem}', "
        "kept verbatim in 1-minute timestamp blocks; not proofread."
    )
    src = f"강의 녹음 자동 전사 — transcribe_whisper.py ({model}), 1분 타임스탬프 블록"
    out = [
        "---",
        "type: raw-source",
        "aliases: []",
        "description: " + q(desc),
        "author:",
        "  - " + q(SPEAKER.get(course_id, name + " 강의자")),
        f"model: {model}",
        "effort: default",
        f"date created: {now}",
        f"date modified: {now}",
        f"date ingested: {now}",
        "tags:",
        "  - raw-source",
        "  - transcript",
        "source: " + q(src),
        "category: Transcripts",
        "status: ingested",
    ]
    if nonempty(body) < SHORT_LINES:
        out.append("shortSource: true")
    out += ["source-vault: NullSurface", "collectionPurpose: " + q(purpose)]
    if subject_rel:
        enc = urllib.parse.quote(nfc(subject_rel), safe="")
        url = "obsidian://advanced-uri?vault=NullSurface&filepath=" + enc
        out += ["mainVaultRelated:", "  - " + q(f"[{Path(subject_rel).stem}]({url})")]
    else:
        out.append("mainVaultRelated: []")
    out += ['mainVaultCmds: "[[🗿 201 Learning]]"', "---", "## Original Content", "", ""]
    return "\n".join(out) + body


def merge(old_text, new_text, now):
    """Re-run of the same stem: keep the old head, take the new body.

    Hand-set collectionPurpose, tags and links in the old frontmatter survive; only
    `date modified` and `shortSource` are refreshed. An old file without a satellite head
    (a bare transcript from before 2026-11-27) gets the new head instead.
    """
    head, _ = split_raw(old_text or "")
    if "## Original Content" not in head:
        return new_text
    body = split_raw(new_text)[1]
    head = re.sub(r"(?m)^date modified:.*$", f"date modified: {now}", head, count=1)
    head = re.sub(r"(?m)^shortSource:.*\n", "", head)
    if nonempty(body) < SHORT_LINES:
        if re.search(r"(?m)^status:.*\n", head):
            head = re.sub(r"(?m)^(status:.*\n)", r"\1shortSource: true\n", head, count=1)
        else:  # the first "\n---\n" is the closing fence
            head = head.replace("\n---\n", "\nshortSource: true\n---\n", 1)
    if not head.endswith("\n\n"):
        head += "\n"
    return head + body


def wrap(course_id, output_path, body, *, now, moc_path, main_vault, model):
    """The text transcribe_whisper.py writes to output_path for a matched course."""
    rel = f"{SUBJECT_FOLDER}/{nfc(course_id)}.md"
    text = render(
        course_id,
        Path(output_path).stem,
        body,
        now,
        course_purpose(moc_path, course_id),
        rel if (Path(main_vault) / rel).is_file() else None,
        model,
    )
    if Path(output_path).exists():
        text = merge(Path(output_path).read_text(encoding="utf-8"), text, now)
    return text
