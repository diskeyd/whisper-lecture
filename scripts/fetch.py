"""Download one lecture recording from Drive into data/raw/ under a safe stem.

Usage:
  uv run scripts/fetch.py <stem> <folder_id> <drive filename>

The stem must not contain any course keyword from transcribe_whisper.py's
COURSE_MAP: a matching filename routes that script's output into the vault and
would overwrite the shipped transcript we are trying to measure. Checked here.

Drive calls go through gwscli (the official Google Workspace CLI). Its search
returns `title`/`fileSize`; search_files() maps them back to `name`/`size` so the
manifest keeps its old shape.
"""

import json
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"

# Mirrors COURSE_MAP in ../transcribe_whisper.py (checked 2026-09-22).
COURSE_KEYWORDS = [
    "네트워크보안", "데이터통신", "시스템보안", "컴퓨터네트워크", "컴퓨터구조",
    "데이터베이스", "정보보호", "컴퓨터과학개론", "보안기술최신동향", "산학프로젝트",
    "운영체제", "암호학", "알고리즘", "arvr", "신기술산업체", "산업체현장실습",
    "오픈소스플랫폼", "오픈소스프랫폼", "월간obsidian",
]


def gwscli(args):
    # stdin closed: gwscli waits on stdin for approval on sensitive actions, and no one answers here.
    r = subprocess.run(
        ["gwscli", *args], capture_output=True, text=True, timeout=1800, check=False,
        stdin=subprocess.DEVNULL,
    )
    if r.returncode != 0:
        raise RuntimeError(f"gwscli failed: {(r.stderr or r.stdout).strip()[:300]}")
    return r.stdout


def search_files(query):
    """Every Drive file matching a gwscli query, as {id, name, size} dicts."""
    out, token = [], None
    while True:
        args = ["drive", "search_files", "--query", query, "--pageSize", "100",
                "--excludeContentSnippets"]
        if token:
            args += ["--pageToken", token]
        data = json.loads(gwscli(args))
        out += [{"id": f["id"], "name": f.get("title", ""), "size": f.get("fileSize")}
                for f in data.get("files", [])]
        token = data.get("nextPageToken")
        if not token:
            return out


def drive_download(file_id, dest):
    """Write a Drive file's bytes to dest (any absolute path; gwscli has no cwd limit)."""
    gwscli(["drive", "download_file_content", "--fileId", file_id,
            "--destinationPath", str(Path(dest).resolve())])


def nfc(s):
    return unicodedata.normalize("NFC", s)


def title_clause(name):
    """`title = …` for both NFC and NFD spellings — Drive matches titles byte-exact.

    Shared with transcribe_whisper.drive_existing_id, which imports it from here.
    This module stays stdlib-only so that import never pulls in mlx-whisper.
    """
    forms = dict.fromkeys(unicodedata.normalize(f, name) for f in ("NFC", "NFD"))
    return " or ".join(
        "title = '{}'".format(v.replace("\\", "\\\\").replace("'", "\\'")) for v in forms
    )


def folder_title_query(folder_id, name):
    """Search query for one exact file name (either spelling) directly inside a folder."""
    return f"parentId = '{folder_id}' and ({title_clause(name)}) and trashed = false"


def find_file(folder_id, name):
    """Locate a file by name inside one folder. The query already matches the exact title."""
    files = search_files(folder_title_query(folder_id, name))
    if files:
        return files[0]
    raise SystemExit(f"not found in {folder_id}: {name}")


def check_stem(stem):
    low = nfc(stem).lower()
    for kw in COURSE_KEYWORDS:
        if kw.lower() in low:
            raise SystemExit(
                f"stem '{stem}' contains the course keyword '{kw}' — output would be written "
                "into the vault over a shipped transcript. Pick a neutral stem."
            )


def record(stem, info):
    data = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    data.setdefault(stem, {}).update(info)
    MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def partial_path(out):
    """Where a download lives until it is complete.

    Deliberately not `<stem>.<ext>.part`: make_excerpt.py finds a recording with
    `RAW.glob(stem + ".*")`, so a leftover .part would match and it would cut an
    excerpt out of a truncated file. A leading dot keeps it out of that glob.
    """
    return out.with_name(f".{out.name}.download")


def download(meta, out):
    """Fetch to a temp name and move it into place only once it is whole.

    A failed or interrupted download (non-zero exit, Ctrl-C) can leave what was
    already written. The caller would then see the file exists, print "already
    downloaded", and every later run would silently measure a truncated recording.
    """
    tmp = partial_path(out)
    tmp.unlink(missing_ok=True)
    try:
        drive_download(meta["id"], tmp)
        want = int(meta.get("size") or 0)
        got = tmp.stat().st_size
        if want and got != want:
            raise RuntimeError(f"불완전한 다운로드: {got} / {want} 바이트")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    return out


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 1
    stem, folder_id, name = sys.argv[1], sys.argv[2], sys.argv[3]
    check_stem(stem)
    RAW.mkdir(parents=True, exist_ok=True)

    meta = find_file(folder_id, name)
    out = RAW / (stem + Path(nfc(name)).suffix)
    if out.exists():
        print(f"already downloaded: {out}")
    else:
        download(meta, out)
        print(f"downloaded {out} ({out.stat().st_size / 1e6:.1f} MB)")

    record(stem, {"drive_id": meta["id"], "original_name": nfc(meta["name"]), "raw": out.name})
    return 0


if __name__ == "__main__":
    sys.exit(main())
