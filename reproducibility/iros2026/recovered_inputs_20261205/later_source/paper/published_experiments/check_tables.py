"""Verify the transcription against the accepted manuscript, without rerunning trials."""

import hashlib
import json
from pathlib import Path
import re


ARCHIVE = Path(__file__).resolve().parent
TABLES = {
    "I": ("tab:objects", 5, 12),
    "II": ("tab:sota", 6, 7),
    "III": ("tab:recovery", 6, 6),
    "IV": ("tab:haarag", 6, 2),
    "V": ("tab:scene_graph", 7, 3),
}


def read_table(tex, label):
    # The accepted source uses one labelled tabular per table.
    table = next(
        (block for block in re.findall(r"\\begin\{table\}.*?\\end\{table\}", tex, re.S)
         if rf"\label{{{label}}}" in block),
        None,
    )
    if table is None:
        raise ValueError(f"Table label absent from source: {label}")
    body = table.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0].replace(r"\midrule", "")
    body = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", body)
    body = re.sub(r"\\multirow\{\d+\}\{\*\}\{([^{}]*)\}", r"\1", body)
    body = body.replace(r"\%", "").replace(r"\times", " x ").replace("$", "")
    output = []
    for row in body.split(r"\\"):
        if not row.strip():
            continue
        cells = [cell.strip() for cell in row.split("&")]
        if label == "tab:recovery" and not cells[0]:
            cells[0] = output[-1][0]
        output.append([
            None if cell == "--" else
            float(cell) if re.fullmatch(r"[+-]?\d+(\.\d+)?", cell) else
            cell
            for cell in cells
        ])
    return output


def main():
    archive = json.loads((ARCHIVE / "results.json").read_text(encoding="utf-8"))
    for key in ("pdf", "tex"):
        path = ARCHIVE.parent / f"main_final.{key}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if archive["source"][key] != f"../{path.name}" or digest != archive["source"][f"{key}_sha256"]:
            raise SystemExit(f"Source fingerprint mismatch: {path}")
    tex = (ARCHIVE.parent / "main_final.tex").read_text(encoding="utf-8")
    if [entry["table"] for entry in archive["tables"]] != list(TABLES):
        raise SystemExit("Expected exactly Tables I through V in order")
    for entry in archive["tables"]:
        number = entry["table"]
        label, page, expected_count = TABLES[number]
        expected = read_table(tex, label)
        if (entry["tex_label"], entry["pdf_page"], len(expected)) != (label, page, expected_count):
            raise SystemExit(f"Source metadata mismatch for Table {number}")
        if entry["rows"] != expected or any(len(row) != len(entry["columns"]) for row in expected):
            raise SystemExit(f"Transcription mismatch for Table {number}: expected {expected!r}")
        print(f"Table {number}: {len(expected)} rows match ({label}, PDF page {page})")
    print("PDF/TeX SHA256 verified. No original trials were reconstructed or executed.")


if __name__ == "__main__":
    main()
