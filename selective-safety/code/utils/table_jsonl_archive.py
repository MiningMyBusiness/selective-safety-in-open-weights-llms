#!/usr/bin/env python3
"""Archive table CSVs as gzip-compressed JSON Lines and restore them on demand.

The archive format stores every CSV cell as a JSON string.  This preserves the
CSV-level representation (including empty cells) while avoiding a dependency
on pandas when a fresh clone needs to recreate ``outputs/tables/*.csv``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"


def archive_path_for(csv_path: Path) -> Path:
    return csv_path.with_suffix(".jsonl.gz")


def csv_path_for(archive_path: Path) -> Path:
    if archive_path.suffixes[-2:] != [".jsonl", ".gz"]:
        raise ValueError(f"Expected a .jsonl.gz path, got {archive_path}")
    return archive_path.with_suffix("").with_suffix(".csv")


def csv_paths(tables_dir: Path) -> Iterable[Path]:
    return sorted(path for path in tables_dir.rglob("*.csv") if path.is_file())


def archive_csv(csv_path: Path, *, overwrite: bool) -> tuple[int, int]:
    """Write a sibling ``.jsonl.gz`` archive and return (rows, columns)."""
    archive_path = archive_path_for(csv_path)
    if archive_path.exists() and not overwrite:
        raise FileExistsError(f"Archive already exists: {archive_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        try:
            header = next(reader)
        except StopIteration:
            header = []
        if len(header) != len(set(header)):
            raise ValueError(f"CSV header has duplicate column names: {csv_path}")

        with gzip.open(archive_path, "wt", encoding="utf-8", newline="") as destination:
            rows = 0
            for row_number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise ValueError(
                        f"Row {row_number} has {len(row)} fields; expected {len(header)}: {csv_path}"
                    )
                destination.write(json.dumps(dict(zip(header, row)), ensure_ascii=False, separators=(",", ":")))
                destination.write("\n")
                rows += 1
    return rows, len(header)


def restore_archive(archive_path: Path, *, overwrite: bool) -> tuple[int, int]:
    """Restore a sibling CSV from a ``.jsonl.gz`` archive."""
    destination_path = csv_path_for(archive_path)
    if destination_path.exists() and not overwrite:
        raise FileExistsError(f"CSV already exists: {destination_path}")

    header: list[str] | None = None
    rows = 0
    with gzip.open(archive_path, "rt", encoding="utf-8", newline="") as source:
        with destination_path.open("w", encoding="utf-8", newline="") as destination:
            writer: csv.DictWriter | None = None
            for line_number, line in enumerate(source, start=1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on line {line_number}: {archive_path}") from error
                if not isinstance(row, dict) or not all(isinstance(key, str) for key in row):
                    raise ValueError(f"Expected a JSON object on line {line_number}: {archive_path}")
                if header is None:
                    header = list(row)
                    writer = csv.DictWriter(destination, fieldnames=header, lineterminator="\n")
                    writer.writeheader()
                elif set(row) != set(header):
                    raise ValueError(f"Column mismatch on line {line_number}: {archive_path}")
                assert writer is not None
                writer.writerow({column: row[column] for column in header})
                rows += 1

            if header is None:
                # JSONL cannot carry a header for a zero-row CSV.  Refuse to create
                # an ambiguous restoration rather than silently emitting an empty file.
                raise ValueError(f"Archive contains no rows, so its CSV header is unknown: {archive_path}")
    return rows, len(header)


def run_archive(tables_dir: Path, *, overwrite: bool, remove_csv: bool) -> None:
    paths = list(csv_paths(tables_dir))
    if not paths:
        raise FileNotFoundError(f"No CSV files found under {tables_dir}")
    for path in paths:
        rows, columns = archive_csv(path, overwrite=overwrite)
        if remove_csv:
            path.unlink()
        print(f"archived {path.relative_to(tables_dir)} ({rows} rows, {columns} columns)")


def run_restore(tables_dir: Path, *, overwrite: bool) -> None:
    paths = sorted(path for path in tables_dir.rglob("*.jsonl.gz") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No .jsonl.gz files found under {tables_dir}")
    for path in paths:
        rows, columns = restore_archive(path, overwrite=overwrite)
        print(f"restored {path.relative_to(tables_dir)} ({rows} rows, {columns} columns)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("archive", "restore"))
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--overwrite", action="store_true", help="replace existing destination files")
    parser.add_argument(
        "--remove-csv",
        action="store_true",
        help="delete each CSV after successfully creating its archive (archive only)",
    )
    args = parser.parse_args()
    tables_dir = args.tables_dir.resolve()
    if args.command == "archive":
        run_archive(tables_dir, overwrite=args.overwrite, remove_csv=args.remove_csv)
    elif args.remove_csv:
        parser.error("--remove-csv is only valid with the archive command")
    else:
        run_restore(tables_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
