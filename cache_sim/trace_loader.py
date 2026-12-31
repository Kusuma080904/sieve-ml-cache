"""Real-world cache trace loaders (CSV, MSR Cambridge Block I/O, Wikimedia CDN).

Normalizes string/offset object keys into contiguous `int32` IDs so all policies
and probabilistic sketches run identically on synthetic and real traces.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Optional
import numpy as np

from .types import Trace


def load_csv_trace(
    path: str | Path,
    key_col: int = 1,
    size_col: Optional[int] = 2,
    default_size: int = 4096,
    delimiter: str = ",",
    has_header: bool = True,
    max_requests: Optional[int] = None,
    name: Optional[str] = None,
) -> Trace:
    """Load a generic CSV/TSV trace into a `Trace` object."""
    p = Path(path)
    key_map: Dict[str, int] = {}
    keys = []
    sizes = []

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter=delimiter)
        if has_header:
            next(reader, None)
        for row in reader:
            if not row or len(row) <= key_col:
                continue
            raw_k = row[key_col].strip()
            if not raw_k:
                continue
            kid = key_map.get(raw_k)
            if kid is None:
                kid = len(key_map)
                key_map[raw_k] = kid
            if size_col is not None and len(row) > size_col:
                try:
                    sz = max(1, int(float(row[size_col].strip())))
                except ValueError:
                    sz = default_size
            else:
                sz = default_size
            keys.append(kid)
            sizes.append(sz)
            if max_requests is not None and len(keys) >= max_requests:
                break

    return Trace(
        keys=np.asarray(keys, dtype=np.int32),
        sizes=np.asarray(sizes, dtype=np.int64),
        name=name or p.stem,
        num_unique=len(key_map),
    )


def load_msr_cambridge_trace(
    path: str | Path,
    block_size: int = 4096,
    max_requests: Optional[int] = None,
) -> Trace:
    """Load an MSR Cambridge Block I/O CSV trace.

    Expected columns: Timestamp, Hostname, DiskNumber, Type, Offset, Size, ResponseTime
    Expands multi-block I/O requests into individual block IDs (read/write stream).
    """
    p = Path(path)
    key_map: Dict[tuple[int, int], int] = {}
    keys = []
    sizes = []

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                disk = int(row[2])
                offset = int(row[4])
                length = max(block_size, int(row[5]))
            except ValueError:
                continue
            start_blk = offset // block_size
            num_blks = max(1, min(64, (length + block_size - 1) // block_size))
            for b in range(num_blks):
                raw = (disk, start_blk + b)
                kid = key_map.get(raw)
                if kid is None:
                    kid = len(key_map)
                    key_map[raw] = kid
                keys.append(kid)
                sizes.append(block_size)
                if max_requests is not None and len(keys) >= max_requests:
                    break
            if max_requests is not None and len(keys) >= max_requests:
                break

    return Trace(
        keys=np.asarray(keys, dtype=np.int32),
        sizes=np.asarray(sizes, dtype=np.int64),
        name=f"MSR-{p.stem}",
        num_unique=len(key_map),
    )


def load_wikimedia_trace(
    path: str | Path,
    max_requests: Optional[int] = None,
) -> Trace:
    """Load a whitespace/CSV Wikimedia CDN trace (timestamp, url_or_id, size)."""
    p = Path(path)
    first_line = ""
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline()
    delim = "," if "," in first_line else " "
    header_tokens = {"timestamp", "url", "size", "key", "object", "object_id"}
    first_tokens = set(first_line.lower().replace(",", " ").split())
    has_header = bool(first_tokens & header_tokens)
    return load_csv_trace(
        path=p,
        key_col=1,
        size_col=2,
        delimiter=delim,
        has_header=has_header,
        max_requests=max_requests,
        name=f"Wikimedia-{p.stem}",
    )
