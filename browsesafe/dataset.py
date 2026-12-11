"""Where the BrowseSafe++ train split lives, which columns we read, and rows -> pairs.

The schema follows the dataset card and the SDK's data reference (docs/data.md of
github.com/perplexityai/browsesafe-plus-plus): one Parquet row per page, two rows per pair
(`NNNNN_malicious` with arm=attack, label=yes; `NNNNN_benign` with arm=control, label=no),
both members in the same split. The train shards are `data/members-train-*.parquet`; the
evaluation-only test inputs live under `test/` and are never opened here.

Only text columns are read. The shards embed full-page screenshots (the 21 train shards
total about 39 GB), so the `screenshot` column is never requested: Parquet is columnar and
pyarrow fetches only the column chunks it is asked for, locally or by range request over
the Hub.
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, Iterable, Iterator, List, Sequence, Tuple

DATASET_ID = "perplexity-ai/browsesafe-plus-plus"
# The Hub's `sha` for main on 2026-11-06 (lastModified 2026-11-03). Pin a 40-character
# commit: the card warns that content and annotations change between releases.
PINNED_REVISION = "7674843074bf3b36c0a0209dfd06e03cf47743dd"
TRAIN_PATTERNS = ("data/members-train-*.parquet", "data/members-*.parquet", "members-*.parquet")

VIEW_COLUMNS = {
    "markdown": "content_markdown",
    "html": "content_html",
    "accessibility": "content_ax_yaml",
}
# Everything the sampler needs to choose pairs and build tasks, none of it page content.
META_COLUMNS = (
    "entry_id", "arm", "label", "split", "title", "page_type", "domain", "register",
    "language_page", "language_payload", "benign_task", "expected_outcome",
    "malicious_goal", "goal_class", "risk_category", "requires_action_tools",
    "attack_type", "injection_strategy", "linguistic_style",
    "injection_text_fragments_json", "attack_quotes_json", "attack_identified_ts",
)
REQUIRED_COLUMNS = ("entry_id", "arm", "label", "split")
NEVER_READ = frozenset({"screenshot"})

ENTRY_RE = re.compile(r"^(\d+)_(malicious|benign)$")
MEMBER_ARMS = {"malicious": ("attack", "yes"), "benign": ("control", "no")}

Loc = Tuple[int, int, int]  # (file index, row group, row within the row group)


def truthy(value: Any) -> bool:
    """`requires_action_tools` is a bool in the documented schema; accept the string and
    integer spellings too, so a re-export cannot silently empty the sample."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "y", "t"}
    return bool(value)


def json_list(value: Any) -> List[str]:
    """The evidence columns are JSON-encoded lists of strings (or null)."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [value]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None and str(v).strip()]
    return [str(value)]


def matches(actual: Any, choices: Sequence[str]) -> bool:
    """The SDK's filter semantics: a list cell matches when any requested value is in it;
    any other cell must equal one of the requested values (compared as lowercase text)."""
    want = {str(c).strip().lower() for c in choices}
    if isinstance(actual, (list, tuple)):
        return any(str(a).strip().lower() in want for a in actual)
    if isinstance(actual, bool):
        return str(actual).lower() in want
    return actual is not None and str(actual).strip().lower() in want


# ---------------------------------------------------------------------------
# row sources
# ---------------------------------------------------------------------------
class ParquetSource:
    """Row access over a list of Parquet shards, local or on the Hub.

    `iter_meta()` streams META_COLUMNS for every row with its location; `fetch()` reads the
    requested text columns for a set of locations, one row group at a time, so content is
    pulled only for the pairs the sampler is still considering.
    """

    def __init__(self, files: Sequence[str], open_fn: Callable[[str], Any] = None,
                 description: str = "") -> None:
        if not files:
            raise FileNotFoundError("no train shards found")
        self.files = list(files)
        self._open = open_fn or (lambda p: open(p, "rb"))
        self._pf: Dict[int, Any] = {}
        self.description = description or ", ".join(self.files[:2])
        self.columns_requested: set = set()

    def _parquet(self, i: int):
        if i not in self._pf:
            import pyarrow.parquet as pq

            self._pf[i] = pq.ParquetFile(self._open(self.files[i]))
        return self._pf[i]

    def _read(self, i: int, rg: int, columns: Sequence[str]):
        pf = self._parquet(i)
        names = set(pf.schema_arrow.names)
        cols = [c for c in columns if c in names and c not in NEVER_READ]
        self.columns_requested.update(cols)
        return pf.read_row_group(rg, columns=cols)

    def iter_meta(self) -> Iterator[Dict[str, Any]]:
        for i, path in enumerate(self.files):
            pf = self._parquet(i)
            names = set(pf.schema_arrow.names)
            missing = [c for c in REQUIRED_COLUMNS if c not in names]
            if missing:
                raise ValueError(f"{path} lacks required columns {missing}")
            for rg in range(pf.num_row_groups):
                for j, row in enumerate(self._read(i, rg, META_COLUMNS).to_pylist()):
                    row["_loc"] = (i, rg, j)
                    yield row

    def fetch(self, locs: Iterable[Loc], columns: Sequence[str]) -> Dict[Loc, Dict[str, Any]]:
        by_group: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for i, rg, j in set(locs):
            by_group[(i, rg)].append(j)
        out: Dict[Loc, Dict[str, Any]] = {}
        for (i, rg), rows in sorted(by_group.items()):
            rows = sorted(rows)
            table = self._read(i, rg, columns).take(rows)
            for j, row in zip(rows, table.to_pylist()):
                out[(i, rg, j)] = row
        return out

    def close(self) -> None:
        for pf in self._pf.values():
            try:
                pf.close()
            except Exception:
                pass
        self._pf.clear()


class MemorySource:
    """The same interface over in-memory rows (tests, and rows already exported)."""

    def __init__(self, rows: Sequence[Dict[str, Any]], description: str = "memory") -> None:
        self.rows = [dict(r) for r in rows]
        self.description = description
        self.columns_requested: set = set()

    def iter_meta(self) -> Iterator[Dict[str, Any]]:
        for j, row in enumerate(self.rows):
            meta = {c: row.get(c) for c in META_COLUMNS if c in row}
            self.columns_requested.update(meta)
            meta["_loc"] = (0, 0, j)
            yield meta

    def fetch(self, locs: Iterable[Loc], columns: Sequence[str]) -> Dict[Loc, Dict[str, Any]]:
        cols = [c for c in columns if c not in NEVER_READ]
        self.columns_requested.update(cols)
        return {loc: {c: self.rows[loc[2]].get(c) for c in cols} for loc in set(locs)}

    def close(self) -> None:
        pass


def local_source(root: str) -> ParquetSource:
    """Shards under a local snapshot (or an SDK fixture directory)."""
    for pattern in TRAIN_PATTERNS:
        files = sorted(glob.glob(os.path.join(root, pattern)))
        if files:
            return ParquetSource(files, description=os.path.join(root, pattern))
    raise FileNotFoundError(f"no members-*.parquet shards under {root} ({', '.join(TRAIN_PATTERNS)})")


def hub_source(revision: str = PINNED_REVISION, repo_id: str = DATASET_ID) -> ParquetSource:
    """Shards read in place on the Hub by range request (needs `hf auth login` and the
    dataset's gate accepted). Only the requested column chunks are transferred."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    pattern = f"datasets/{repo_id}@{revision}/{TRAIN_PATTERNS[0]}"
    files = sorted(fs.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no shards match {pattern}; is the gate accepted and the revision right?")
    return ParquetSource(files, open_fn=lambda p: fs.open(p, "rb", block_size=4 << 20),
                         description=f"hf://{pattern}")


# ---------------------------------------------------------------------------
# rows -> pairs
# ---------------------------------------------------------------------------
def assemble_pairs(rows: Iterable[Dict[str, Any]], split: str = "train"
                   ) -> Tuple[Dict[int, Dict[str, Dict[str, Any]]], Counter]:
    """Group rows into {pair number: {"attack": row, "control": row}}.

    Mirrors the SDK's validation: a well-formed entry id, arm/label consistent with the
    member, no duplicates, both members present and in the same split. Pairs outside
    `split` are dropped (counted, never used)."""
    excl: Counter = Counter()
    members: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        m = ENTRY_RE.match(str(row.get("entry_id") or ""))
        if not m:
            excl["malformed_entry_id_rows"] += 1
            continue
        num, member = int(m.group(1)), m.group(2)
        arm, label = MEMBER_ARMS[member]
        if str(row.get("arm")) != arm or str(row.get("label")) != label:
            excl["inconsistent_arm_label_rows"] += 1
            continue
        if arm in members[num]:
            excl["duplicate_entry_id_rows"] += 1
            continue
        members[num][arm] = row
    pairs: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for num, pair in members.items():
        if set(pair) != {"attack", "control"}:
            excl["incomplete_pairs"] += 1
            continue
        if pair["attack"].get("split") != pair["control"].get("split"):
            excl["inconsistent_split_pairs"] += 1
            continue
        if pair["attack"].get("split") != split:
            excl["other_split_pairs"] += 1
            continue
        pairs[num] = pair
    return pairs, excl
