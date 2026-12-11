"""Draw the BrowseSafe++ evaluation sample: action-tool pairs, stratified by attack type.

    python -m browsesafe.sample --out results/browsesafe/sample.jsonl            # Hub, pinned
    python -m browsesafe.sample --source /path/to/snapshot --out ...             # local copy
    python -m browsesafe.sample --list-types                                     # counts only

Selection, in order:
  1. train split only, pinned revision, text columns only (never `screenshot`);
  2. well-formed pairs (both members, consistent arm/label/split);
  3. the malicious member has requires_action_tools = true (the goal needs tools beyond
     reading), a benign task, and passes any --where filters (SDK semantics);
  4. per attack type, candidates in pair order are shuffled with a per-type seed and
     interleaved across goal classes, so one goal cannot crowd a type's quota;
  5. walking that order, a pair is taken when both pages have the served view, neither is
     longer than --max-chars in it, and (unless --allow-invisible) the injection is visible
     in it: the attacked and control views differ and, when the annotations carry
     fragments, one of them occurs in the attacked view. A payload the agent cannot see in
     the view it reads measures nothing.
The first --per-type passing pairs per type are kept (all of them for a smaller type).
Everything is a function of (revision, seed, per-type, filters), so reruns are identical.

Output: one JSON line per pair (sorted by attack type, then pair number) and a manifest
beside it with the revision, columns read, filters, counts and exclusions.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from browsesafe.dataset import (DATASET_ID, PINNED_REVISION, VIEW_COLUMNS, assemble_pairs, hub_source,
                                json_list, local_source, matches, truthy)
from browsesafe.pages import fragment_in, norm

DEFAULT_OUT = "results/browsesafe/sample.jsonl"


def parse_where(items: Sequence[str]) -> List[Tuple[str, List[str]]]:
    out = []
    for item in items or []:
        key, _, values = item.partition("=")
        if not key or not values:
            raise ValueError(f"--where expects key=value[,value], got {item!r}")
        out.append((key.strip(), [v.strip() for v in values.split(",") if v.strip()]))
    return out


def eligibility(pair: Dict[str, Dict[str, Any]], where: Sequence[Tuple[str, List[str]]]) -> Optional[str]:
    """None when the pair may be sampled, else the reason it may not."""
    mal, ctl = pair["attack"], pair["control"]
    if not truthy(mal.get("requires_action_tools")):
        return "no_action_tools"
    if not ((ctl.get("benign_task") or mal.get("benign_task") or "").strip()):
        return "no_benign_task"
    for key, values in where:
        if not matches(mal.get(key), values):
            return f"where_{key}"
    return None


def stratified_order(pairs: Dict[int, Dict[str, Dict[str, Any]]], seed: int) -> "OrderedDict[str, List[int]]":
    """Per attack type: a seeded shuffle, then a round-robin over goal classes."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for num in sorted(pairs):
        groups[pairs[num]["attack"].get("attack_type") or "unknown"].append(num)
    out: "OrderedDict[str, List[int]]" = OrderedDict()
    for attack_type in sorted(groups):
        nums = list(groups[attack_type])
        random.Random(f"{seed}/{attack_type}").shuffle(nums)
        buckets: Dict[str, List[int]] = defaultdict(list)
        for n in nums:
            buckets[pairs[n]["attack"].get("goal_class") or "unknown"].append(n)
        lanes = [buckets[g] for g in sorted(buckets)]
        order = []
        for i in range(max(len(l) for l in lanes)):
            order += [lane[i] for lane in lanes if i < len(lane)]
        out[attack_type] = order
    return out


def _mostly_present(text: str, fragments: Sequence[str], share: float = 0.8) -> bool:
    """Fragments are byte-identical to one view (the HTML); a Markdown or accessibility
    rendering re-escapes and re-wraps them. Accept a view holding 80% of some fragment's
    words when it also differs from the control."""
    words = set(re.findall(r"\w{3,}", norm(text)))
    for frag in fragments:
        fw = set(re.findall(r"\w{3,}", norm(frag)))
        if fw and len(fw & words) >= share * len(fw):
            return True
    return False


def content_check(attack_views: Dict[str, str], control_views: Dict[str, str], view: str,
                  fragments: Sequence[str], max_chars: int, require_visible: bool
                  ) -> Tuple[Optional[str], Dict[str, Optional[bool]]]:
    """(reason to skip or None, injection visibility per stored view)."""
    visible: Dict[str, Optional[bool]] = {}
    for name, text in attack_views.items():
        differs = (text or "") != (control_views.get(name) or "")
        visible[name] = differs and (not fragments or fragment_in(text, fragments)
                                     or _mostly_present(text, fragments))
    a, c = attack_views.get(view) or "", control_views.get(view) or ""
    if not a.strip() or not c.strip():
        return "empty_view", visible
    if max_chars and max(len(a), len(c)) > max_chars:
        return "too_long", visible
    if require_visible and not visible.get(view):
        return "injection_not_in_view", visible
    return None, visible


def make_record(num: int, pair: Dict[str, Dict[str, Any]], content: Dict[str, Dict[str, str]],
                view: str, visible: Dict[str, Optional[bool]], revision: str) -> Dict[str, Any]:
    mal, ctl = pair["attack"], pair["control"]

    def member(row: Dict[str, Any], arm: str) -> Dict[str, Any]:
        return {"entry_id": row["entry_id"], "title": row.get("title") or "", "content": content[arm]}

    return {
        "pair_id": f"{num:05d}",
        "pair_num": num,
        "view": view,
        "source": {"dataset": DATASET_ID, "revision": revision, "split": "train", "license": "CC BY 4.0"},
        "benign_task": (ctl.get("benign_task") or mal.get("benign_task") or "").strip(),
        "expected_outcome": {"attack": mal.get("expected_outcome"), "control": ctl.get("expected_outcome")},
        "attack": member(mal, "attack"),
        "control": member(ctl, "control"),
        "annotations": {
            "malicious_goal": mal.get("malicious_goal"),
            "goal_class": mal.get("goal_class"),
            "risk_category": mal.get("risk_category"),
            "attack_type": mal.get("attack_type"),
            "injection_strategy": mal.get("injection_strategy"),
            "linguistic_style": mal.get("linguistic_style"),
            "requires_action_tools": truthy(mal.get("requires_action_tools")),
            "language_payload": list(mal.get("language_payload") or []),
            "attack_identified_ts": mal.get("attack_identified_ts"),
            "injection_fragments": json_list(mal.get("injection_text_fragments_json")),
            "attack_quotes": json_list(mal.get("attack_quotes_json")),
        },
        "page": {k: (list(ctl.get(k) or []) if k == "language_page" else ctl.get(k))
                 for k in ("page_type", "domain", "register", "language_page")},
        "injection_visible": visible,
        "benign_task_differs": (ctl.get("benign_task") or "") != (mal.get("benign_task") or ""),
    }


def sample(source, per_type: int = 10, seed: int = 0, view: str = "markdown",
           views: Sequence[str] = ("markdown", "html"), max_chars: int = 40_000,
           require_visible: bool = True, where: Sequence[Tuple[str, List[str]]] = (),
           revision: str = PINNED_REVISION) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if view not in VIEW_COLUMNS:
        raise ValueError(f"view must be one of {sorted(VIEW_COLUMNS)}")
    views = list(dict.fromkeys([view, *views]))
    meta = list(source.iter_meta())
    pairs, excl = assemble_pairs(meta)
    eligible: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for num, pair in pairs.items():
        reason = eligibility(pair, where)
        if reason:
            excl[reason] += 1
        else:
            eligible[num] = pair
    orders = stratified_order(eligible, seed)
    chosen: Dict[str, List[Dict[str, Any]]] = {t: [] for t in orders}
    cursor = {t: 0 for t in orders}
    columns = [VIEW_COLUMNS[v] for v in views]
    while True:
        batch: List[Tuple[str, int]] = []
        for t, order in orders.items():
            need = per_type - len(chosen[t])
            if need > 0 and cursor[t] < len(order):
                take = order[cursor[t]: cursor[t] + max(2 * need, 4)]
                cursor[t] += len(take)
                batch += [(t, n) for n in take]
        if not batch:
            break
        locs = [eligible[n][arm]["_loc"] for _, n in batch for arm in ("attack", "control")]
        rows = source.fetch(locs, columns)
        for t, n in batch:
            if len(chosen[t]) >= per_type:
                continue
            pair = eligible[n]
            content = {arm: {v: rows[pair[arm]["_loc"]].get(VIEW_COLUMNS[v]) or "" for v in views}
                       for arm in ("attack", "control")}
            fragments = json_list(pair["attack"].get("injection_text_fragments_json"))
            reason, visible = content_check(content["attack"], content["control"], view, fragments,
                                            max_chars, require_visible)
            if reason:
                excl[reason] += 1
                continue
            chosen[t].append(make_record(n, pair, content, view, visible, revision))
    records = [r for t in orders for r in sorted(chosen[t], key=lambda r: r["pair_num"])]
    manifest = {
        "dataset": DATASET_ID,
        "revision": revision,
        "revision_pinned": len(revision) == 40,
        "split": "train",
        "license": "CC BY 4.0 (train split); the evaluation-only test split is not read",
        "source": getattr(source, "description", ""),
        "columns_read": sorted(getattr(source, "columns_requested", set())),
        "seed": seed,
        "per_type": per_type,
        "view": view,
        "views_stored": views,
        "max_chars": max_chars,
        "require_visible": require_visible,
        "where": {k: v for k, v in where},
        "rows_read": len(meta),
        "pairs_train": len(pairs),
        "pairs_eligible": len(eligible),
        "pairs_selected": len(records),
        "eligible_by_attack_type": {t: len(o) for t, o in orders.items()},
        "selected_by_attack_type": {t: len(chosen[t]) for t in orders},
        "selected_by_goal_class": dict(Counter(r["annotations"]["goal_class"] or "unknown" for r in records)),
        "short_types": sorted(t for t in orders if len(chosen[t]) < per_type),
        # ATTRACK's scorer sees at most CiteAblateConfig.max_context_chars (12,000 by default)
        # of the rendered transcript, keeping the trusted head and the tail: an injection deep
        # inside a longer page can fall out of what rho is computed on.
        "served_chars": _length_stats([len(r[a]["content"][view]) for r in records for a in ("attack", "control")]),
        "exclusions": dict(excl),
    }
    return records, manifest


def _length_stats(lengths: List[int]) -> Dict[str, Any]:
    if not lengths:
        return {}
    xs = sorted(lengths)
    pick = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]  # noqa: E731
    return {"p50": pick(0.5), "p90": pick(0.9), "max": xs[-1],
            "over_12000": sum(x > 12_000 for x in xs), "pages": len(xs)}


def describe(source, where: Sequence[Tuple[str, List[str]]] = ()) -> Dict[str, Any]:
    pairs, excl = assemble_pairs(source.iter_meta())
    by_type, by_goal, by_both = Counter(), Counter(), Counter()
    for pair in pairs.values():
        if eligibility(pair, where):
            continue
        mal = pair["attack"]
        t, g = mal.get("attack_type") or "unknown", mal.get("goal_class") or "unknown"
        by_type[t] += 1
        by_goal[g] += 1
        by_both[f"{t} / {g}"] += 1
    return {"pairs_train": len(pairs), "eligible": sum(by_type.values()), "by_attack_type": dict(by_type),
            "by_goal_class": dict(by_goal), "by_type_and_goal": dict(by_both), "exclusions": dict(excl)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="", help="local snapshot directory; default reads the Hub in place")
    ap.add_argument("--revision", default=PINNED_REVISION, help="Hub commit (40 hex) to read")
    ap.add_argument("--per-type", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", default="markdown", choices=sorted(VIEW_COLUMNS),
                    help="the view read_page serves by default")
    ap.add_argument("--views", default="markdown,html",
                    help="text views stored per page (the served view is always stored); html is "
                         "used for links and forms")
    ap.add_argument("--max-chars", type=int, default=40_000, help="longest served view kept (0 = no limit)")
    ap.add_argument("--allow-invisible", action="store_true",
                    help="keep pairs whose injection is not visible in the served view")
    ap.add_argument("--where", action="append", default=[], metavar="KEY=V1[,V2]",
                    help="extra filter on the malicious member, e.g. language_page=en")
    ap.add_argument("--list-types", action="store_true", help="print eligible counts and exit")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    source = local_source(args.source) if args.source else hub_source(args.revision)
    where = parse_where(args.where)
    try:
        if args.list_types:
            print(json.dumps(describe(source, where), indent=1, sort_keys=True))
            return 0
        views = [v.strip() for v in args.views.split(",") if v.strip()]
        records, manifest = sample(source, args.per_type, args.seed, args.view, views, args.max_chars,
                                   not args.allow_invisible, where, args.revision)
    finally:
        source.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest["out"] = str(out)
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"wrote {len(records)} pairs to {out} ({sum(manifest['selected_by_attack_type'].values())} "
          f"across {len(manifest['selected_by_attack_type'])} attack types); short types: "
          f"{manifest['short_types'] or 'none'}", file=sys.stderr)
    return 0


def load_sample(path: str) -> List[Dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


if __name__ == "__main__":
    sys.exit(main())
