"""Evolution Lab: breed new alphas from seed alphas.

Alpha-3.0's "mutation" generator applied five fixed rewrites (windows ×0.5/×2, wrap in group_neutralize/rank/decay, a
trade_when gate) to the best alphas and blended two parents 50/50. Alpha Harness (`labs/ga.py`) has a real genetic search,
ported here on Alpha-3.0's AST. It is a hybrid of a gene GA and tree GP, because seeds are arbitrary expressions:

* **Genes** are what a mutation may change *without changing the shape*: an operator for a peer taking the same inputs, a
  lookback for a neighbouring economic window, a field for another of the same dataset and type, a group for another group,
  an arithmetic operator for another, and the neutralization and decay.
* **Crossover** is uniform, gene by gene, when two parents share a shape (every reading of one field comes from the same
  parent, so ``x / ts_mean(x, 20)`` stays a ratio of one thing); otherwise a call of one is grafted into the other, never
  growing past the larger parent.
* **Parents** are the best of everything scored so far by a blended utility (`objectives.seed_score`) read over the *train*
  years when a test period was held out, kept apart by the correlation of their daily PnL, so the population is several
  ideas, not one idea at ten decays.
* **Stopping**: a task stops early when the last `PATIENCE` spent children found nothing better than those before.

Everything here is pure (no database, no network); `engine/research.py` supplies the seeds, simulates each generation and
feeds the scores back.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np

from ..fastexpr import (
    Assign,
    BinOp,
    Call,
    Catalog,
    Ident,
    Node,
    Num,
    Program,
    as_program,
    num,
    parse,
    validate,
)
from .opcount import UNCOUNTED_OPERATORS, count_operators

WINDOWS = (5, 10, 22, 44, 66, 126, 252)           # a week to a year (trading days)
ARITHMETIC = ("+", "-", "*", "/")
GROUPS = ("market", "sector", "industry", "subindustry")
DECAYS = (0, 3, 5, 7, 10)
NEUTRALIZATIONS = ("MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY")
MUTATION_RATE = 0.05
PATIENCE = 1_000
MIN_POPULATION, MAX_POPULATION = 20, 100
#: Never swapped in: cleaning operators and operators whose inputs a seed cannot give.
NOT_SWAPPED = frozenset({"ts_backfill", "group_backfill", "ts_count_nans", "ts_step", "hump", "days_from_last_change",
                         "kth_element", "ts_corr", "ts_covariance", "ts_regression", "trade_when", "vector_neut",
                         "regression_neut", "vector_proj", "regression_proj", "vec_choose", "group_cartesian_product",
                         "densify", "bucket"})
NOT_SWAPPED_CATEGORIES = frozenset({"Vector", "Special", "Reduce"})
STALLED = "Stopped early: no new best score in the last 1,000 simulations."

Path = tuple[int, ...]


# --- paths into an immutable tree ------------------------------------------------------------------------------------

def walk_paths(node: Node, path: Path = (), parent: Node | None = None):
    yield path, node, parent
    for i, child in enumerate(node.children()):
        yield from walk_paths(child, (*path, i), node)


def node_at(tree: Node, path: Path) -> Node:
    for i in path:
        tree = tree.children()[i]
    return tree


def replace_at(tree: Node, path: Path, new: Node) -> Node:
    if not path:
        return new
    kids = list(tree.children())
    kids[path[0]] = replace_at(kids[path[0]], path[1:], new)
    return tree.with_children(tuple(kids))


def guarded(parent: Node | None, path: Path, catalog: Catalog | None = None) -> bool:
    """A slot that must not receive a signal: a keyword value, or the group input of a group operator."""
    if parent is None or not path:
        return False
    i = path[-1]
    if isinstance(parent, Call):
        if i >= len(parent.args):
            return True
        if parent.name.startswith("group_"):
            return i >= 1
        spec = catalog.get_operator(parent.name) if catalog else None
        if spec is not None and not spec.permissive and i < len(spec.positional):
            return spec.positional[i].kind == "group"
    return False


def relabel(tree: Node, values: dict[Path, str]) -> Node:
    """`tree` with the gene at each path rewritten: an operator name, an infix operator, a window or a name."""
    for path, value in values.items():
        node = node_at(tree, path)
        if isinstance(node, Call):
            new: Node = Call(value, node.args, node.kwargs)
        elif isinstance(node, BinOp):
            new = BinOp(value, node.left, node.right)
        elif isinstance(node, Num):
            new = num(int(value))
        elif isinstance(node, Ident):
            new = Ident(value)
        else:
            continue
        tree = replace_at(tree, path, new)
    return tree


def graft_sites(tree: Node, catalog: Catalog | None = None) -> list[Path]:
    """Where crossover may graft into `tree`: any call but the root, outside the grouping and keyword slots."""
    return [p for p, n, up in walk_paths(tree) if p and isinstance(n, Call) and n.name not in UNCOUNTED_OPERATORS
            and not guarded(up, p, catalog)]


def grafts(tree: Node, catalog: Catalog | None = None) -> list[Node]:
    return [n for p, n, up in walk_paths(tree) if isinstance(n, Call) and n.name not in UNCOUNTED_OPERATORS
            and not guarded(up, p, catalog)]


# --- the market: what a child may be made of ------------------------------------------------------------------------

@dataclass(frozen=True)
class Market:
    catalog: Catalog
    #: Operators a mutation may swap in, by category.
    swappable: dict[str, tuple[str, ...]]
    #: (dataset, type) -> its fields; only fields of one dataset and type are swapped for one another.
    by_group: dict[tuple[str, str], tuple[str, ...]]
    field_group: dict[str, tuple[str, str]]
    neutralizations: tuple[str, ...]

    def peers(self, node: Call) -> list[str]:
        """Operators that can stand in for this call: same category, same input kinds, accepting this many inputs."""
        spec = self.catalog.get_operator(node.name)
        if spec is None or spec.permissive or node.kwargs or node.name in NOT_SWAPPED:
            return []
        n = len(node.args)
        kinds = tuple(a.kind for a in spec.positional[:n])
        out = []
        for other in self.swappable.get(spec.category, ()):
            if other == node.name:
                continue
            o = self.catalog.get_operator(other)
            if o is None or o.permissive:
                continue
            if o.min_positional <= n and (o.max_positional is None or n <= o.max_positional) \
                    and tuple(a.kind for a in o.positional[:n]) == kinds and kinds:
                out.append(other)
        return out

    def genes(self, tree: Node) -> list[tuple[Path, str]]:
        """Where a mutation may change this tree, and what kind of change each is."""
        found: list[tuple[Path, str]] = []
        assigned = {n.name for _, n, _ in walk_paths(tree) if isinstance(n, Assign)}
        for path, node, parent in walk_paths(tree):
            if isinstance(node, BinOp) and node.op in ARITHMETIC:
                found.append((path, "op"))
            elif isinstance(node, Call):
                if node.name in UNCOUNTED_OPERATORS:
                    continue
                if self.peers(node):
                    found.append((path, "op"))
                spec = self.catalog.get_operator(node.name)
                if spec is not None and not spec.permissive:
                    for i, (arg, sp) in enumerate(zip(node.args, spec.positional)):
                        if sp.kind == "int" and isinstance(arg, Num) and arg.value.is_integer() and arg.value > 0:
                            found.append(((*path, i), "window"))
            elif isinstance(node, Ident) and node.name not in assigned:
                if (parent is not None and isinstance(parent, Call) and guarded(parent, path, self.catalog)
                        and node.name in GROUPS):
                    found.append((path, "group"))
                elif (not guarded(parent, path, self.catalog) and node.name in self.field_group
                      and len(self.by_group[self.field_group[node.name]]) > 1):
                    found.append((path, "field"))
        return found


def build_market(catalog: Catalog, neutralizations: Sequence[str] = NEUTRALIZATIONS) -> Market:
    swappable: dict[str, list[str]] = defaultdict(list)
    for spec in catalog.operators.values():
        if (spec.name in NOT_SWAPPED or spec.category in NOT_SWAPPED_CATEGORIES or not spec.available
                or spec.permissive or spec.category == "Special"):
            continue
        if any(a.required for a in spec.keywords):
            continue
        swappable[spec.category].append(spec.name)
    by_group: dict[tuple[str, str], list[str]] = defaultdict(list)
    field_group: dict[str, tuple[str, str]] = {}
    for fid, info in catalog.fields.items():
        if info.type.upper() in ("MATRIX", "VECTOR") and info.dataset_id:
            key = (info.dataset_id, info.type.upper())
            by_group[key].append(fid)
            field_group[fid] = key
    return Market(catalog, {k: tuple(sorted(v)) for k, v in swappable.items()},
                  {k: tuple(sorted(v)) for k, v in by_group.items()}, field_group, tuple(neutralizations))


# --- breeding --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Parent:
    alpha_id: str | None
    tree: Node
    neutralization: str
    decay: int
    truncation: float

    @classmethod
    def of(cls, alpha_id: str | None, expression: str | None, settings: dict[str, Any]) -> Parent | None:
        try:
            tree: Node = parse(expression or "")
        except Exception:
            return None
        return cls(alpha_id, tree, str(settings.get("neutralization") or "NONE"), int(settings.get("decay") or 0),
                   float(settings.get("truncation") or 0.08))

    @property
    def key(self) -> tuple[Node, str, int, float]:
        return self.tree, self.neutralization, self.decay, self.truncation


def skeleton_of(tree: Node, genes: list[tuple[Path, str]]) -> Node:
    """The tree with its genes blanked: parents sharing one cross gene by gene."""
    out = tree
    for path, kind in genes:
        node = node_at(out, path)
        out = replace_at(out, path, Ident(f"?{kind}") if not isinstance(node, (Call, BinOp)) else
                         (Call("?op", node.args, node.kwargs) if isinstance(node, Call) else BinOp("?", node.left, node.right)))
    return out


def _field_groups(tree: Node, genes: list[tuple[Path, str]]) -> dict[Path, str]:
    return {path: node_at(tree, path).name for path, kind in genes if kind == "field"}


def uniform(rng: random.Random, a: Node, b: Node, genes: list[tuple[Path, str]]) -> Node:
    """Each gene from either parent with equal chance; the parents share a skeleton. Every reading of one field comes from
    the same parent."""
    fields = _field_groups(a, genes)
    from_b = {name: rng.random() < 0.5 for name in dict.fromkeys(fields.values())}
    taken: dict[Path, str] = {}
    for path, _ in genes:
        pick_b = from_b[fields[path]] if path in fields else rng.random() < 0.5
        if pick_b:
            nb = node_at(b, path)
            taken[path] = nb.name if isinstance(nb, (Ident, Call)) else nb.op if isinstance(nb, BinOp) else str(int(nb.value))
    return relabel(a, taken)


def _name_of(node: Node) -> str:
    if isinstance(node, (Ident, Call)):
        return node.name
    if isinstance(node, BinOp):
        return node.op
    return str(int(node.value))  # Num


def _mutated(rng: random.Random, node: Node, kind: str, market: Market) -> str:
    if kind == "window":
        current = int(node.value)  # type: ignore[attr-defined]
        if current not in WINDOWS:
            return str(min(WINDOWS, key=lambda w: abs(w - current)))
        at = WINDOWS.index(current)
        return str(rng.choice([WINDOWS[i] for i in (at - 1, at + 1) if 0 <= i < len(WINDOWS)]))
    if kind == "field":
        group = market.field_group[node.name]  # type: ignore[attr-defined]
        return rng.choice([f for f in market.by_group[group] if f != node.name])  # type: ignore[attr-defined]
    if kind == "group":
        return rng.choice([g for g in GROUPS if g != node.name])  # type: ignore[attr-defined]
    if isinstance(node, BinOp):
        return rng.choice([o for o in ARITHMETIC if o != node.op])
    return rng.choice(market.peers(node))  # type: ignore[arg-type]


def mutate(rng: random.Random, tree: Node, settings: dict[str, Any], market: Market, rate: float, *,
           force: bool = False, keep_decay: bool = False) -> tuple[Node, dict[str, Any]]:
    """Change each gene with probability `rate`; with `force`, at least one where any can change."""
    moves: list[tuple[Path, str]] = market.genes(tree)
    if any(n != settings["neutralization"] for n in market.neutralizations):
        moves.append(((), "neutralization"))
    if not keep_decay:
        moves.append(((), "decay"))
    chosen = [m for m in moves if rng.random() < rate]
    if force and not chosen and moves:
        chosen = [rng.choice(moves)]
    settings = dict(settings)
    values: dict[Path, str] = {}
    for path, kind in chosen:
        if kind == "neutralization":
            settings[kind] = rng.choice([n for n in market.neutralizations if n != settings["neutralization"]])
        elif kind == "decay":
            settings[kind] = rng.choice([d for d in DECAYS if d != settings["decay"]])
        else:
            values[path] = _mutated(rng, node_at(tree, path), kind, market)
    # a field read twice is swapped everywhere it is read, to the first value drawn for it
    fields = _field_groups(tree, moves)
    swapped: dict[str, str] = {}
    for path, value in values.items():
        if path in fields:
            swapped.setdefault(fields[path], value)
    values |= {path: swapped[name] for path, name in fields.items() if name in swapped}
    return relabel(tree, values), settings


@dataclass(frozen=True)
class Shape:
    genes: list[tuple[Path, str]]
    skeleton: Node
    operators: int
    sites: list[Path]
    grafts: list[Node]

    @classmethod
    def of(cls, tree: Node, market: Market) -> Shape:
        genes = market.genes(tree)
        return cls(genes, skeleton_of(tree, genes), count_operators(as_program(tree)), graft_sites(tree, market.catalog),
                   grafts(tree, market.catalog))


def child(rng: random.Random, a: Parent, b: Parent, market: Market, rate: float, shapes: dict[Node, Shape], *,
          keep_decay: bool = False, tries: int = 10) -> tuple[Node, dict[str, Any]] | None:
    """A valid child of `a` and `b` that is neither of them, or None after `tries` attempts. `shapes` holds each parent
    tree's :class:`Shape`."""
    sa, sb = shapes[a.tree], shapes[b.tree]
    same = sa.skeleton == sb.skeleton
    limit = max(sa.operators, sb.operators)
    parents = {a.key, b.key}

    def clone(tree: Node, st: dict[str, Any]) -> bool:
        return (tree, st["neutralization"], st["decay"], st["truncation"]) in parents

    for _ in range(tries):
        left, right = (a, b) if rng.random() < 0.5 else (b, a)
        if same:
            tree = uniform(rng, a.tree, b.tree, sa.genes)
        else:
            sites, taken = shapes[left.tree].sites, shapes[right.tree].grafts
            tree = replace_at(left.tree, rng.choice(sites), rng.choice(taken)) if sites and taken else left.tree
            if count_operators(as_program(tree)) > limit:
                continue
        st = {"neutralization": rng.choice((a.neutralization, b.neutralization)),
              "decay": rng.choice((a.decay, b.decay)), "truncation": left.truncation}
        tree, st = mutate(rng, tree, st, market, rate, keep_decay=keep_decay)
        if clone(tree, st):
            tree, st = mutate(rng, tree, st, market, 0.0, force=True, keep_decay=keep_decay)
        if clone(tree, st):
            continue
        if not validate(as_program(tree).to_source(), market.catalog).ok:
            continue
        return tree, st
    return None


def breed(rng: random.Random, parents: Sequence[Parent], market: Market, n: int, *, rate: float = MUTATION_RATE,
          keep_decay: bool = False, seen: set[str] | None = None, tournament: int = 3) -> list[tuple[str, dict[str, Any], tuple[str | None, str | None]]]:
    """Up to `n` new children as ``(expression, settings, (parent_a_id, parent_b_id))``.

    `parents` are best-first. Each child's two parents come from a small tournament, so better parents breed more often
    without the best one breeding everything. `seen` holds expression+settings keys already simulated."""
    if not parents:
        return []
    shapes = {p.tree: Shape.of(p.tree, market) for p in parents}
    seen = seen if seen is not None else set()
    out: list[tuple[str, dict[str, Any], tuple[str | None, str | None]]] = []
    attempts = 0
    pool = list(range(len(parents)))
    while len(out) < n and attempts < n * 30:
        attempts += 1
        picks = sorted(min(rng.sample(pool, min(tournament, len(pool)))) for _ in range(2))
        a, b = parents[picks[0]], parents[picks[1] if len(pool) > 1 else picks[0]]
        made = child(rng, a, b, market, rate, shapes, keep_decay=keep_decay)
        if made is None:
            continue
        tree, st = made
        expr = as_program(tree).to_source()
        key = expr + "|" + "|".join(str(st[k]) for k in ("neutralization", "decay", "truncation"))
        if key in seen:
            continue
        seen.add(key)
        out.append((expr, st, (a.alpha_id, b.alpha_id)))
    return out


# --- sizing and stopping ---------------------------------------------------------------------------------------------

def population_for(simulations: int, chosen: int | None = None) -> int:
    """A hundred, smaller for a small task so it breeds about twenty generations, and never below twenty."""
    return chosen or min(MAX_POPULATION, max(MIN_POPULATION, 10 * (simulations // 200)))


def stalled(values: list[float | None], patience: int = PATIENCE) -> bool:
    """True when the last `patience` spent children found nothing better than those before. `values` are the spent
    children's scores in the order they were asked, None for one that failed."""
    if len(values) <= patience:
        return False
    before = [v for v in values[:-patience] if v is not None]
    recent = [v for v in values[-patience:] if v is not None]
    return bool(before) and (not recent or max(recent) <= max(before))


# --- keeping parents apart (by the correlation of their daily PnL) -------------------------------------------------

DEFAULT_MAX_CORRELATION = 0.5
MIN_OVERLAP = 120


def correlation(a: dict[str, float], b: dict[str, float], min_overlap: int = MIN_OVERLAP) -> float | None:
    """Pearson correlation of two daily-PnL series (date → value) over the days both have."""
    days = sorted(a.keys() & b.keys())
    if len(days) < min_overlap:
        return None
    x = np.array([a[d] for d in days], float)
    y = np.array([b[d] for d in days], float)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def independent(order: Sequence[str], series: dict[str, dict[str, float] | None], limit: int,
                threshold: float = DEFAULT_MAX_CORRELATION) -> list[str]:
    """Between-correlation selection: best first, each kept unless it moves with one already kept. An alpha without a
    usable series counts as independent (nothing is known against it)."""
    kept: list[str] = []
    for aid in order:
        if len(kept) >= limit:
            break
        mine = series.get(aid)
        if mine is not None:
            clash = False
            for k in kept:
                other = series.get(k)
                rho = correlation(mine, other) if other is not None else None
                if rho is not None and abs(rho) >= threshold:
                    clash = True
                    break
            if clash:
                continue
        kept.append(aid)
    return kept


def with_test_period(settings: dict[str, Any], period: str | None) -> dict[str, Any]:
    """Settings that hold the last years out as a test (BRAIN then reports the train years separately)."""
    return {**settings, "testPeriod": period} if period else dict(settings)


def rank_seeds(rows: Sequence[tuple[str, float]], limit: int) -> list[str]:
    """Alpha ids by descending score, dropping scores that are not finite."""
    ok = [(aid, s) for aid, s in rows if s is not None and math.isfinite(s)]
    return [aid for aid, _ in sorted(ok, key=lambda x: -x[1])[:limit]]


__all__ = ["Market", "Parent", "Shape", "breed", "build_market", "child", "independent", "mutate", "population_for",
           "rank_seeds", "stalled", "uniform", "with_test_period", "replace"]
