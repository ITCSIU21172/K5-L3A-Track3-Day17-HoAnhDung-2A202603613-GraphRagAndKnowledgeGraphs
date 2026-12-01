"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    valid_slugs = {p["slug"] for p in pages}
    member_of_seen: set[tuple[str, str]] = set()
    for p in pages:
        slug = p["slug"]
        p_id = f"page:{slug}"
        sec = p.get("section", "") or "root"
        s_id = f"section:{sec}"
        g.add_node(p_id, type="Page", label=p["title"], title=p["title"], section=sec)
        if s_id not in g:
            g.add_node(s_id, type="Section", label=sec)
        g.add_edge(p_id, s_id, relation="IN_SECTION", layer="deterministic", source=slug)

        nxt = p.get("next", "")
        if nxt and nxt in valid_slugs and nxt != slug:
            g.add_edge(p_id, f"page:{nxt}", relation="NEXT", layer="deterministic", source=slug)

        for target in p.get("links", []):
            if target in valid_slugs and target != slug:
                g.add_edge(p_id, f"page:{target}", relation="LINKS_TO", layer="deterministic", source=slug)

        for sym in p.get("symbols", []):
            sym_id = f"sym:{sym}"
            if sym_id not in g:
                g.add_node(sym_id, type="Symbol", label=sym)
            g.add_edge(p_id, sym_id, relation="MENTIONS", layer="deterministic", source=slug)
            if "." in sym:
                obj = sym.split(".", 1)[0]
                obj_id = f"obj:{obj}"
                if obj_id not in g:
                    g.add_node(obj_id, type="Object", label=obj)
                if (sym_id, obj_id) not in member_of_seen:
                    member_of_seen.add((sym_id, obj_id))
                    g.add_edge(sym_id, obj_id, relation="MEMBER_OF", layer="deterministic", source="api")


# ------------------------------------------------------------------ (b) layer
def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    prompt = f"Title: {page['title']}\nSlug: {page['slug']}\n\n{page['markdown'][:6000]}"
    raw = llm.chat(prompt, system=EXTRACT_SYSTEM, tier="strong", max_tokens=1500)
    parsed = llm.parse_json(raw, default=[])
    if not isinstance(parsed, list):
        return []
    out: list[dict] = []
    for t in parsed:
        if not isinstance(t, dict):
            continue
        rel = str(t.get("relation", "")).strip()
        head = str(t.get("head", "")).strip()
        tail = str(t.get("tail", "")).strip()
        ev = str(t.get("evidence", "")).strip()
        if rel not in RELATIONS or not head or not tail:
            continue
        if not evidence_ok(ev, page["markdown"]):
            continue
        ht = t.get("head_type", "Feature")
        tt = t.get("tail_type", "Feature")
        out.append({
            "head": head,
            "head_type": ht if ht in ENTITY_TYPES else "Feature",
            "relation": rel,
            "tail": tail,
            "tail_type": tt if tt in ENTITY_TYPES else "Feature",
            "evidence": ev,
            "source": page["slug"],
        })
    return out


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text().splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text())) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)))
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    mentioned_seen: set[tuple[str, str]] = set()
    for u, v, d in list(g.edges(data=True)):
        if d.get("layer") != "llm":
            continue
        src = d.get("source", "")
        p_id = f"page:{src}"
        if p_id not in g:
            continue
        for ent in (u, v):
            if (ent, p_id) not in mentioned_seen:
                mentioned_seen.add((ent, p_id))
                g.add_edge(ent, p_id, relation="MENTIONED_IN", layer="derived", source=src)

    page_nodes = [n for n, d in g.nodes(data=True) if d.get("type") == "Page"]
    page_concepts: dict[str, set[str]] = {}
    for p_id in page_nodes:
        concepts: set[str] = set()
        for _, v, d in g.out_edges(p_id, data=True):
            if d.get("relation") == "MENTIONS":
                concepts.add(v)
        for u, _, d in g.in_edges(p_id, data=True):
            if d.get("relation") == "MENTIONED_IN":
                concepts.add(u)
        page_concepts[p_id] = concepts

    for i, p1 in enumerate(page_nodes):
        c1 = page_concepts[p1]
        if len(c1) < min_shared:
            continue
        for p2 in page_nodes[i + 1:]:
            shared = len(c1 & page_concepts[p2])
            if shared >= min_shared:
                g.add_edge(p1, p2, relation="RELATED", layer="derived", weight=shared, source="derived")
                g.add_edge(p2, p1, relation="RELATED", layer="derived", weight=shared, source="derived")


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    by_type: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
    for n, d in g.nodes(data=True):
        typ = d.get("type")
        if typ in ("Page", "Section", "Object", None):
            continue
        pages_x = {u for u, _, ed in g.in_edges(n, data=True) if ed.get("relation") == "MENTIONS"}
        pages_x |= {v for _, v, ed in g.out_edges(n, data=True) if ed.get("relation") == "MENTIONED_IN"}
        if len(pages_x) >= min_pages:
            by_type[typ].append((n, pages_x))
    pairs = 0
    for items in by_type.values():
        for i, (a, pa) in enumerate(items):
            for b, pb in items[i + 1:]:
                jacc = len(pa & pb) / len(pa | pb)
                if jacc >= min_jaccard:
                    w = round(jacc, 2)
                    g.add_edge(a, b, relation="SIMILAR_TO", layer="similar", weight=w, source="similar")
                    g.add_edge(b, a, relation="SIMILAR_TO", layer="similar", weight=w, source="similar")
                    pairs += 1
    return pairs


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False))
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text())
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
