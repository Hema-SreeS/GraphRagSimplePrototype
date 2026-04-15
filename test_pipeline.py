"""
Standalone test of the full 3-layer Graph RAG pipeline against live Confluence.
Run:  python test_pipeline.py
"""

import re
import sys
from collections import defaultdict
from getpass import getpass

import networkx as nx
import requests
import spacy
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Config ────────────────────────────────────────────────────────────────────

BASE_URL = "https://confluence.trimble.tools"
QUERY = "Dev Support Process"
MAX_RESULTS = 10
VERIFY_SSL = True
EXPAND = "body.storage,metadata.labels,ancestors"

JIRA_RE = re.compile(r"\b[A-Z]{2,10}-\d{1,6}\b")
ENTITY_TYPES = {"ORG", "PRODUCT", "PERSON", "GPE", "EVENT", "FAC", "WORK_OF_ART", "LAW"}

# ── Auth ──────────────────────────────────────────────────────────────────────

print("=" * 60)
print("Graph RAG 3-Layer Pipeline Test")
print(f"Query: {QUERY}")
print("=" * 60)
print()
print("Auth options:")
print("  1. Full Cookie String (recommended for SSO)")
print("  2. Personal Access Token")
print("  3. Basic Auth (username + password)")
choice = input("Choose [1/2/3]: ").strip()

session = requests.Session()
session.headers.update({"Accept": "application/json"})

if choice == "2":
    token = getpass("Personal Access Token: ")
    session.headers.update({"Authorization": f"Bearer {token}"})
elif choice == "3":
    user = input("Username: ")
    pwd = getpass("Password: ")
    session.auth = (user, pwd)
else:
    cookie = input("Paste full Cookie string: ").strip()
    session.headers.update({"Cookie": cookie})

# ── Test connection ───────────────────────────────────────────────────────────

print("\n[1/7] Testing connection …")
try:
    r = session.get(f"{BASE_URL}/rest/api/user/current", verify=VERIFY_SSL, timeout=15)
    if r.status_code == 200:
        name = r.json().get("displayName", "Unknown")
        print(f"  ✓ Connected as: {name}")
    elif r.status_code == 401:
        print("  ✗ 401 Unauthorized — credentials rejected")
        sys.exit(1)
    else:
        print(f"  ✗ HTTP {r.status_code}")
        sys.exit(1)
except requests.exceptions.SSLError:
    print("  ✗ SSL Error — set VERIFY_SSL = False at top of script")
    sys.exit(1)
except requests.exceptions.RequestException as e:
    print(f"  ✗ {e}")
    sys.exit(1)

# ── LAYER 1: Search Confluence ────────────────────────────────────────────────

print(f"\n[2/7] LAYER 1 · Searching Confluence for: '{QUERY}' …")
escaped = QUERY.replace('"', '\\"')
cql = f'type=page AND (text~"{escaped}" OR title~"{escaped}")'
try:
    r = session.get(
        f"{BASE_URL}/rest/api/content/search",
        params={"cql": cql, "limit": MAX_RESULTS, "expand": EXPAND},
        verify=VERIFY_SSL,
        timeout=30,
    )
    r.raise_for_status()
    raw_search = r.json().get("results", [])
    print(f"  ✓ Found {len(raw_search)} pages")
    for i, p in enumerate(raw_search):
        print(f"    {i+1}. {p.get('title', '?')} (id: {p['id']})")
except requests.exceptions.HTTPError as e:
    status = e.response.status_code if e.response is not None else "?"
    print(f"  ✗ Search failed (HTTP {status})")
    if status == 401:
        print("    Credentials expired — get fresh cookies from browser")
    sys.exit(1)
except Exception as e:
    print(f"  ✗ {e}")
    sys.exit(1)

if not raw_search:
    print("  No results — try a different query")
    sys.exit(0)

# ── Parse pages ───────────────────────────────────────────────────────────────


def html_to_text(html):
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()


def extract_linked_ids(html):
    ids = set()
    if not html:
        return ids
    soup = BeautifulSoup(html, "html.parser")
    for ri in soup.find_all("ri:page"):
        cid = ri.get("ri:content-id")
        if cid:
            ids.add(cid)
    for a in soup.find_all("a", href=True):
        m = re.search(r"pageId=(\d+)", a["href"])
        if m:
            ids.add(m.group(1))
    return ids


search_docs = []
for page in raw_search:
    body_html = page.get("body", {}).get("storage", {}).get("value", "")
    text = html_to_text(body_html)
    labels = [l["name"] for l in page.get("metadata", {}).get("labels", {}).get("results", [])]
    ancestors = [str(a["id"]) for a in page.get("ancestors", [])]
    search_docs.append({
        "id": str(page["id"]),
        "title": page.get("title", "Untitled"),
        "text": text[:3000] if text else page.get("title", ""),
        "labels": labels,
        "ancestors": ancestors,
        "body_html": body_html,
    })

search_ids = {d["id"] for d in search_docs}

# ── Fetch linked pages ────────────────────────────────────────────────────────

print("\n[3/7] LAYER 1 · Fetching linked pages …")
known = {d["id"] for d in search_docs}
linked = set()
for d in search_docs:
    linked.update(extract_linked_ids(d.get("body_html", "")))
new_ids = list(linked - known)[:15]
print(f"  Found {len(linked)} links, {len(new_ids)} new pages to fetch")

extra_docs = []
for pid in new_ids:
    try:
        r = session.get(f"{BASE_URL}/rest/api/content/{pid}", params={"expand": EXPAND}, verify=VERIFY_SSL, timeout=15)
        if r.status_code == 200:
            page = r.json()
            body_html = page.get("body", {}).get("storage", {}).get("value", "")
            text = html_to_text(body_html)
            labels = [l["name"] for l in page.get("metadata", {}).get("labels", {}).get("results", [])]
            ancestors = [str(a["id"]) for a in page.get("ancestors", [])]
            extra_docs.append({
                "id": str(page["id"]),
                "title": page.get("title", "Untitled"),
                "text": text[:3000] if text else page.get("title", ""),
                "labels": labels,
                "ancestors": ancestors,
                "body_html": body_html,
            })
    except Exception:
        continue

print(f"  ✓ Fetched {len(extra_docs)} extra pages via links")
for d in extra_docs:
    print(f"    + {d['title']} (id: {d['id']})")

all_docs = search_docs + extra_docs

# ── LAYER 1: Entity extraction ────────────────────────────────────────────────

print("\n[4/7] LAYER 1 · Extracting entities (spaCy) …")
nlp = spacy.load("en_core_web_sm")

doc_entities = {}
for d in all_docs:
    doc = nlp(d["text"][:5000])
    ents = set()
    for ent in doc.ents:
        if ent.label_ in ENTITY_TYPES and len(ent.text.strip()) > 1:
            ents.add((ent.text.strip(), ent.label_))
    for m in JIRA_RE.finditer(d["text"]):
        ents.add((m.group(), "JIRA_TICKET"))
    doc_entities[d["id"]] = ents

total_ents = set()
for e in doc_entities.values():
    total_ents.update(e)
print(f"  ✓ Extracted {len(total_ents)} unique entities")

ent_by_type = defaultdict(list)
for ent_text, ent_label in sorted(total_ents):
    ent_by_type[ent_label].append(ent_text)
for etype, names in sorted(ent_by_type.items()):
    print(f"    {etype}: {', '.join(names[:10])}")

# ── LAYER 2: Build knowledge graph ───────────────────────────────────────────

print("\n[5/7] LAYER 2 · Building knowledge graph …")
G = nx.Graph()
id_set = {d["id"] for d in all_docs}

for d in all_docs:
    G.add_node(d["id"], title=d["title"], node_type="page")

entity_to_pages = defaultdict(set)
for d in all_docs:
    for ent_text, ent_label in doc_entities.get(d["id"], set()):
        ent_id = f"ent::{ent_text.lower()}"
        if not G.has_node(ent_id):
            G.add_node(ent_id, title=ent_text, node_type="entity", label=ent_label)
        G.add_edge(d["id"], ent_id, relation="mentions")
        entity_to_pages[ent_id].add(d["id"])

for ent_id, pages in entity_to_pages.items():
    plist = list(pages)
    for i in range(len(plist)):
        for j in range(i + 1, len(plist)):
            if not G.has_edge(plist[i], plist[j]):
                G.add_edge(plist[i], plist[j], relation=f"share entity: {G.nodes[ent_id]['title']}")

for d in all_docs:
    for lid in extract_linked_ids(d.get("body_html", "")):
        if lid in id_set and lid != d["id"] and not G.has_edge(d["id"], lid):
            G.add_edge(d["id"], lid, relation="links to")

label_map = defaultdict(list)
for d in all_docs:
    for label in d.get("labels", []):
        label_map[label].append(d["id"])
for label, pids in label_map.items():
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            if not G.has_edge(pids[i], pids[j]):
                G.add_edge(pids[i], pids[j], relation=f"label: {label}")

for d in all_docs:
    for anc_id in d.get("ancestors", []):
        if anc_id in id_set and anc_id != d["id"] and not G.has_edge(d["id"], anc_id):
            G.add_edge(d["id"], anc_id, relation="child of")

print(f"  ✓ Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
page_edges = [(u, v, d) for u, v, d in G.edges(data=True)
              if G.nodes.get(u, {}).get("node_type") == "page" and G.nodes.get(v, {}).get("node_type") == "page"]
print(f"  Page-to-page connections: {len(page_edges)}")
for u, v, data in page_edges[:10]:
    print(f"    {G.nodes[u]['title']}  —[{data['relation']}]—  {G.nodes[v]['title']}")

# ── LAYER 3: Retrieval ────────────────────────────────────────────────────────

print(f"\n[6/7] LAYER 3 · Hybrid retrieval for: '{QUERY}' …")
doc_texts = [d["text"] for d in all_docs]
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(doc_texts)
qv = vectorizer.transform([QUERY])
sims = cosine_similarity(qv, doc_vectors)[0]

query_doc = nlp(QUERY)
query_ents = set()
for ent in query_doc.ents:
    if ent.label_ in ENTITY_TYPES:
        query_ents.add((ent.text.strip(), ent.label_))
query_ent_ids = set()
for ent_text, _ in query_ents:
    eid = f"ent::{ent_text.lower()}"
    if G.has_node(eid):
        query_ent_ids.add(eid)

seed_ids = set()
ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
for i, score in ranked[:3]:
    if score >= 0.05:
        seed_ids.add(all_docs[i]["id"])

for eid in query_ent_ids:
    for neighbor in G.neighbors(eid):
        if G.nodes[neighbor].get("node_type") == "page":
            seed_ids.add(neighbor)

graph_page_ids = set()
for sid in seed_ids:
    dists = nx.single_source_shortest_path_length(G, sid, cutoff=2)
    for nid, hops in dists.items():
        if G.nodes.get(nid, {}).get("node_type") == "page":
            graph_page_ids.add(nid)

trad_results = []
for i, d in enumerate(all_docs):
    if d["id"] in search_ids:
        trad_results.append((d, float(sims[i])))
trad_results.sort(key=lambda x: x[1], reverse=True)

graph_results = []
for i, d in enumerate(all_docs):
    if d["id"] in graph_page_ids or d["id"] in search_ids:
        source = "search" if d["id"] in search_ids else "graph"
        graph_results.append((d, float(sims[i]), source))
graph_results.sort(key=lambda x: (x[2] != "search", -x[1]))

# ── LAYER 3: Answer generation ────────────────────────────────────────────────

print(f"\n[7/7] LAYER 3 · Generating answers …")


def generate_answer(results, query):
    if not results:
        return "No relevant documents found."
    parts = []
    query_words = set(query.lower().split())
    for doc_data in results[:6]:
        d = doc_data[0] if isinstance(doc_data, tuple) else doc_data
        sentences = re.split(r"(?<=[.!?])\s+", d["text"])
        scored = []
        for s in sentences:
            if len(s.strip()) < 15:
                continue
            overlap = len(query_words & set(s.lower().split()))
            scored.append((overlap, s.strip()))
        scored.sort(key=lambda x: x[0], reverse=True)
        best = [s for o, s in scored[:2] if o > 0]
        for s in best:
            if not s.endswith((".", "!", "?")):
                s += "."
            parts.append(f"  {s} [source: {d['title']}]")
    return "\n".join(parts) if parts else "Relevant pages found but no specific sentences matched."


# ── Results ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("TRADITIONAL RAG (flat search)")
print("=" * 60)
print(f"Documents returned: {len(trad_results)}")
for d, score in trad_results:
    print(f"  [{score:.2f}] {d['title']}")

trad_answer = generate_answer(trad_results, QUERY)
print(f"\nAnswer:\n{trad_answer}")

print("\n" + "=" * 60)
print("GRAPH RAG (search + graph expansion)")
print("=" * 60)
print(f"Documents returned: {len(graph_results)}")
for d, score, source in graph_results:
    tag = "SEARCH" if source == "search" else "GRAPH"
    print(f"  [{score:.2f}] [{tag}] {d['title']}")

graph_answer = generate_answer([(d,) if not isinstance(d, tuple) else d for d, s, src in graph_results], QUERY)
print(f"\nAnswer:\n{graph_answer}")

extra = len(graph_results) - len(trad_results)
print(f"\n{'=' * 60}")
print(f"SUMMARY")
print(f"{'=' * 60}")
print(f"  Pages from search:    {len(trad_results)}")
print(f"  Extra via graph:      {extra}")
print(f"  Total entities:       {len(total_ents)}")
print(f"  Graph nodes:          {G.number_of_nodes()}")
print(f"  Graph edges:          {G.number_of_edges()}")
print(f"  Page-page connections: {len(page_edges)}")
