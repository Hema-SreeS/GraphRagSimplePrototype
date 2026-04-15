"""
Test the full 3-layer pipeline locally with simulated Confluence data.
Verifies: spaCy NER, graph building, hybrid retrieval, answer generation.
"""

import re
from collections import defaultdict

import networkx as nx
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

QUERY = "Dev Support Process"
JIRA_RE = re.compile(r"\b[A-Z]{2,10}-\d{1,6}\b")
ENTITY_TYPES = {"ORG", "PRODUCT", "PERSON", "GPE", "EVENT", "FAC", "WORK_OF_ART", "LAW"}

MOCK_PAGES = [
    {"id": "p1", "title": "Dev Support Process", "text": "The Dev Support Process at Trimble defines how engineering teams handle production incidents. DAEA team follows the escalation procedure through Jira ticket AXP-4284. Support requests are routed via the Intelligent Support Portal.", "labels": ["support", "process"], "ancestors": [], "body_html": ""},
    {"id": "p2", "title": "Incident Escalation Runbook", "text": "Runbook for incident escalation in Trimble DAEA. When a P1 incident occurs, the on-call engineer triages via PagerDuty and updates Jira. The Admin Console permissions must be verified before escalation.", "labels": ["runbook", "incident"], "ancestors": [], "body_html": ""},
    {"id": "p3", "title": "Admin Console Permissions", "text": "Admin Console manages user roles and support permissions across Trimble platforms. Data migration script AXP-4284 populates existing users. The Dev Support Process references this for access control.", "labels": ["admin", "permissions"], "ancestors": [], "body_html": ""},
    {"id": "p4", "title": "EMS Integration Architecture", "text": "EMS integration connects the Intelligent Support Portal to the equipment management system for real-time diagnostics and alerts at Trimble.", "labels": ["ems", "architecture"], "ancestors": [], "body_html": ""},
    {"id": "p5", "title": "API Gateway Configuration", "text": "API Gateway handles authentication and rate limiting for all Trimble microservices. OAuth2 tokens are validated before routing to backend services.", "labels": ["api", "config"], "ancestors": [], "body_html": ""},
    {"id": "p6", "title": "Team Onboarding Guide", "text": "New engineers joining Trimble DAEA must complete the onboarding checklist. This includes access to Confluence, Jira, and the Dev Support Process documentation.", "labels": ["onboarding"], "ancestors": [], "body_html": ""},
]

print("=" * 60)
print(f"Testing 3-layer pipeline with query: '{QUERY}'")
print(f"Mock dataset: {len(MOCK_PAGES)} pages")
print("=" * 60)

# ── LAYER 1: Entity extraction ────────────────────────────────────────────────

print("\n[LAYER 1] Loading spaCy model …")
nlp = spacy.load("en_core_web_sm")
print("  OK spaCy loaded")

print("[LAYER 1] Extracting entities …")
doc_entities = {}
for d in MOCK_PAGES:
    doc = nlp(d["text"][:5000])
    ents = set()
    for ent in doc.ents:
        if ent.label_ in ENTITY_TYPES and len(ent.text.strip()) > 1:
            ents.add((ent.text.strip(), ent.label_))
    for m in JIRA_RE.finditer(d["text"]):
        ents.add((m.group(), "JIRA_TICKET"))
    doc_entities[d["id"]] = ents
    print(f"  {d['title']}: {[e[0] for e in ents]}")

total_ents = set()
for e in doc_entities.values():
    total_ents.update(e)
print(f"  OK Total unique entities: {len(total_ents)}")

# ── LAYER 2: Knowledge graph ─────────────────────────────────────────────────

print("\n[LAYER 2] Building knowledge graph …")
G = nx.Graph()
id_set = {d["id"] for d in MOCK_PAGES}

for d in MOCK_PAGES:
    G.add_node(d["id"], title=d["title"], node_type="page")

entity_to_pages = defaultdict(set)
for d in MOCK_PAGES:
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

label_map = defaultdict(list)
for d in MOCK_PAGES:
    for label in d.get("labels", []):
        label_map[label].append(d["id"])
for label, pids in label_map.items():
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            if not G.has_edge(pids[i], pids[j]):
                G.add_edge(pids[i], pids[j], relation=f"label: {label}")

page_edges = [(u, v, d) for u, v, d in G.edges(data=True)
              if G.nodes.get(u, {}).get("node_type") == "page" and G.nodes.get(v, {}).get("node_type") == "page"]
print(f"  OK Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
print(f"  OK Page-to-page connections: {len(page_edges)}")
for u, v, data in page_edges:
    print(f"    {G.nodes[u]['title']}  —[{data['relation']}]—  {G.nodes[v]['title']}")

# ── LAYER 3: Retrieval ────────────────────────────────────────────────────────

print(f"\n[LAYER 3] Hybrid retrieval for '{QUERY}' …")
doc_texts = [d["text"] for d in MOCK_PAGES]
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(doc_texts)
qv = vectorizer.transform([QUERY])
sims = cosine_similarity(qv, doc_vectors)[0]

search_ids = set()
ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
for i, score in ranked[:3]:
    if score >= 0.05:
        search_ids.add(MOCK_PAGES[i]["id"])

query_doc = nlp(QUERY)
query_ent_ids = set()
for ent in query_doc.ents:
    if ent.label_ in ENTITY_TYPES:
        eid = f"ent::{ent.text.strip().lower()}"
        if G.has_node(eid):
            query_ent_ids.add(eid)

seed_ids = set(search_ids)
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

# ── Answer generation ─────────────────────────────────────────────────────────

def generate_answer(doc_list, query):
    parts = []
    query_words = set(query.lower().split())
    for d in doc_list[:6]:
        sentences = re.split(r"(?<=[.!?])\s+", d["text"])
        scored = [(len(query_words & set(s.lower().split())), s.strip()) for s in sentences if len(s.strip()) >= 15]
        scored.sort(key=lambda x: x[0], reverse=True)
        for overlap, s in scored[:2]:
            if overlap > 0:
                if not s.endswith((".", "!", "?")):
                    s += "."
                parts.append(f"  {s} [source: {d['title']}]")
    return "\n".join(parts) if parts else "  No specific sentences matched."

# ── Results ───────────────────────────────────────────────────────────────────

trad_docs = [MOCK_PAGES[i] for i, _ in ranked if MOCK_PAGES[i]["id"] in search_ids]
graph_docs = [d for d in MOCK_PAGES if d["id"] in graph_page_ids]

print("\n" + "=" * 60)
print("TRADITIONAL RAG")
print("=" * 60)
print(f"Documents: {len(trad_docs)}")
for d in trad_docs:
    idx = next(i for i, x in enumerate(MOCK_PAGES) if x["id"] == d["id"])
    print(f"  [{sims[idx]:.2f}] {d['title']}")
print(f"\nAnswer:\n{generate_answer(trad_docs, QUERY)}")

print("\n" + "=" * 60)
print("GRAPH RAG")
print("=" * 60)
print(f"Documents: {len(graph_docs)}")
for d in graph_docs:
    idx = next(i for i, x in enumerate(MOCK_PAGES) if x["id"] == d["id"])
    tag = "SEARCH" if d["id"] in search_ids else "GRAPH"
    print(f"  [{sims[idx]:.2f}] [{tag}] {d['title']}")
print(f"\nAnswer:\n{generate_answer(graph_docs, QUERY)}")

extra = len(graph_docs) - len(trad_docs)
print(f"\n{'=' * 60}")
print(f"SUMMARY")
print(f"{'=' * 60}")
print(f"  Traditional RAG docs:  {len(trad_docs)}")
print(f"  Graph RAG docs:        {len(graph_docs)}  (+{extra} via graph)")
print(f"  Entities extracted:    {len(total_ents)}")
print(f"  Graph nodes:           {G.number_of_nodes()}")
print(f"  Graph edges:           {G.number_of_edges()}")
print(f"  Page-page edges:       {len(page_edges)}")

if extra > 0:
    print(f"\n  OK SUCCESS: Graph RAG discovered {extra} additional documents!")
else:
    print(f"\n  WARN Graph RAG found same docs as Traditional — graph may need more connections")
