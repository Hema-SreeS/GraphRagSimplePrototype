import os
import re
import tempfile
from collections import defaultdict

import networkx as nx
import requests
import spacy
import streamlit as st
from bs4 import BeautifulSoup
from pyvis.network import Network
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Graph RAG — Trimble", page_icon="🧠", layout="wide")

# ═══════════════════════════════════════════════════════════════════════════════
# spaCy NLP model (cached once across reruns)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")

NLP = load_nlp()

JIRA_RE = re.compile(r"\b[A-Z]{2,10}-\d{1,6}\b")
ENTITY_TYPES = {"ORG", "PRODUCT", "PERSON", "GPE", "EVENT", "FAC", "WORK_OF_ART", "LAW"}

# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — INGESTION
# ═══════════════════════════════════════════════════════════════════════════════

EXPAND = "body.storage,metadata.labels,ancestors,space"


def _build_session(auth_method, credential, credential_extra=""):
    s = requests.Session()
    s.headers.update({"Accept": "application/json"})
    credential = credential.strip()
    credential_extra = credential_extra.strip()
    if auth_method == "Personal Access Token":
        s.headers.update({"Authorization": f"Bearer {credential}"})
    elif auth_method == "Basic Auth (username + password)":
        s.auth = (credential, credential_extra)
    elif auth_method == "Full Cookie String":
        s.headers.update({"Cookie": credential})
    return s


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "about", "between",
    "through", "after", "before", "above", "below", "and", "or", "but",
    "not", "no", "if", "then", "than", "that", "this", "it", "its",
    "what", "which", "who", "whom", "how", "when", "where", "why",
    "all", "each", "every", "both", "few", "more", "most", "some",
    "any", "we", "our", "i", "my", "me", "you", "your", "he", "she",
}


PAGE_URL_RE = re.compile(r"pages/(\d+)")
PAGE_ID_RE = re.compile(r"pageId=(\d+)")


def _cql_search(session, base_url, cql, max_results, verify_ssl):
    try:
        resp = session.get(
            f"{base_url}/rest/api/content/search",
            params={"cql": cql, "limit": max_results, "expand": EXPAND},
            verify=verify_ssl,
            timeout=30,
        )
        if resp.status_code == 400:
            return [], f"CQL 400: {cql}"
        resp.raise_for_status()
        results = resp.json().get("results", [])
        return results, f"CQL OK ({len(results)} results): {cql}"
    except Exception as e:
        return [], f"CQL ERROR: {e}"


def _fetch_page_by_id(session, base_url, page_id, verify_ssl):
    try:
        resp = session.get(
            f"{base_url}/rest/api/content/{page_id}",
            params={"expand": EXPAND},
            verify=verify_ssl,
            timeout=15,
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def _extract_page_id_from_query(query):
    """If the query contains a Confluence URL or page ID, extract it."""
    m = PAGE_URL_RE.search(query)
    if m:
        return m.group(1)
    m = PAGE_ID_RE.search(query)
    if m:
        return m.group(1)
    if query.strip().isdigit() and len(query.strip()) > 5:
        return query.strip()
    return None


def _title_similarity(title, query):
    """Simple word-overlap ratio between a page title and the query."""
    t_words = set(title.lower().split())
    q_words = {w.lower() for w in query.split() if len(w) > 1}
    if not q_words:
        return 0.0
    return len(t_words & q_words) / len(q_words)


def search_confluence(session, base_url, query, max_results=10, verify_ssl=True, space_key=None):
    debug_log = []
    escaped = query.replace('"', '\\"')
    space_clause = f'space="{space_key}" AND ' if space_key else ""

    page_id = _extract_page_id_from_query(query)
    direct_page = None
    if page_id:
        direct_page = _fetch_page_by_id(session, base_url, page_id, verify_ssl)
        if direct_page:
            debug_log.append(f"Direct fetch: page {page_id} found — {direct_page.get('title', '?')}")
        else:
            debug_log.append(f"Direct fetch: page {page_id} NOT found (check permissions)")

    # Strategy 1: exact title match within space
    title_cql = f'{space_clause}type=page AND title="{escaped}"'
    title_results, log = _cql_search(session, base_url, title_cql, max_results, verify_ssl)
    debug_log.append(log)

    # Strategy 1b: if space-scoped exact title found nothing, try ALL spaces
    global_title_results = []
    if not title_results and space_key:
        global_cql = f'type=page AND title="{escaped}"'
        global_title_results, log = _cql_search(session, base_url, global_cql, max_results, verify_ssl)
        debug_log.append(f"(global fallback) {log}")

    # Strategy 2: fuzzy title match
    title_fuzzy_cql = f'{space_clause}type=page AND title~"{escaped}"'
    title_fuzzy, log = _cql_search(session, base_url, title_fuzzy_cql, max_results, verify_ssl)
    debug_log.append(log)

    # Strategy 3: text content search
    text_cql = f'{space_clause}type=page AND text~"{escaped}"'
    text_results, log = _cql_search(session, base_url, text_cql, max_results, verify_ssl)
    debug_log.append(log)

    # Strategy 4: keyword-based fallback (OR logic)
    keywords = [w for w in escaped.split() if w.lower() not in STOP_WORDS and len(w) > 2]
    kw_results = []
    if keywords and not (title_results or global_title_results or title_fuzzy or text_results):
        kw_title_cql = f'{space_clause}type=page AND ({" OR ".join(f"title~{w}" for w in keywords)})'
        kw_results, log = _cql_search(session, base_url, kw_title_cql, max_results, verify_ssl)
        debug_log.append(log)
    else:
        debug_log.append("Strategy 4 (keyword fallback): skipped")

    # Merge all results, then SORT by title relevance so exact/close matches come first
    seen_ids = set()
    all_pages = []

    if direct_page:
        pid = str(direct_page.get("id", ""))
        seen_ids.add(pid)
        all_pages.append(direct_page)

    for page in title_results + global_title_results + title_fuzzy + text_results + kw_results:
        pid = str(page.get("id", ""))
        if pid not in seen_ids:
            seen_ids.add(pid)
            all_pages.append(page)

    # Re-rank: pages whose title closely matches the query come first
    scored = []
    for page in all_pages:
        title = page.get("title", "")
        sim = _title_similarity(title, query)
        exact_bonus = 1.0 if title.lower().strip() == query.lower().strip() else 0.0
        scored.append((exact_bonus + sim, page))
    scored.sort(key=lambda x: x[0], reverse=True)

    merged = [page for _, page in scored[:max_results]]

    debug_log.append(f"Final merged: {len(merged)} pages (from {len(all_pages)} total)")
    for p in merged[:5]:
        tsim = _title_similarity(p.get("title", ""), query)
        debug_log.append(f"  [{p.get('id')}] (title_sim={tsim:.2f}) {p.get('title', '?')}")

    return merged, debug_log


def _html_to_text(html):
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()


def _extract_all_linked_ids(html):
    ids = set()
    if not html:
        return ids
    soup = BeautifulSoup(html, "html.parser")
    for ri in soup.find_all("ri:page"):
        cid = ri.get("ri:content-id")
        if cid:
            ids.add(cid)
    for a_tag in soup.find_all("a", href=True):
        m = re.search(r"pageId=(\d+)", a_tag["href"])
        if m:
            ids.add(m.group(1))
    return ids


def fetch_extra_pages(session, base_url, initial_docs, max_extra=15, verify_ssl=True):
    known = {d["id"] for d in initial_docs}
    linked = set()
    for d in initial_docs:
        linked.update(_extract_all_linked_ids(d.get("body_html", "")))
    new_ids = list(linked - known)[:max_extra]
    extra = []
    for pid in new_ids:
        try:
            resp = session.get(
                f"{base_url}/rest/api/content/{pid}",
                params={"expand": EXPAND},
                verify=verify_ssl,
                timeout=15,
            )
            if resp.status_code == 200:
                extra.append(resp.json())
        except requests.exceptions.RequestException:
            continue
    return extra


def parse_pages(raw_pages, base_url=""):
    docs = []
    for page in raw_pages:
        body_html = page.get("body", {}).get("storage", {}).get("value", "")
        text = _html_to_text(body_html)
        labels = [
            lbl["name"]
            for lbl in page.get("metadata", {}).get("labels", {}).get("results", [])
        ]
        ancestors = [str(a["id"]) for a in page.get("ancestors", [])]
        page_id = str(page["id"])
        web_link = page.get("_links", {}).get("webui", "")
        if web_link and base_url:
            conf_url = f"{base_url}{web_link}"
        else:
            conf_url = f"{base_url}/pages/viewpage.action?pageId={page_id}" if base_url else ""
        space_key = page.get("space", {}).get("key", "")
        docs.append({
            "id": page_id,
            "title": page.get("title", "Untitled"),
            "text": text[:3000] if text else page.get("title", ""),
            "labels": labels,
            "ancestors": ancestors,
            "body_html": body_html,
            "url": conf_url,
            "space_key": space_key,
        })
    return docs


def extract_entities(text):
    """Extract named entities + Jira ticket IDs from text."""
    doc = NLP(text[:5000])
    entities = set()
    for ent in doc.ents:
        if ent.label_ in ENTITY_TYPES and len(ent.text.strip()) > 1:
            entities.add((ent.text.strip(), ent.label_))
    for m in JIRA_RE.finditer(text):
        entities.add((m.group(), "JIRA_TICKET"))
    return entities


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 2 — KNOWLEDGE GRAPH
# ═══════════════════════════════════════════════════════════════════════════════

def build_knowledge_graph(docs, doc_entities):
    G = nx.Graph()
    id_set = {d["id"] for d in docs}

    for d in docs:
        G.add_node(d["id"], title=d["title"], node_type="page", text=d["text"][:200])

    entity_to_pages = defaultdict(set)
    for d in docs:
        ents = doc_entities.get(d["id"], set())
        for ent_text, ent_label in ents:
            ent_id = f"ent::{ent_text.lower()}"
            if not G.has_node(ent_id):
                G.add_node(ent_id, title=ent_text, node_type="entity", label=ent_label)
            G.add_edge(d["id"], ent_id, relation="mentions")
            entity_to_pages[ent_id].add(d["id"])

    for ent_id, pages in entity_to_pages.items():
        page_list = list(pages)
        for i in range(len(page_list)):
            for j in range(i + 1, len(page_list)):
                if not G.has_edge(page_list[i], page_list[j]):
                    ent_title = G.nodes[ent_id].get("title", "entity")
                    G.add_edge(page_list[i], page_list[j], relation=f"share entity: {ent_title}")

    for d in docs:
        for linked_id in _extract_all_linked_ids(d.get("body_html", "")):
            if linked_id in id_set and linked_id != d["id"] and not G.has_edge(d["id"], linked_id):
                G.add_edge(d["id"], linked_id, relation="links to")

    label_map = defaultdict(list)
    for d in docs:
        for label in d.get("labels", []):
            label_map[label].append(d["id"])
    for label, pids in label_map.items():
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                if not G.has_edge(pids[i], pids[j]):
                    G.add_edge(pids[i], pids[j], relation=f"label: {label}")

    for d in docs:
        for anc_id in d.get("ancestors", []):
            if anc_id in id_set and anc_id != d["id"] and not G.has_edge(d["id"], anc_id):
                G.add_edge(d["id"], anc_id, relation="child of")

    return G


def render_graph_html(G, search_ids, highlight_ids=None):
    """Render an interactive pyvis graph and return the HTML string."""
    net = Network(height="500px", width="100%", bgcolor="#0e1117", font_color="white")
    net.barnes_hut(gravity=-3000, central_gravity=0.3, spring_length=150)

    highlight = highlight_ids or set()

    for node_id, data in G.nodes(data=True):
        ntype = data.get("node_type", "page")
        title = data.get("title", str(node_id))
        label_text = title[:30] + "…" if len(title) > 30 else title

        if ntype == "entity":
            net.add_node(
                node_id, label=label_text, title=f"[{data.get('label', 'ENTITY')}] {title}",
                color="#f59e0b", shape="diamond", size=15,
            )
        elif node_id in search_ids:
            net.add_node(
                node_id, label=label_text, title=title,
                color="#ef4444", shape="dot", size=25,
            )
        elif node_id in highlight:
            net.add_node(
                node_id, label=label_text, title=title,
                color="#22c55e", shape="dot", size=22,
            )
        else:
            net.add_node(
                node_id, label=label_text, title=title,
                color="#6b7280", shape="dot", size=15,
            )

    for u, v, data in G.edges(data=True):
        net.add_edge(u, v, title=data.get("relation", ""), color="#374151")

    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, "graph.html")
    net.save_graph(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 3 — RETRIEVAL + GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def graph_retrieve(query, docs, doc_entities, vectorizer, doc_vectors, G, search_ids):
    """Hybrid retrieval: TF-IDF similarity + graph traversal from seed matches."""
    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, doc_vectors)[0]

    query_ents = extract_entities(query)
    query_ent_ids = set()
    for ent_text, _ in query_ents:
        eid = f"ent::{ent_text.lower()}"
        if G.has_node(eid):
            query_ent_ids.add(eid)

    seed_page_ids = set()
    ranked = sorted(enumerate(sims), key=lambda x: x[1], reverse=True)
    for i, score in ranked[:3]:
        if score >= 0.05:
            seed_page_ids.add(docs[i]["id"])

    for eid in query_ent_ids:
        for neighbor in G.neighbors(eid):
            if G.nodes[neighbor].get("node_type") == "page":
                seed_page_ids.add(neighbor)

    graph_page_ids = set()
    for sid in seed_page_ids:
        distances = nx.single_source_shortest_path_length(G, sid, cutoff=2)
        for nid, hops in distances.items():
            if G.nodes.get(nid, {}).get("node_type") == "page":
                graph_page_ids.add(nid)

    trad_results = []
    for i, d in enumerate(docs):
        if d["id"] in search_ids:
            trad_results.append({**d, "_score": float(sims[i]), "_source": "search"})
    trad_results.sort(key=lambda x: x["_score"], reverse=True)

    graph_results = []
    for i, d in enumerate(docs):
        if d["id"] in graph_page_ids or d["id"] in search_ids:
            source = "search" if d["id"] in search_ids else "graph"
            graph_results.append({**d, "_score": float(sims[i]), "_source": source})
    graph_results.sort(key=lambda x: (x["_source"] != "search", -x["_score"]))

    return trad_results, graph_results, sims, graph_page_ids


MIN_DISPLAY_SCORE = 0.08


def generate_answer(results, query):
    """Template-based answer generation — assembles cited snippets into a readable answer."""
    if not results:
        return "No relevant documents were found for this query."

    # Prioritize docs whose title closely matches the query
    title_matched = [d for d in results if _title_similarity(d.get("title", ""), query) >= 0.6]
    score_matched = [d for d in results if d.get("_score", 0) >= MIN_DISPLAY_SCORE]
    relevant = title_matched or score_matched or results[:3]

    query_keywords = {w.lower() for w in query.split() if w.lower() not in STOP_WORDS and len(w) > 1}
    min_overlap = max(1, len(query_keywords) // 3)

    sentences_by_source = []
    for d in relevant[:6]:
        doc_sentences = re.split(r"(?<=[.!?])\s+", d["text"])
        scored = []
        for s in doc_sentences:
            s = s.strip()
            if len(s) < 15:
                continue
            s_words = set(s.lower().split())
            overlap = len(query_keywords & s_words)
            scored.append((overlap, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        best = [s for _, s in scored[:3] if len(s) > 15]
        if best:
            sentences_by_source.append((d["title"], best))

    if not sentences_by_source:
        for d in relevant[:3]:
            first_sentences = re.split(r"(?<=[.!?])\s+", d["text"])[:3]
            cleaned = [s.strip() for s in first_sentences if len(s.strip()) > 15]
            if cleaned:
                sentences_by_source.append((d["title"], cleaned))

    if not sentences_by_source:
        titles = ", ".join(d["title"] for d in relevant[:4])
        return f"Relevant pages found: {titles}. Open them for detailed information."

    parts = []
    for title, sents in sentences_by_source:
        for s in sents:
            if not s.endswith((".", "!", "?")):
                s += "."
            parts.append(f"{s} **[source: {title}]**")

    return "\n\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Confluence auth
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.header("Confluence Connection")

    base_url = st.text_input("Confluence Base URL", value="https://confluence.trimble.tools")
    auth_method = st.selectbox(
        "Authentication",
        ["Full Cookie String", "Personal Access Token", "Basic Auth (username + password)"],
    )

    credential = ""
    credential_extra = ""

    if auth_method == "Full Cookie String":
        st.caption(
            "F12 → Network → click any request → "
            "Request Headers → Cookie → copy value"
        )
        credential = st.text_area("Cookie value", placeholder="JSESSIONID=…; AWSALB=…")
    elif auth_method == "Personal Access Token":
        credential = st.text_input("Token", type="password")
    elif auth_method == "Basic Auth (username + password)":
        credential = st.text_input("Username")
        credential_extra = st.text_input("Password", type="password")

    st.divider()
    space_filter = st.text_input(
        "Space key",
        value="DAEA",
        help="Limits search to one Confluence space. Leave empty to search all.",
    )
    verify_ssl = st.checkbox("Verify SSL", value=True)
    max_search = st.slider("Max search results", 5, 25, 10)

    test_btn = st.button("Test Connection", use_container_width=True)
    if test_btn and credential:
        sess = _build_session(auth_method, credential, credential_extra)
        try:
            r = sess.get(f"{base_url.rstrip('/')}/rest/api/user/current", verify=verify_ssl, timeout=15)
            if r.status_code == 200:
                st.success(f"Connected as **{r.json().get('displayName', 'Unknown')}**")
            else:
                st.error(f"HTTP {r.status_code} — check credentials.")
        except requests.exceptions.RequestException as e:
            st.error(str(e))


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown(
    "<h1 style='margin-bottom:0'>🧠 Graph RAG</h1>"
    "<p style='color:gray;margin-top:0'>The knowledge layer every Trimble agent needs</p>",
    unsafe_allow_html=True,
)

st.markdown(
    "Type any question — the system searches **all of Confluence**, extracts entities, "
    "builds a knowledge graph, and compares flat retrieval against graph-expanded retrieval."
)

query = st.text_input("Ask anything", placeholder="e.g.  Intelligent Support Portal EMS integration")

if not query:
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### Layer 1 · Ingestion")
        st.caption("Semantic chunking, entity extraction, metadata tagging, embedding generation")
    with col2:
        st.markdown("### Layer 2 · Knowledge Graph")
        st.caption("Entities linked by relationships — systems, APIs, incidents, teams")
    with col3:
        st.markdown("### Layer 3 · Retrieval + LLM")
        st.caption("Hybrid retrieval + grounded generation with source citations")
    st.stop()

if not credential:
    st.warning("Enter your Confluence credentials in the sidebar.")
    st.stop()

# ─── Pipeline execution with progress ────────────────────────────────────────

progress = st.progress(0, text="Layer 1 · Searching Confluence …")
session = _build_session(auth_method, credential, credential_extra)
base = base_url.rstrip("/")

try:
    raw_search, search_debug = search_confluence(
        session, base, query,
        max_results=max_search,
        verify_ssl=verify_ssl,
        space_key=space_filter.strip() or None,
    )
except requests.exceptions.HTTPError as exc:
    status = exc.response.status_code if exc.response is not None else "?"
    st.error(f"Confluence search failed (HTTP {status}). Check credentials / VPN.")
    st.stop()
except requests.exceptions.RequestException as exc:
    st.error(f"Search failed: {exc}")
    st.stop()

with st.expander("Search diagnostics (click to see what Confluence returned)", expanded=not raw_search):
    for entry in search_debug:
        st.text(entry)
    if raw_search:
        st.markdown("---")
        st.markdown(f"**{len(raw_search)} pages found. Top results:**")
        for p in raw_search[:8]:
            pid = p.get("id", "?")
            title = p.get("title", "?")
            tsim = _title_similarity(title, query)
            marker = " << BEST MATCH" if tsim >= 0.6 else ""
            st.text(f"  [{pid}] {title}  (title_sim={tsim:.0%}){marker}")

if not raw_search:
    st.warning("No results found in Confluence. Check diagnostics above.")
    st.stop()

best_title_sim = max(_title_similarity(p.get("title", ""), query) for p in raw_search)
if best_title_sim < 0.5:
    st.warning(
        f"None of the {len(raw_search)} results closely match **\"{query}\"** "
        f"(best title match: {best_title_sim:.0%}). "
        "This often means your **cookie has expired** — copy a fresh one from your browser "
        "(F12 > Network > any request > Cookie header)."
    )

search_docs = parse_pages(raw_search, base_url=base)
search_ids = {d["id"] for d in search_docs}

progress.progress(15, text="Layer 1 · Fetching linked pages …")
raw_extra = fetch_extra_pages(session, base, search_docs, verify_ssl=verify_ssl)
extra_docs = parse_pages(raw_extra, base_url=base) if raw_extra else []
all_docs = search_docs + extra_docs

progress.progress(30, text="Layer 1 · Extracting entities …")
doc_entities = {}
for d in all_docs:
    doc_entities[d["id"]] = extract_entities(d["text"])

total_entities = set()
for ents in doc_entities.values():
    total_entities.update(ents)

progress.progress(50, text="Layer 2 · Building knowledge graph …")
G = build_knowledge_graph(all_docs, doc_entities)

progress.progress(65, text="Layer 3 · Vectorising documents …")
doc_texts = [d["text"] for d in all_docs]
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(doc_texts)

progress.progress(80, text="Layer 3 · Hybrid retrieval + graph traversal …")
trad_results, graph_results, sims, graph_page_ids = graph_retrieve(
    query, all_docs, doc_entities, vectorizer, doc_vectors, G, search_ids,
)

progress.progress(90, text="Layer 3 · Generating answers …")
graph_answer = generate_answer(graph_results, query)

progress.progress(100, text="Done")

# ─── Metrics bar ──────────────────────────────────────────────────────────────

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Pages searched", len(search_docs))
m2.metric("Entities extracted", len(total_entities))
m3.metric("Graph connections", G.number_of_edges())

# ─── Graph RAG Results ────────────────────────────────────────────────────────

st.divider()
st.subheader("Graph RAG", divider="green")
st.caption("Search + entity graph traversal — related documents surfaced automatically")

with st.container(border=True):
    st.markdown("**Generated answer**")
    st.markdown(graph_answer)

graph_relevant = [d for d in graph_results if d["_score"] >= MIN_DISPLAY_SCORE or d["_source"] == "graph"]
graph_low = [d for d in graph_results if d["_score"] < MIN_DISPLAY_SCORE and d["_source"] != "graph"]

st.markdown(f"**Relevant documents ({len(graph_relevant)})**")
if not graph_relevant:
    st.warning("No documents scored above the relevance threshold.")
for d in graph_relevant:
    with st.container(border=True):
        tag = "from search" if d["_source"] == "search" else "discovered via graph"
        title_link = f"[{d['title']}]({d['url']})" if d.get("url") else f"**{d['title']}**"
        st.markdown(f"**{title_link}**")
        space_tag = f"Space: {d['space_key']}  ·  " if d.get("space_key") else ""
        st.caption(f"{space_tag}Relevance: {d['_score']:.2f}  ·  {tag}")
        st.write(d["text"][:300])
if graph_low:
    with st.expander(f"Low-relevance results ({len(graph_low)})"):
        for d in graph_low:
            link = f"[{d['title']}]({d['url']})" if d.get("url") else d["title"]
            st.caption(f"[{d['_score']:.2f}] {link}")

# ─── Knowledge graph visualization ───────────────────────────────────────────

st.divider()
st.subheader("Interactive Knowledge Graph")
st.caption(
    "Red = search results  ·  Green = discovered via graph  ·  "
    "Diamond = extracted entity  ·  Gray = other pages"
)

graph_html = render_graph_html(G, search_ids, highlight_ids=graph_page_ids - search_ids)
st.components.v1.html(graph_html, height=520, scrolling=False)

# ─── Entity detail ────────────────────────────────────────────────────────────

with st.expander(f"Extracted entities ({len(total_entities)})"):
    ent_by_type = defaultdict(list)
    for ent_text, ent_label in sorted(total_entities):
        ent_by_type[ent_label].append(ent_text)
    for etype, enames in sorted(ent_by_type.items()):
        st.markdown(f"**{etype}**: {', '.join(enames)}")

# ─── Graph connections detail ─────────────────────────────────────────────────

with st.expander(f"Graph edges ({G.number_of_edges()})"):
    page_edges = [
        (u, v, d) for u, v, d in G.edges(data=True)
        if G.nodes.get(u, {}).get("node_type") == "page"
        and G.nodes.get(v, {}).get("node_type") == "page"
    ]
    if page_edges:
        for u, v, data in page_edges[:30]:
            u_title = G.nodes[u].get("title", u)
            v_title = G.nodes[v].get("title", v)
            st.markdown(f"- **{u_title}** — *{data.get('relation', 'related')}* — **{v_title}**")
    else:
        st.info("No direct page-to-page connections found.")

st.divider()
st.info(
    '**Key Insight** — "Graph RAG retrieves *understanding*, not just documents."',
    icon="💡",
)
