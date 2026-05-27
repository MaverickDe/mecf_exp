"""
MECF Experiment: Distributed Memory Mechanisms for Persistent Knowledge in AI Agents
=====================================================================================
Validates three core claims of the MECF paper:

  Claim 1 — Mutation Accuracy  : MECF correctly resolves contradictory facts
                                  (Algorithm 1, Section III-E, Equation 4)
  Claim 2 — Temporal Recall    : MECF reconstructs past beliefs at specific
                                  timestamps (Algorithm 2 line 2, Section III-F)
  Claim 3 — Context Density    : MECF salience budgeting yields higher context
                                  precision than plain top-k RAG
                                  (Equation 6, Section III-F)

Embeddings : TF-IDF (sklearn) — fully local, no downloads.
Contradiction detection : entity + task_state overlap (mirrors Section III-E
  definition of conflicting facts sharing the same entity set and domain).
Retrieval   : entity-weighted hybrid score (Equation 3).
"""

import math
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
from dataclasses import dataclass, field
from typing import List, Optional, Dict

# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES — aligned with Section III-B, Equation 2
# e_i = (c_i, t_i, E_i, D_i, s_i)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MemoryNode:
    """
    One stored fact in the MECF graph.
    valid_from / valid_until implement the temporal versioning protocol
    described in Section III-E.
    confidence = kappa_f in [0,1] used in Equation 4 (truth revision score).
    """
    node_id:     int
    content:     str            # c_i  — semantic content
    timestamp:   int            # t_i  — event timestamp
    entities:    List[str]      # E_i  — participating entities
    task_state:  str            # s_i  — task domain label
    valid_from:  int            # temporal validity start
    valid_until: Optional[int]  # temporal validity end; None = active
    confidence:  float          # kappa_f ∈ [0,1]
    archived:    bool = False
    embedding:   Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class ConversationEvent:
    """Raw event before ingestion — maps to perception layer (Section III-B)."""
    turn:       int
    content:    str
    entities:   List[str]
    task_state: str


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC DATASET
# 20 conversation turns; 3 contradiction pairs at known turns.
# Ground truth is fully determined so accuracy metrics are exact.
# ─────────────────────────────────────────────────────────────────────────────

EVENTS = [
    # ── Initial facts (turns 1-5) ────────────────────────────────────────────
    ConversationEvent(1,  "The user name is Chidi Okeke.",
                      ["user","identity"],       "identity"),
    ConversationEvent(2,  "The user is a software engineer.",
                      ["user","role"],            "role"),
    ConversationEvent(3,  "The user budget is 50000 NGN.",
                      ["user","budget"],          "financial"),   # ← will be superseded
    ConversationEvent(4,  "The user prefers Python for projects.",
                      ["user","language"],        "preference"),  # ← will be superseded
    ConversationEvent(5,  "The user lives in Lagos.",
                      ["user","location"],        "location"),    # ← will be superseded
    # ── Stable context (turns 6-15) ──────────────────────────────────────────
    ConversationEvent(6,  "The user is working on a machine learning project.",
                      ["user","project"],         "task"),
    ConversationEvent(7,  "The project deadline is end of June.",
                      ["project","deadline"],     "task"),
    ConversationEvent(8,  "The user has a team of three developers.",
                      ["user","team"],            "task"),
    ConversationEvent(9,  "The user preferred database is PostgreSQL.",
                      ["user","database"],        "preference"),
    ConversationEvent(10, "The user attends weekly standups.",
                      ["user","team"],            "routine"),
    ConversationEvent(11, "The user uses VSCode as primary editor.",
                      ["user","editor"],          "preference"),
    ConversationEvent(12, "The project is deployed on AWS.",
                      ["project","infrastructure"],"task"),
    ConversationEvent(13, "The user manager is Dr Emem.",
                      ["user","manager"],         "social"),
    ConversationEvent(14, "The team uses Git for version control.",
                      ["team","vcs"],             "task"),
    ConversationEvent(15, "The user reads technical papers on weekends.",
                      ["user","habit"],           "routine"),
    # ── Contradictions injected (turns 16-20) ────────────────────────────────
    ConversationEvent(16, "The user attended a conference in Abuja.",
                      ["user","event"],           "event"),
    ConversationEvent(17, "The user joined a new project in Abuja.",
                      ["user","project"],         "task"),
    # Contradiction 1: location — supersedes turn 5
    ConversationEvent(18, "The user has relocated and now lives in Abuja.",
                      ["user","location"],        "location"),
    # Contradiction 2: budget — supersedes turn 3
    ConversationEvent(19, "The user budget has increased to 120000 NGN.",
                      ["user","budget"],          "financial"),
    # Contradiction 3: language — supersedes turn 4
    ConversationEvent(20, "The user now uses JavaScript for all projects.",
                      ["user","language"],        "preference"),
]

# ── All text used to fit the TF-IDF vocabulary ───────────────────────────────
_EXTRA_QUERIES = [
    "Where does the user live?",
    "What is the user budget?",
    "What language does the user prefer?",
    "Tell me about the user work situation and preferences.",
]
ALL_TEXT = [e.content for e in EVENTS] + _EXTRA_QUERIES

# ── Ground truth tables ───────────────────────────────────────────────────────

# Mutation: queried at turn 25 (after all contradictions applied)
MUTATION_GT = [
    {
        "query":     "Where does the user live?",
        "correct_id": 17,   # node_id of turn 18 (0-indexed → 17)
        "wrong_id":   4,    # node_id of turn 5
        "entities":  ["user","location"],
        "task_state":"location",
    },
    {
        "query":     "What is the user budget?",
        "correct_id": 18,   # node_id of turn 19
        "wrong_id":   2,    # node_id of turn 3
        "entities":  ["user","budget"],
        "task_state":"financial",
    },
    {
        "query":     "What language does the user prefer?",
        "correct_id": 19,   # node_id of turn 20
        "wrong_id":   3,    # node_id of turn 4
        "entities":  ["user","language"],
        "task_state":"preference",
    },
]

# Temporal: query at specific past or future turns
TEMPORAL_GT = [
    # Before supersession → should return OLD fact
    {"query":"Where does the user live?",    "ask_at":10,
     "correct_id":4,  "entities":["user","location"]},
    {"query":"What is the user budget?",     "ask_at":15,
     "correct_id":2,  "entities":["user","budget"]},
    {"query":"What language does the user prefer?", "ask_at":12,
     "correct_id":3,  "entities":["user","language"]},
    # After supersession → should return NEW fact
    {"query":"Where does the user live?",    "ask_at":25,
     "correct_id":17, "entities":["user","location"]},
    {"query":"What is the user budget?",     "ask_at":25,
     "correct_id":18, "entities":["user","budget"]},
]

# Context density: relevant node_ids for the work/preference query
DENSITY_GT = {
    "Tell me about the user work situation and preferences.":
        [1, 3, 5, 6, 7, 8, 11, 13, 19]  # 0-indexed node ids
}


# ─────────────────────────────────────────────────────────────────────────────
# EMBEDDER — TF-IDF, fully local
# ─────────────────────────────────────────────────────────────────────────────

class Embedder:
    def __init__(self, corpus: List[str]):
        self.vec = TfidfVectorizer(ngram_range=(1,2))
        self.vec.fit(corpus)

    def encode(self, texts: List[str]) -> np.ndarray:
        return self.vec.transform(texts).toarray()


# ─────────────────────────────────────────────────────────────────────────────
# MECF MEMORY SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

class MECFMemory:
    """
    Implements:
      Section III-C  — three-tier storage, Equation 3 hybrid score
      Section III-D  — dual-stream pipeline (fast + slow paths)
      Section III-E  — Algorithm 1 mutation resolution, Equation 4
      Section III-F  — Algorithm 2 CAVL, Equation 6 salience score
    """

    def __init__(self, embedder: Embedder,
                 alpha=0.5, beta=0.3, gamma=0.2, delta=0.05,
                 lambda_s=0.5, lambda_c=0.3, lambda_t=0.2):
        self.emb       = embedder
        self.alpha     = alpha      # Equation 3
        self.beta      = beta       # Equation 3
        self.gamma     = gamma      # Equation 3
        self.delta     = delta      # decay rate
        self.lambda_s  = lambda_s   # Equation 6
        self.lambda_c  = lambda_c   # Equation 6
        self.lambda_t  = lambda_t   # Equation 6

        self.working_cache: List[MemoryNode] = []   # Tier 1
        self.graph = nx.DiGraph()                   # Tier 2 graph
        self.active_nodes: List[MemoryNode] = []    # Tier 2 vector index
        self.archive: List[MemoryNode] = []         # Tier 3
        self._ctr = 0

    # ── Fast path (Section III-D) ─────────────────────────────────────────────
    def ingest(self, event: ConversationEvent, confidence: float = 0.9):
        emb  = self.emb.encode([event.content])[0]
        node = MemoryNode(
            node_id    = self._ctr,
            content    = event.content,
            timestamp  = event.turn,
            entities   = event.entities,
            task_state = event.task_state,
            valid_from = event.turn,
            valid_until= None,
            confidence = confidence,
            embedding  = emb,
        )
        self._ctr += 1

        # Tier 1
        self.working_cache.append(node)
        if len(self.working_cache) > 5:
            self.working_cache.pop(0)

        # Tier 2 — graph edges to entity-sharing nodes
        self.graph.add_node(node.node_id, data=node)
        for ex in self.active_nodes:
            shared = set(node.entities) & set(ex.entities)
            if shared:
                w = len(shared) / max(len(node.entities), len(ex.entities))
                self.graph.add_edge(ex.node_id, node.node_id, weight=w)

        self.active_nodes.append(node)

    # ── Slow path / Algorithm 1 (Section III-D, III-E) ───────────────────────
    def consolidate(self, current_time: int):
        """
        Slow path of the dual-stream pipeline (Section III-D).
        Contradiction detection: two facts conflict when they share the same
        entity set AND task_state — directly implementing the definition in
        Section III-E ('a new fact f' contradicts an existing fact f').
        Calls _resolve_mutation (Algorithm 1) for each conflicting pair.
        """
        checked = set()
        nodes   = list(self.active_nodes)
        for i, a in enumerate(nodes):
            for b in nodes[i+1:]:
                pair = tuple(sorted([a.node_id, b.node_id]))
                if pair in checked:
                    continue
                checked.add(pair)
                # Contradiction condition: same entity set + same task domain
                if (set(a.entities) == set(b.entities) and
                        a.task_state == b.task_state):
                    self._resolve_mutation([a, b], current_time)

    def _resolve_mutation(self, candidates: List[MemoryNode],
                          current_time: int):
        """
        Algorithm 1 (Section III-E).
        Truth revision score (Equation 4):
          S_i = kappa_f * exp(-delta*(t - valid_from(f))) * |E_f|
        Winner → active.  Losers → archived with valid_until set.
        """
        scores = {}
        for n in candidates:
            age     = current_time - n.valid_from
            recency = math.exp(-self.delta * age)
            scores[n.node_id] = n.confidence * recency * len(n.entities)

        winner_id = max(scores, key=scores.get)   # f* = argmax S_i

        for n in candidates:
            if n.node_id != winner_id and n in self.active_nodes:
                n.valid_until = current_time   # Algorithm 1 line 11
                n.archived    = True
                self.active_nodes.remove(n)
                self.archive.append(n)         # Algorithm 1 line 12

    # ── Equation 3: Hybrid relevance score (Section III-C) ───────────────────
    def _hybrid_score(self, node: MemoryNode, q_emb: np.ndarray,
                      q_entities: List[str], current_time: int) -> float:
        """
        Equation 3:
          Score(m) = alpha*sim(m,q) + beta*graphrel(m) + gamma*decay(m,t)
        Entity overlap is folded into sim via a bonus so that facts sharing
        the queried entity are scored higher — mirrors how MECF uses entity
        memory to guide retrieval (Section III-B).
        """
        tfidf_sim = cos_sim(node.embedding.reshape(1,-1),
                            q_emb.reshape(1,-1))[0][0]
        entity_overlap = len(set(node.entities) & set(q_entities)) / \
                         max(len(node.entities), len(q_entities), 1)
        sim = 0.6 * tfidf_sim + 0.4 * entity_overlap   # combined sim

        try:
            centrality = nx.betweenness_centrality(self.graph)
            graphrel   = centrality.get(node.node_id, 0.0)
        except Exception:
            graphrel = 0.0

        decay = math.exp(-self.delta * (current_time - node.timestamp))
        return self.alpha * sim + self.beta * graphrel + self.gamma * decay

    # ── Equation 6: Salience score (Section III-F) ───────────────────────────
    def _salience_score(self, node: MemoryNode, q_emb: np.ndarray,
                        q_entities: List[str], current_time: int) -> float:
        """
        Equation 6:
          Omega_i = lambda_s*sim + lambda_c*graphrel + lambda_t*decay
        """
        tfidf_sim = cos_sim(node.embedding.reshape(1,-1),
                            q_emb.reshape(1,-1))[0][0]
        entity_overlap = len(set(node.entities) & set(q_entities)) / \
                         max(len(node.entities), len(q_entities), 1)
        sim = 0.6 * tfidf_sim + 0.4 * entity_overlap

        try:
            centrality = nx.betweenness_centrality(self.graph)
            graphrel   = centrality.get(node.node_id, 0.0)
        except Exception:
            graphrel = 0.0

        decay = math.exp(-self.delta * (current_time - node.timestamp))
        return self.lambda_s * sim + self.lambda_c * graphrel + self.lambda_t * decay

    # ── Algorithm 2: CAVL (Section III-F) ────────────────────────────────────
    def cavl_retrieve(self, query: str, current_time: int,
                      q_entities: List[str],
                      token_budget: int = 200) -> List[MemoryNode]:
        """
        Algorithm 2 (CAVL) — Section III-F.

        1. Temporal filter: valid_from(m) <= t <= valid_until(m)
        2. Hybrid score retrieval (Equation 3)
        3. Topological ordering (causal consistency)
        4. Salience knapsack selection (Equation 6)
        5. Contradiction pass
        """
        q_emb = self.emb.encode([query])[0]

        # Step 1 — Temporal filter (Algorithm 2 line 2)
        valid = [
            n for n in self.active_nodes
            if n.valid_from <= current_time and
               (n.valid_until is None or n.valid_until >= current_time)
        ]
        # Also include archived nodes valid at current_time
        # (for temporal recall at past timestamps)
        valid += [
            n for n in self.archive
            if n.valid_from <= current_time and
               n.valid_until is not None and
               n.valid_until > current_time
        ]

        # Step 2 — Hybrid score (Equation 3)
        scored = sorted(
            [(n, self._hybrid_score(n, q_emb, q_entities, current_time))
             for n in valid],
            key=lambda x: x[1], reverse=True
        )
        candidates = [n for n, _ in scored[:15]]

        # Step 3 — Topological ordering by timestamp
        candidates.sort(key=lambda n: n.timestamp)

        # Step 4 — Salience knapsack (Equation 6)
        salience = sorted(
            [(n, self._salience_score(n, q_emb, q_entities, current_time))
             for n in candidates],
            key=lambda x: x[1], reverse=True
        )
        selected = []
        budget   = token_budget
        for n, _ in salience:
            cost = len(n.content.split())
            if cost <= budget:
                selected.append(n)
                budget -= cost

        return selected


# ─────────────────────────────────────────────────────────────────────────────
# RAG BASELINE — flat vector store, top-k cosine similarity only
# No temporal filter, no mutation resolution, no graph.
# 'Flat vector databases... fail to handle memory mutation' — Section I.
# ─────────────────────────────────────────────────────────────────────────────

class RAGBaseline:
    def __init__(self, embedder: Embedder):
        self.emb   = embedder
        self.facts: List[MemoryNode] = []

    def ingest(self, event: ConversationEvent):
        emb  = self.emb.encode([event.content])[0]
        node = MemoryNode(
            node_id    = len(self.facts),
            content    = event.content,
            timestamp  = event.turn,
            entities   = event.entities,
            task_state = event.task_state,
            valid_from = event.turn,
            valid_until= None,
            confidence = 0.8,
            embedding  = emb,
        )
        self.facts.append(node)

    def retrieve(self, query: str, q_entities: List[str],
                 top_k: int = 5) -> List[MemoryNode]:
        """
        Top-k cosine similarity — no temporal awareness.
        'Treats all stored embeddings as temporally equivalent' — Section IV-A.
        """
        q_emb = self.emb.encode([query])[0]
        scored = sorted(
            self.facts,
            key=lambda n: (
                0.6 * cos_sim(n.embedding.reshape(1,-1),
                              q_emb.reshape(1,-1))[0][0] +
                0.4 * len(set(n.entities) & set(q_entities)) /
                      max(len(n.entities), len(q_entities), 1)
            ),
            reverse=True
        )
        return scored[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 1 — MUTATION ACCURACY
# ─────────────────────────────────────────────────────────────────────────────

def run_mutation_experiment(mecf: MECFMemory, rag: RAGBaseline,
                            all_nodes: List[MemoryNode]) -> Dict:
    """
    Validates Algorithm 1 (Section III-E) and Equation 4.
    At turn 25, queries both systems on each contradiction topic.
    Checks whether node_id of returned top result matches ground truth.
    """
    print("\n" + "="*62)
    print("EXPERIMENT 1: MUTATION ACCURACY")
    print("Validates Algorithm 1 (Section III-E) and Equation 4")
    print("="*62)

    mecf_correct = rag_correct = 0
    T = 25

    for i, gt in enumerate(MUTATION_GT):
        mecf_res = mecf.cavl_retrieve(gt["query"], T,
                                      gt["entities"], token_budget=150)
        rag_res  = rag.retrieve(gt["query"], gt["entities"], top_k=1)

        mecf_top_id = mecf_res[0].node_id if mecf_res else -1
        rag_top_id  = rag_res[0].node_id  if rag_res  else -1

        mecf_hit = (mecf_top_id == gt["correct_id"])
        rag_hit  = (rag_top_id  == gt["correct_id"])
        if mecf_hit: mecf_correct += 1
        if rag_hit:  rag_correct  += 1

        # Look up content for display
        def id2content(nid):
            for n in all_nodes:
                if n.node_id == nid: return n.content
            return "—"

        print(f"\nQuery {i+1}: {gt['query']}")
        print(f"  Expected  : {id2content(gt['correct_id'])}")
        print(f"  MECF top  : {id2content(mecf_top_id)}"
              f"  → {'✓ CORRECT' if mecf_hit else '✗ WRONG'}")
        print(f"  RAG  top  : {id2content(rag_top_id)}"
              f"  → {'✓ CORRECT' if rag_hit else '✗ WRONG'}")

    total = len(MUTATION_GT)
    return {"mecf": mecf_correct/total*100, "rag": rag_correct/total*100}


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 2 — TEMPORAL RECALL
# ─────────────────────────────────────────────────────────────────────────────

def run_temporal_experiment(mecf: MECFMemory, rag: RAGBaseline,
                            all_nodes: List[MemoryNode]) -> Dict:
    """
    Validates Algorithm 2 line 2 temporal filter (Section III-F).
    Queries at specific past timestamps — MECF applies temporal filter,
    RAG does not.
    """
    print("\n" + "="*62)
    print("EXPERIMENT 2: TEMPORAL RECALL ACCURACY")
    print("Validates Algorithm 2 line 2 temporal filter (Section III-F)")
    print("="*62)

    mecf_correct = rag_correct = 0

    def id2content(nid):
        for n in all_nodes:
            if n.node_id == nid: return n.content
        return "—"

    for i, gt in enumerate(TEMPORAL_GT):
        mecf_res = mecf.cavl_retrieve(gt["query"], gt["ask_at"],
                                      gt["entities"], token_budget=100)
        rag_res  = rag.retrieve(gt["query"], gt["entities"], top_k=1)

        mecf_top_id = mecf_res[0].node_id if mecf_res else -1
        rag_top_id  = rag_res[0].node_id  if rag_res  else -1

        mecf_hit = (mecf_top_id == gt["correct_id"])
        rag_hit  = (rag_top_id  == gt["correct_id"])
        if mecf_hit: mecf_correct += 1
        if rag_hit:  rag_correct  += 1

        print(f"\nQuery {i+1} at turn {gt['ask_at']}: {gt['query']}")
        print(f"  Expected  : {id2content(gt['correct_id'])}")
        print(f"  MECF top  : {id2content(mecf_top_id)}"
              f"  → {'✓ CORRECT' if mecf_hit else '✗ WRONG'}")
        print(f"  RAG  top  : {id2content(rag_top_id)}"
              f"  → {'✓ CORRECT' if rag_hit else '✗ WRONG'}")

    total = len(TEMPORAL_GT)
    return {"mecf": mecf_correct/total*100, "rag": rag_correct/total*100}


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 3 — CONTEXT DENSITY
# ─────────────────────────────────────────────────────────────────────────────

def run_density_experiment(mecf: MECFMemory, rag: RAGBaseline) -> Dict:
    """
    Validates Equation 6 and Algorithm 2 lines 6-13 (Section III-F).
    Precision = |selected ∩ ground-truth relevant| / |selected|.
    MECF uses salience knapsack within token budget.
    RAG uses plain top-k with equivalent token budget.
    """
    print("\n" + "="*62)
    print("EXPERIMENT 3: CONTEXT DENSITY (SALIENCE BUDGETING)")
    print("Validates Equation 6 and Algorithm 2 lines 6-13 (Section III-F)")
    print("="*62)

    TOKEN_BUDGET = 150
    T            = 25
    q_entities   = ["user","project","language","preference","role",
                     "database","editor","vcs","infrastructure"]
    mecf_precs, rag_precs = [], []

    for query, rel_ids in DENSITY_GT.items():
        rel_set = set(rel_ids)

        mecf_res  = mecf.cavl_retrieve(query, T, q_entities, TOKEN_BUDGET)
        mecf_hits = sum(1 for n in mecf_res if n.node_id in rel_set)
        mecf_p    = mecf_hits / len(mecf_res) if mecf_res else 0

        top_k    = max(1, TOKEN_BUDGET // 10)
        rag_res  = rag.retrieve(query, q_entities, top_k=top_k)
        rag_hits = sum(1 for n in rag_res if n.node_id in rel_set)
        rag_p    = rag_hits / len(rag_res) if rag_res else 0

        mecf_precs.append(mecf_p)
        rag_precs.append(rag_p)

        print(f"\nQuery: {query}")
        print(f"  MECF: {len(mecf_res)} selected, {mecf_hits} relevant "
              f"→ Precision {mecf_p:.2f}")
        print(f"  RAG:  {len(rag_res)} selected, {rag_hits} relevant  "
              f"→ Precision {rag_p:.2f}")

    return {
        "mecf": np.mean(mecf_precs)*100,
        "rag":  np.mean(rag_precs)*100,
    }


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(mut, temp, dens):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(
        "MECF vs RAG Baseline — Experimental Validation\n"
        "Modular External Context Framework — University of Uyo",
        fontsize=12, fontweight="bold"
    )
    MC = "#2563EB"; RC = "#DC2626"
    x  = np.arange(2); lbs = ["MECF", "RAG"]

    panels = [
        (axes[0], [mut["mecf"],  mut["rag"]],
         "Mutation Accuracy (%)\nAlgorithm 1, Section III-E"),
        (axes[1], [temp["mecf"], temp["rag"]],
         "Temporal Recall Accuracy (%)\nAlgorithm 2 Line 2, Section III-F"),
        (axes[2], [dens["mecf"], dens["rag"]],
         "Context Precision (%)\nEquation 6, Section III-F"),
    ]
    for ax, vals, title in panels:
        bars = ax.bar(x, vals, color=[MC, RC], edgecolor="white", lw=1.2)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(lbs, fontsize=9)
        ax.set_ylim(0, 115)
        ax.axhline(100, color="gray", ls="--", lw=0.8, alpha=0.5)
        ax.spines[["top","right"]].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
                    f"{v:.0f}%", ha="center", va="bottom",
                    fontsize=11, fontweight="bold")

    fig.legend(handles=[
        mpatches.Patch(color=MC, label="MECF (proposed)"),
        mpatches.Patch(color=RC, label="RAG Baseline"),
    ], loc="lower center", ncol=2, fontsize=10,
       frameon=False, bbox_to_anchor=(0.5,-0.06))
    plt.tight_layout()
    out = "/mnt/user-data/outputs/mecf_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nChart saved → {out}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Initialising TF-IDF embedder (fully local, no downloads)...")
    embedder = Embedder(ALL_TEXT)

    mecf = MECFMemory(embedder)
    rag  = RAGBaseline(embedder)

    # Fast path ingestion — Section III-D
    print("Ingesting events via fast path (Section III-D)...")
    for ev in EVENTS:
        mecf.ingest(ev)
        rag.ingest(ev)

    # Keep a flat reference list for id→content lookup in experiments
    all_nodes = list(mecf.active_nodes)

    # Slow path + Algorithm 1 — Section III-D/E
    print("Running consolidation + mutation resolution (Algorithm 1)...")
    mecf.consolidate(current_time=25)
    print(f"  Active nodes  : {len(mecf.active_nodes)}")
    print(f"  Archived nodes: {len(mecf.archive)} "
          f"(superseded — memory lineage preserved, Section III-E)")

    # Experiments
    mut  = run_mutation_experiment(mecf, rag, all_nodes)
    temp = run_temporal_experiment(mecf, rag, all_nodes)
    dens = run_density_experiment(mecf, rag)

    # Summary
    print("\n" + "="*62)
    print("RESULTS SUMMARY")
    print("="*62)
    print(f"{'Metric':<35} {'MECF':>8} {'RAG':>8}")
    print("-"*55)
    print(f"{'Mutation Accuracy (%)':<35} "
          f"{mut['mecf']:>7.1f}%  {mut['rag']:>7.1f}%")
    print(f"{'Temporal Recall Accuracy (%)':<35} "
          f"{temp['mecf']:>7.1f}%  {temp['rag']:>7.1f}%")
    print(f"{'Context Precision (%)':<35} "
          f"{dens['mecf']:>7.1f}%  {dens['rag']:>7.1f}%")
    print("="*62)

    plot_results(mut, temp, dens)
    print("\nExperiment complete.")


if __name__ == "__main__":
    main()
