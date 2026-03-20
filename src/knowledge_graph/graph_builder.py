"""
ClinicalLens — Neo4j Knowledge Graph Builder
Constructs phenotype co-occurrence graph using SNOMED-CT relationships.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from loguru import logger

try:
    from neo4j import GraphDatabase, Driver
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    logger.warning("Neo4j driver not installed. Graph features unavailable.")

import networkx as nx  # Fallback in-memory graph


@dataclass
class GraphNode:
    """A node in the phenotype knowledge graph."""
    id: str
    name: str
    node_type: str        # Condition, Phenotype, ICD10Chapter, Patient
    umls_cui: Optional[str] = None
    snomed_id: Optional[str] = None
    icd10_code: Optional[str] = None


@dataclass
class GraphEdge:
    """An edge (relationship) in the knowledge graph."""
    source_id: str
    target_id: str
    relation_type: str     # CO_OCCURS_WITH, HAS_SYMPTOM, TREATED_BY, etc.
    weight: float = 1.0
    evidence_count: int = 1


class KnowledgeGraphBuilder:
    """
    Builds and queries a clinical knowledge graph.
    Backend: Neo4j (if available) or NetworkX (in-memory fallback).
    """

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "clinicallens",
    ):
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.driver: Optional[Driver] = None
        self.nx_graph = nx.DiGraph()   # Always maintain an in-memory copy
        self._connect()

    def _connect(self):
        """Connect to Neo4j database."""
        if not NEO4J_AVAILABLE:
            logger.info("Using NetworkX in-memory graph (Neo4j not available).")
            return

        try:
            driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
                connection_timeout=5.0,
            )
            driver.verify_connectivity()
            self.driver = driver
            logger.info(f"Connected to Neo4j: {self.neo4j_uri}")
            self._create_constraints()
        except Exception as e:
            logger.warning(f"Neo4j connection failed ({e}). Using NetworkX fallback.")
            self.driver = None

    def _create_constraints(self):
        """Create database indexes and constraints."""
        driver = self.driver
        if not driver:
            return
        with driver.session() as session:
            session.run("CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (n:Concept) REQUIRE n.id IS UNIQUE")
            session.run("CREATE CONSTRAINT patient_id IF NOT EXISTS FOR (n:Patient) REQUIRE n.id IS UNIQUE")
            session.run("CREATE INDEX concept_name IF NOT EXISTS FOR (n:Concept) ON (n.name)")

    # ─── Node Operations ────────────────────────────────────────────────────────
    def add_node(self, node: GraphNode):
        """Add a node to the graph."""
        # NetworkX
        self.nx_graph.add_node(
            node.id,
            name=node.name,
            node_type=node.node_type,
            umls_cui=node.umls_cui,
            snomed_id=node.snomed_id,
            icd10_code=node.icd10_code,
        )

        # Neo4j
        driver = self.driver
        if driver:
            with driver.session() as session:
                session.run(
                    """
                    MERGE (n:Concept {id: $id})
                    SET n.name = $name,
                        n.type = $node_type,
                        n.umls_cui = $umls_cui,
                        n.snomed_id = $snomed_id,
                        n.icd10_code = $icd10_code
                    """,
                    id=node.id,
                    name=node.name,
                    node_type=node.node_type,
                    umls_cui=node.umls_cui or "",
                    snomed_id=node.snomed_id or "",
                    icd10_code=node.icd10_code or "",
                )

    def add_edge(self, edge: GraphEdge):
        """Add an edge (relationship) to the graph."""
        # NetworkX
        if self.nx_graph.has_edge(edge.source_id, edge.target_id):
            existing = self.nx_graph[edge.source_id][edge.target_id]
            existing["weight"] = existing.get("weight", 1) + edge.weight
            existing["evidence_count"] = existing.get("evidence_count", 1) + 1
        else:
            self.nx_graph.add_edge(
                edge.source_id,
                edge.target_id,
                relation=edge.relation_type,
                weight=edge.weight,
                evidence_count=edge.evidence_count,
            )

        # Neo4j
        driver = self.driver
        if driver:
            with driver.session() as session:
                session.run(
                    f"""
                    MATCH (a:Concept {{id: $source_id}})
                    MATCH (b:Concept {{id: $target_id}})
                    MERGE (a)-[r:{edge.relation_type}]->(b)
                    ON CREATE SET r.weight = $weight, r.evidence_count = $evidence_count
                    ON MATCH SET r.weight = r.weight + $weight,
                                 r.evidence_count = r.evidence_count + $evidence_count
                    """,
                    source_id=edge.source_id,
                    target_id=edge.target_id,
                    weight=edge.weight,
                    evidence_count=edge.evidence_count,
                )

    # ─── Co-occurrence Graph Construction ────────────────────────────────────────
    def build_cooccurrence_graph(
        self,
        classified_notes: list[dict],
        min_cooccurrence: int = 2,
    ):
        """
        Build co-occurrence graph from classified notes.
        
        Each note should have: {note_id, entities: [Entity], phenotype, icd10_chapter}
        """
        from collections import defaultdict
        import itertools

        cooccurrence_counts = defaultdict(int)
        condition_docs = defaultdict(int)

        for note in classified_notes:
            entities = note.get("entities", [])
            conditions = [
                e for e in entities
                if getattr(e, "label", "") in ("CONDITION", "SYMPTOM") and not getattr(e, "negated", False)
            ]
            condition_ids = [
                (getattr(e, "umls_id", None) or getattr(e, "text", "").lower(), 
                 getattr(e, "umls_name", None) or getattr(e, "text", ""), 
                 getattr(e, "icd10_code", None))
                for e in conditions
            ]

            # Add nodes
            for cid, cname, icd in condition_ids:
                node = GraphNode(id=cid, name=cname, node_type="Condition", icd10_code=icd)
                self.add_node(node)
                condition_docs[cid] += 1

            # Count co-occurrences (all pairs)
            for (id1, name1, icd1), (id2, name2, icd2) in itertools.combinations(condition_ids, 2):
                if id1 != id2:
                    pair = tuple(sorted([id1, id2]))
                    cooccurrence_counts[pair] += 1

        # Add edges for frequent co-occurrences
        edges_added = 0
        for (id1, id2), count in cooccurrence_counts.items():
            if count >= min_cooccurrence:
                edge = GraphEdge(
                    source_id=id1,
                    target_id=id2,
                    relation_type="CO_OCCURS_WITH",
                    weight=float(count),
                    evidence_count=count,
                )
                self.add_edge(edge)
                edges_added += 1

        logger.info(f"Cooccurrence graph: {self.nx_graph.number_of_nodes()} nodes, "
                    f"{edges_added} edges (min_cooccurrence={min_cooccurrence})")

    # ─── Query Methods ──────────────────────────────────────────────────────────
    def get_cooccurrences(self, condition_id: str, top_k: int = 10) -> list[dict]:
        """Get top-K co-occurring conditions for a given condition."""
        if condition_id not in self.nx_graph:
            return []

        neighbors = []
        for neighbor in self.nx_graph.neighbors(condition_id):
            edge_data = self.nx_graph[condition_id][neighbor]
            node_data = self.nx_graph.nodes[neighbor]
            neighbors.append({
                "id": neighbor,
                "name": node_data.get("name", neighbor),
                "cooccurrence_count": edge_data.get("evidence_count", 1),
                "weight": edge_data.get("weight", 1.0),
            })

        return sorted(neighbors, key=lambda x: x["cooccurrence_count"], reverse=True)[:top_k]

    def get_graph_data(self, max_nodes: int = 100) -> dict:
        """Export graph data for visualization."""
        # Get the most connected nodes
        degree_sorted = sorted(self.nx_graph.degree(), key=lambda x: x[1], reverse=True)
        top_nodes = [n for n, _ in degree_sorted[:max_nodes]]
        subgraph = self.nx_graph.subgraph(top_nodes)

        nodes = [
            {
                "id": n,
                "name": subgraph.nodes[n].get("name", n),  # type: ignore
                "node_type": subgraph.nodes[n].get("node_type", "Concept"),  # type: ignore
                "degree": int(subgraph.degree(n)),  # type: ignore
            }
            for n in subgraph.nodes()
        ]

        edges = [
            {
                "source": u,
                "target": v,
                "weight": subgraph[u][v].get("weight", 1),  # type: ignore
                "evidence_count": subgraph[u][v].get("evidence_count", 1),  # type: ignore
                "relation": subgraph[u][v].get("relation", "CO_OCCURS_WITH"),  # type: ignore
            }
            for u, v in subgraph.edges()
        ]

        return {"nodes": nodes, "edges": edges}

    def get_cooccurrence_matrix(self, top_n: int = 20) -> tuple[list[str], list[list[float]]]:
        """Get co-occurrence matrix for the top-N most connected conditions."""
        degree_sorted = sorted(self.nx_graph.degree(), key=lambda x: x[1], reverse=True)
        top_nodes = [n for n, _ in degree_sorted[:top_n]]
        top_names = [self.nx_graph.nodes[n].get("name", n) for n in top_nodes]

        matrix: list[list[float]] = [[0.0 for _ in range(len(top_nodes))] for _ in range(len(top_nodes))]
        for i, n1 in enumerate(top_nodes):
            for j, n2 in enumerate(top_nodes):
                if self.nx_graph.has_edge(n1, n2):
                    matrix[i][j] = float(self.nx_graph[n1][n2].get("weight", 0.0))  # type: ignore

        return top_names, matrix

    def close(self):
        """Close database connection."""
        driver = self.driver
        if driver:
            driver.close()
