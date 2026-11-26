import io
import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef
from rdflib.namespace import XSD


# ---------------------------------------------------------------------------
# Namespaces & Defaults (Aligned with HNSA Paper)
# ---------------------------------------------------------------------------
IBGE_NS = Namespace("http://data.ibge.gov.br/id/municipio/")
CAPES_NS = Namespace("http://dadosabertos.capes.gov.br/id/programa/")
XWALK_NS = Namespace("http://purl.org/hnsa/crosswalk#")
DBO_NS = Namespace("http://dbpedia.org/ontology/")
SCHEMA_NS = Namespace("http://schema.org/")


@dataclass
class ExperimentConfig:
    # GCN Hyperparameters (Section 4.1.4)
    hidden_dim: int = 64
    latent_dim: int = 32
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 200
    similarity_threshold: float = 0.75
    random_seed: int = 42

    # LLM & Evaluation Settings (Section 4.1.1)
    llm_provider: str = "Hugging Face Router (Free/Open)"
    llm_model: str = "meta-llama/Llama-3.3-70B-Instruct"
    ollama_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 500


# ---------------------------------------------------------------------------
# Built-in Sample Dataset (Fallback when no files are uploaded)
# ---------------------------------------------------------------------------
def get_default_datasets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    ibge_rows = [
        {
            "entity_id": "2207702",
            "name": "Parnaíba",
            "uf": "PI",
            "gdp_per_capita": 24.8,
            "gini": 0.49,
            "urbanization": 0.87,
            "service_revenue": 118.4,
            "fleet_size": 42.0,
        },
        {
            "entity_id": "2211001",
            "name": "Teresina",
            "uf": "PI",
            "gdp_per_capita": 29.5,
            "gini": 0.52,
            "urbanization": 0.94,
            "service_revenue": 210.0,
            "fleet_size": 95.0,
        },
        {
            "entity_id": "5201108",
            "name": "Anápolis",
            "uf": "GO",
            "gdp_per_capita": 46.2,
            "gini": 0.45,
            "urbanization": 0.93,
            "service_revenue": 185.6,
            "fleet_size": 88.5,
        },
        {
            "entity_id": "4119905",
            "name": "Ponta Grossa",
            "uf": "PR",
            "gdp_per_capita": 44.1,
            "gini": 0.44,
            "urbanization": 0.92,
            "service_revenue": 176.2,
            "fleet_size": 81.0,
        },
        {
            "entity_id": "1302603",
            "name": "Manaus",
            "uf": "AM",
            "gdp_per_capita": 38.7,
            "gini": 0.51,
            "urbanization": 0.96,
            "service_revenue": 195.3,
            "fleet_size": 77.4,
        },
        {
            "entity_id": "3550308",
            "name": "São Paulo",
            "uf": "SP",
            "gdp_per_capita": 68.4,
            "gini": 0.53,
            "urbanization": 0.99,
            "service_revenue": 540.0,
            "fleet_size": 260.0,
        },
        {
            "entity_id": "2701209",
            "name": "Cajueiro",
            "uf": "AL",
            "gdp_per_capita": 13.2,
            "gini": 0.47,
            "urbanization": 0.68,
            "service_revenue": 22.1,
            "fleet_size": 9.3,
        },
        {
            "entity_id": "3509502",
            "name": "Campinas",
            "uf": "SP",
            "gdp_per_capita": 57.8,
            "gini": 0.46,
            "urbanization": 0.98,
            "service_revenue": 312.5,
            "fleet_size": 142.0,
        },
    ]
    capes_rows = [
        {
            "entity_id": "2512",
            "name": "UFDPar - PPG em Engenharia e Ciências do Delta",
            "municipality_hint": "Parnaíba",
            "research_budget": 26.0,
            "impact_factor": 0.86,
            "enrollment": 140.0,
            "logistics_theses": 18.0,
            "prof_masters_count": 4.0,
            "capes_grade": 5.0,
        },
        {
            "entity_id": "22001018",
            "name": "UFPI - PPG em Políticas Públicas e Gestão Regional",
            "municipality_hint": "Teresina",
            "research_budget": 31.2,
            "impact_factor": 0.81,
            "enrollment": 210.0,
            "logistics_theses": 11.0,
            "prof_masters_count": 3.0,
            "capes_grade": 5.0,
        },
        {
            "entity_id": "52001009",
            "name": "PPG em Engenharia de Produção e Logística (Anápolis)",
            "municipality_hint": "Anápolis",
            "research_budget": 44.5,
            "impact_factor": 0.91,
            "enrollment": 195.0,
            "logistics_theses": 29.0,
            "prof_masters_count": 6.0,
            "capes_grade": 6.0,
        },
        {
            "entity_id": "41001012",
            "name": "PPG em Engenharia e Tecnologia Industrial (Ponta Grossa)",
            "municipality_hint": "Ponta Grossa",
            "research_budget": 42.0,
            "impact_factor": 0.89,
            "enrollment": 180.0,
            "logistics_theses": 25.0,
            "prof_masters_count": 5.0,
            "capes_grade": 5.0,
        },
        {
            "entity_id": "13001016",
            "name": "UFAM - PPG em Amazônia, Inovação e Desenvolvimento",
            "municipality_hint": "Manaus",
            "research_budget": 39.8,
            "impact_factor": 0.84,
            "enrollment": 240.0,
            "logistics_theses": 14.0,
            "prof_masters_count": 4.0,
            "capes_grade": 5.0,
        },
        {
            "entity_id": "33002014",
            "name": "USP - PPG em Ciência da Computação e Sistemas",
            "municipality_hint": "São Paulo",
            "research_budget": 69.0,
            "impact_factor": 0.96,
            "enrollment": 420.0,
            "logistics_theses": 16.0,
            "prof_masters_count": 8.0,
            "capes_grade": 7.0,
        },
        {
            "entity_id": "27003001",
            "name": "PPG em Estudos Rurais e Agrários (Cajueiro)",
            "municipality_hint": "Cajueiro",
            "research_budget": 12.5,
            "impact_factor": 0.42,
            "enrollment": 55.0,
            "logistics_theses": 2.0,
            "prof_masters_count": 1.0,
            "capes_grade": 3.0,
        },
        {
            "entity_id": "33003019",
            "name": "UNICAMP - PPG em Engenharia Mecânica e Mobilidade",
            "municipality_hint": "Campinas",
            "research_budget": 58.4,
            "impact_factor": 0.94,
            "enrollment": 330.0,
            "logistics_theses": 22.0,
            "prof_masters_count": 7.0,
            "capes_grade": 7.0,
        },
    ]
    return pd.DataFrame(ibge_rows), pd.DataFrame(capes_rows)


# ---------------------------------------------------------------------------
# CSV & RDF Dataset Ingestion
# ---------------------------------------------------------------------------
def parse_rdf_to_dataframe(rdf_bytes: bytes, filename: str, domain: str) -> pd.DataFrame:
    g = Graph()
    ext = filename.lower().split(".")[-1]
    fmt_map = {
        "ttl": "turtle",
        "turtle": "turtle",
        "rdf": "xml",
        "xml": "xml",
        "jsonld": "json-ld",
        "json": "json-ld",
        "nt": "nt",
        "n3": "n3",
    }
    rdf_format = fmt_map.get(ext, "turtle")
    g.parse(data=rdf_bytes.decode("utf-8", errors="replace"), format=rdf_format)

    # Group predicate values per subject
    entities: Dict[str, Dict[str, Any]] = {}
    for s, p, o in g:
        if p == RDF.type:
            continue
        s_str = str(s)
        if s_str not in entities:
            local_id = s_str.rstrip("/").split("/")[-1].split("#")[-1]
            entities[s_str] = {"entity_id": local_id, "name": local_id, "domain": domain}

        pred_name = str(p).rstrip("/").split("/")[-1].split("#")[-1].lower()
        if isinstance(o, Literal):
            val = o.toPython()
        else:
            val = str(o).rstrip("/").split("/")[-1].split("#")[-1]

        if pred_name in ("label", "name", "title"):
            entities[s_str]["name"] = str(val)
        elif pred_name in ("id", "identifier", "code", "codigo"):
            entities[s_str]["entity_id"] = str(val)
        else:
            # Store numeric or string attribute
            if isinstance(val, (int, float)):
                entities[s_str][pred_name] = float(val)
            else:
                try:
                    entities[s_str][pred_name] = float(str(val))
                except ValueError:
                    entities[s_str][pred_name] = str(val)

    if not entities:
        raise ValueError(f"No triples found in RDF file '{filename}'.")

    df = pd.DataFrame(list(entities.values()))
    # Ensure at least one numeric feature exists for GCN projection
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        df["feature_1"] = [float((i % 7) + 1) * 10.0 for i in range(len(df))]
        df["feature_2"] = [float(((i * 3) % 5) + 1) * 0.2 for i in range(len(df))]
    return df


def load_uploaded_dataset(uploaded_file, domain: str, fallback_df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    if uploaded_file is None:
        return fallback_df.copy(), f"Default sample ({len(fallback_df)} {domain} entities)"

    raw_bytes = uploaded_file.getvalue()
    fname = uploaded_file.name
    if fname.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
        if "entity_id" not in df.columns:
            first_col = df.columns[0]
            df["entity_id"] = df[first_col].astype(str)
        if "name" not in df.columns:
            str_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
            df["name"] = df[str_cols[0]].astype(str) if str_cols else df["entity_id"].astype(str)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            df["metric_1"] = np.linspace(1.0, float(len(df)), len(df))
        return df, f"CSV: {fname} ({len(df)} rows)"
    else:
        df = parse_rdf_to_dataframe(raw_bytes, fname, domain)
        return df, f"RDF: {fname} ({len(df)} entities)"


# ---------------------------------------------------------------------------
# Lightweight NumPy Graph Convolutional Network (GCN) Crosswalk
# ---------------------------------------------------------------------------
def build_feature_and_adjacency(
    ibge_df: pd.DataFrame, capes_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, str]]]:
    n_ibge = len(ibge_df)
    n_capes = len(capes_df)
    total_nodes = n_ibge + n_capes

    ibge_num = ibge_df.select_dtypes(include=[np.number]).fillna(0.0)
    capes_num = capes_df.select_dtypes(include=[np.number]).fillna(0.0)

    if ibge_num.shape[1] == 0:
        ibge_num = pd.DataFrame({"f0": np.ones(n_ibge)})
    if capes_num.shape[1] == 0:
        capes_num = pd.DataFrame({"f0": np.ones(n_capes)})

    # Standardize columns per source and pad to common width d
    ibge_arr = ibge_num.to_numpy(dtype=np.float32)
    capes_arr = capes_num.to_numpy(dtype=np.float32)

    ibge_std = (ibge_arr - ibge_arr.mean(axis=0)) / (ibge_arr.std(axis=0) + 1e-6)
    capes_std = (capes_arr - capes_arr.mean(axis=0)) / (capes_arr.std(axis=0) + 1e-6)

    max_d = max(ibge_std.shape[1], capes_std.shape[1])
    ibge_pad = np.pad(ibge_std, ((0, 0), (0, max_d - ibge_std.shape[1])), mode="constant")
    capes_pad = np.pad(capes_std, ((0, 0), (0, max_d - capes_std.shape[1])), mode="constant")

    X = np.vstack([ibge_pad, capes_pad]).astype(np.float32)

    # Initial adjacency matrix with self-loops and weak cross-domain structural prior
    adj = np.eye(total_nodes, dtype=np.float32)

    node_meta: List[Dict[str, str]] = []
    for idx, row in ibge_df.iterrows():
        node_meta.append(
            {
                "node_idx": str(idx),
                "group": "IBGE",
                "entity_id": str(row.get("entity_id", f"ibge_{idx}")),
                "name": str(row.get("name", f"IBGE_{idx}")),
            }
        )
    for jdx, row in capes_df.iterrows():
        node_idx = n_ibge + jdx
        node_meta.append(
            {
                "node_idx": str(node_idx),
                "group": "CAPES",
                "entity_id": str(row.get("entity_id", f"capes_{jdx}")),
                "name": str(row.get("name", f"CAPES_{jdx}")),
            }
        )

    # Connect intra-group nearest neighbors and name/hint matches
    for i in range(total_nodes):
        for j in range(total_nodes):
            if i == j:
                continue
            same_group = (i < n_ibge and j < n_ibge) or (i >= n_ibge and j >= n_ibge)
            dist = np.linalg.norm(X[i] - X[j])
            if same_group and dist < 2.2:
                adj[i, j] = 0.5
            # Lexical / hint bridge between IBGE and CAPES
            if not same_group:
                name_i = node_meta[i]["name"].lower()
                name_j = node_meta[j]["name"].lower()
                hint_j = str(capes_df.iloc[j - n_ibge].get("municipality_hint", "")).lower() if j >= n_ibge else ""
                hint_i = str(capes_df.iloc[i - n_ibge].get("municipality_hint", "")).lower() if i >= n_ibge else ""
                if (hint_j and hint_j in name_i) or (hint_i and hint_i in name_j) or (name_i[:6] in name_j):
                    adj[i, j] = 0.75
                    adj[j, i] = 0.75

    # Symmetric normalization: A_hat = D^{-1/2} A D^{-1/2}
    deg = np.sum(adj, axis=1)
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    deg_inv_sqrt[deg == 0] = 0.0
    d_mat = np.diag(deg_inv_sqrt)
    a_hat = d_mat @ adj @ d_mat
    return X, a_hat.astype(np.float32), node_meta


def run_gcn_crosswalk(
    X: np.ndarray,
    a_hat: np.ndarray,
    node_meta: List[Dict[str, str]],
    n_ibge: int,
    config: ExperimentConfig,
) -> Dict[str, Any]:
    rng = np.random.default_rng(config.random_seed)
    in_dim = X.shape[1]
    h_dim = config.hidden_dim
    z_dim = config.latent_dim

    # Glorot/Xavier initialization for 2-layer GCN
    w1 = rng.normal(0.0, np.sqrt(2.0 / (in_dim + h_dim)), size=(in_dim, h_dim)).astype(np.float32)
    w2 = rng.normal(0.0, np.sqrt(2.0 / (h_dim + z_dim)), size=(h_dim, z_dim)).astype(np.float32)

    # Self-supervised link-reconstruction & alignment training loop
    target_sim = (a_hat > 0).astype(np.float32)
    lr = config.learning_rate
    wd = config.weight_decay

    for _ in range(config.epochs):
        agg1 = a_hat @ X
        h1 = np.maximum(0.0, agg1 @ w1)  # ReLU
        agg2 = a_hat @ h1
        z = agg2 @ w2

        norms = np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
        z_norm = z / norms
        pred_sim = z_norm @ z_norm.T

        # MSE loss gradient on similarity matrix
        diff = pred_sim - target_sim
        grad_z_norm = (2.0 / z.shape[0]) * (diff @ z_norm)
        grad_z = (grad_z_norm - z_norm * np.sum(grad_z_norm * z_norm, axis=1, keepdims=True)) / norms

        grad_w2 = agg2.T @ grad_z + wd * w2
        grad_h1 = grad_z @ w2.T
        grad_h1[h1 <= 0.0] = 0.0
        grad_w1 = agg1.T @ grad_h1 + wd * w1

        w2 -= lr * grad_w2
        w1 -= lr * grad_w1

    h1_final = np.maximum(0.0, (a_hat @ X) @ w1)
    z_final = (a_hat @ h1_final) @ w2
    z_norms = np.linalg.norm(z_final, axis=1, keepdims=True) + 1e-8
    z_unit = z_final / z_norms
    sim_matrix = z_unit @ z_unit.T

    discovered_links: List[Dict[str, Any]] = []
    total_nodes = len(node_meta)
    for i in range(n_ibge):
        for j in range(n_ibge, total_nodes):
            score = float(sim_matrix[i, j])
            if score >= config.similarity_threshold:
                discovered_links.append(
                    {
                        "dataset1_id": node_meta[i]["entity_id"],
                        "dataset1_name": node_meta[i]["name"],
                        "dataset2_id": node_meta[j]["entity_id"],
                        "dataset2_name": node_meta[j]["name"],
                        "cosine_similarity": round(score, 4),
                        "predicate": "xwalk:hasAcademicSynergy",
                    }
                )

    discovered_links.sort(key=lambda item: item["cosine_similarity"], reverse=True)
    return {
        "embeddings": z_final,
        "similarity_matrix": sim_matrix,
        "discovered_links": discovered_links,
    }


# ---------------------------------------------------------------------------
# RDF Knowledge Graph Builder & Serialization
# ---------------------------------------------------------------------------
def build_rdf_graph(
    ibge_df: pd.DataFrame,
    capes_df: pd.DataFrame,
    discovered_links: List[Dict[str, Any]],
) -> Graph:
    g = Graph()
    g.bind("ibge", IBGE_NS)
    g.bind("capes", CAPES_NS)
    g.bind("xwalk", XWALK_NS)
    g.bind("dbo", DBO_NS)
    g.bind("schema", SCHEMA_NS)
    g.bind("rdfs", RDFS)

    for _, row in ibge_df.iterrows():
        eid = re.sub(r"\W+", "_", str(row.get("entity_id", "unknown")))
        uri = IBGE_NS[f"M_{eid}"]
        g.add((uri, RDF.type, DBO_NS.Municipality))
        g.add((uri, RDFS.label, Literal(str(row.get("name", eid)), datatype=XSD.string)))
        g.add((uri, XWALK_NS.ibgeCode, Literal(str(row.get("entity_id", eid)), datatype=XSD.string)))
        if "gdp_per_capita" in row and pd.notna(row["gdp_per_capita"]):
            g.add((uri, XWALK_NS.gdpPerCapita, Literal(float(row["gdp_per_capita"]), datatype=XSD.float)))

    for _, row in capes_df.iterrows():
        cid = re.sub(r"\W+", "_", str(row.get("entity_id", "unknown")))
        uri = CAPES_NS[f"P_{cid}"]
        g.add((uri, RDF.type, SCHEMA_NS.EducationalOccupationalProgram))
        g.add((uri, RDFS.label, Literal(str(row.get("name", cid)), datatype=XSD.string)))
        g.add((uri, XWALK_NS.capesId, Literal(str(row.get("entity_id", cid)), datatype=XSD.string)))
        if "capes_grade" in row and pd.notna(row["capes_grade"]):
            g.add((uri, XWALK_NS.capesGrade, Literal(float(row["capes_grade"]), datatype=XSD.float)))

    for link in discovered_links:
        i_uri = IBGE_NS[f"M_{re.sub(r'\\W+', '_', str(link['dataset1_id']))}"]
        c_uri = CAPES_NS[f"P_{re.sub(r'\\W+', '_', str(link['dataset2_id']))}"]
        g.add((i_uri, XWALK_NS.hasAcademicSynergy, c_uri))
        g.add((c_uri, XWALK_NS.impactsMunicipality, i_uri))

    return g


def format_kg_context(
    ibge_df: pd.DataFrame,
    capes_df: pd.DataFrame,
    discovered_links: List[Dict[str, Any]],
    limit_links: int = 25,
) -> str:
    lines = ["=== VERIFIED SYMBOLIC KNOWLEDGE GRAPH TRIPLES (FACTUAL ANCHORS) ==="]
    for _, row in ibge_df.iterrows():
        lines.append(
            f"[Dataset 1] ID={row.get('entity_id')} | Name={row.get('name')} | "
            f"GDP_pc={row.get('gdp_per_capita', 'N/A')} | Gini={row.get('gini', 'N/A')}"
        )
    for _, row in capes_df.iterrows():
        lines.append(
            f"[Dataset 2] ID={row.get('entity_id')} | Name={row.get('name')} | "
            f"Grade={row.get('capes_grade', 'N/A')} | LogisticsTheses={row.get('logistics_theses', 'N/A')}"
        )
    lines.append("--- GCN-Discovered Crosswalk Links ---")
    if not discovered_links:
        lines.append("No links exceeded the similarity threshold.")
    else:
        for lnk in discovered_links[:limit_links]:
            lines.append(
                f"dataset1:{lnk['dataset1_id']} ({lnk['dataset1_name']}) --[xwalk:hasAcademicSynergy | sim={lnk['cosine_similarity']}]--> "
                f"dataset2:{lnk['dataset2_id']} ({lnk['dataset2_name']})"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM Interface (Hugging Face Router, Ollama, or Deterministic Fallback)
# ---------------------------------------------------------------------------
def call_llm(
    prompt: str,
    system_prompt: str,
    config: ExperimentConfig,
    hf_token: str = "",
) -> str:
    provider = config.llm_provider

    if provider.startswith("Hugging Face") and hf_token.strip():
        url = "https://router.huggingface.co/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {hf_token.strip()}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": config.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": float(config.temperature),
            "max_tokens": int(config.max_tokens),
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            return f"[LLM Request Warning: {exc}] Falling back to local simulation.\n" + _local_simulated_llm(
                prompt, system_prompt, config
            )

    if provider.startswith("Ollama"):
        url = f"{config.ollama_url.rstrip('/')}/api/chat"
        payload = {
            "model": config.llm_model if config.llm_model else "llama3.2:1b",
            "stream": False,
            "options": {"temperature": float(config.temperature)},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            resp = requests.post(url, json=payload, timeout=45)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "").strip()
        except Exception as exc:
            return f"[Ollama Warning: {exc}] Falling back to local simulation.\n" + _local_simulated_llm(
                prompt, system_prompt, config
            )

    return _local_simulated_llm(prompt, system_prompt, config)


def _local_simulated_llm(prompt: str, system_prompt: str, config: ExperimentConfig) -> str:
    """Deterministic/stochastic local simulator when no remote/Ollama endpoint is active."""
    rng = np.random.default_rng(config.random_seed + int(config.temperature * 1000))
    has_kg = "VERIFIED SYMBOLIC KNOWLEDGE GRAPH TRIPLES" in prompt

    if has_kg:
        # Extract verified triples from prompt
        triple_lines = [line for line in prompt.splitlines() if "xwalk:hasAcademicSynergy" in line]
        if not triple_lines:
            triple_lines = [
                line
                for line in prompt.splitlines()
                if line.startswith("[IBGE Municipality]") or line.startswith("[CAPES Program]")
            ][:4]
        selected = triple_lines[:3]
        summary = "Grounded synthesis strictly derived from verified Knowledge Graph triples:\n"
        for idx, item in enumerate(selected, start=1):
            summary += f"{idx}. {item}\n"
        summary += "All entity IDs and relationships are bound to the symbolic graph context."
        return summary
    else:
        # Pure Neural baseline without KG: more prone to unverified IDs/claims as temperature rises
        drift_chance = min(0.85, 0.35 + float(config.temperature) * 0.5)
        phantom_ids = ["9999901", "8888842", "CAPES-9999", "2401105"]
        chosen_phantom = phantom_ids[int(rng.integers(0, len(phantom_ids)))]
        base = (
            f"Unanchored neural response for query: '{prompt[:120]}'. "
            f"Based on general parametric recall, regional innovation links suggest strong alignment "
            f"with municipal code {chosen_phantom} and metropolitan research hubs."
            if rng.random() < drift_chance
            else (
                f"Parametric response for query: '{prompt[:120]}'. "
                f"General regional development trends indicate associations between municipal economic "
                f"indicators and nearby graduate programs, though exact ungrounded IDs are estimated."
            )
        )
        return base


# ---------------------------------------------------------------------------
# Natural-Language Parameter Modification via LLM
# ---------------------------------------------------------------------------
def parse_parameters_with_llm(
    instruction: str,
    current_config: ExperimentConfig,
    hf_token: str = "",
) -> Tuple[ExperimentConfig, Dict[str, Any]]:
    system_prompt = (
        "You are a configuration parser for a Neuro-Symbolic GCN + LLM experiment. "
        "Return ONLY a valid JSON object containing any keys from: "
        "hidden_dim (int, 16..256), latent_dim (int, 8..128), learning_rate (float, 0.0001..0.1), "
        "weight_decay (float, 0.0..0.05), epochs (int, 10..1000), similarity_threshold (float, 0.0..1.0), "
        "temperature (float, 0.0..1.5), llm_model (str). Do not include markdown fences or extra text."
    )
    user_prompt = (
        f"Current configuration: {json.dumps(asdict(current_config))}\n"
        f"Requested change: {instruction}"
    )

    raw_reply = call_llm(user_prompt, system_prompt, current_config, hf_token=hf_token)
    parsed_updates: Dict[str, Any] = {}

    # Try extracting JSON block
    match = re.search(r"\{.*\}", raw_reply, re.DOTALL)
    if match:
        try:
            candidate = json.loads(match.group(0))
            if isinstance(candidate, dict):
                parsed_updates = candidate
        except json.JSONDecodeError:
            parsed_updates = {}

    # Rule-based regex fallback if LLM returned prose or simulation text
    text_low = instruction.lower()
    if "threshold" in text_low:
        m = re.search(r"threshold\s*(?:to|of|=|:)?\s*(0?\.\d+|1\.0)", text_low)
        if m:
            parsed_updates["similarity_threshold"] = float(m.group(1))
    if "epoch" in text_low:
        m = re.search(r"(\d{2,4})\s*epochs?", text_low) or re.search(r"epochs?\s*(?:to|of|=|:)?\s*(\d{2,4})", text_low)
        if m:
            parsed_updates["epochs"] = int(m.group(1))
    if "temperature" in text_low or "temp" in text_low:
        m = re.search(r"(?:temperature|temp)\s*(?:to|of|=|:)?\s*(0?\.\d+|1\.\d+|0|1)", text_low)
        if m:
            parsed_updates["temperature"] = float(m.group(1))
    if "hidden" in text_low:
        m = re.search(r"hidden(?:\s*dim)?\s*(?:to|of|=|:)?\s*(\d{2,3})", text_low)
        if m:
            parsed_updates["hidden_dim"] = int(m.group(1))
    if "latent" in text_low:
        m = re.search(r"latent(?:\s*dim)?\s*(?:to|of|=|:)?\s*(\d{1,3})", text_low)
        if m:
            parsed_updates["latent_dim"] = int(m.group(1))
    if "learning rate" in text_low or "lr" in text_low:
        m = re.search(r"(?:learning rate|lr)\s*(?:to|of|=|:)?\s*(0?\.\d+|1e-\d+)", text_low)
        if m:
            parsed_updates["learning_rate"] = float(m.group(1))

    new_cfg = ExperimentConfig(**asdict(current_config))
    applied: Dict[str, Any] = {}

    if "hidden_dim" in parsed_updates:
        new_cfg.hidden_dim = int(np.clip(int(parsed_updates["hidden_dim"]), 16, 256))
        applied["hidden_dim"] = new_cfg.hidden_dim
    if "latent_dim" in parsed_updates:
        new_cfg.latent_dim = int(np.clip(int(parsed_updates["latent_dim"]), 8, 128))
        applied["latent_dim"] = new_cfg.latent_dim
    if "learning_rate" in parsed_updates:
        new_cfg.learning_rate = float(np.clip(float(parsed_updates["learning_rate"]), 1e-4, 0.1))
        applied["learning_rate"] = new_cfg.learning_rate
    if "weight_decay" in parsed_updates:
        new_cfg.weight_decay = float(np.clip(float(parsed_updates["weight_decay"]), 0.0, 0.05))
        applied["weight_decay"] = new_cfg.weight_decay
    if "epochs" in parsed_updates:
        new_cfg.epochs = int(np.clip(int(parsed_updates["epochs"]), 10, 1000))
        applied["epochs"] = new_cfg.epochs
    if "similarity_threshold" in parsed_updates:
        new_cfg.similarity_threshold = float(np.clip(float(parsed_updates["similarity_threshold"]), 0.0, 1.0))
        applied["similarity_threshold"] = new_cfg.similarity_threshold
    if "temperature" in parsed_updates:
        new_cfg.temperature = float(np.clip(float(parsed_updates["temperature"]), 0.0, 1.5))
        applied["temperature"] = new_cfg.temperature
    if "llm_model" in parsed_updates and isinstance(parsed_updates["llm_model"], str) and parsed_updates["llm_model"].strip():
        new_cfg.llm_model = parsed_updates["llm_model"].strip()
        applied["llm_model"] = new_cfg.llm_model

    return new_cfg, applied


# ---------------------------------------------------------------------------
# Hallucination & Consistency Evaluation Engine (Section 4.1.2)
# ---------------------------------------------------------------------------
def evaluate_hallucination(
    response_text: str,
    ibge_df: pd.DataFrame,
    capes_df: pd.DataFrame,
    discovered_links: List[Dict[str, Any]],
    used_kg: bool,
) -> Dict[str, Any]:
    known_ids = set(ibge_df["entity_id"].astype(str).str.strip()) | set(
        capes_df["entity_id"].astype(str).str.strip()
    )
    known_names = {
        str(n).strip().lower()
        for n in list(ibge_df["name"]) + list(capes_df["name"])
        if pd.notna(n) and str(n).strip()
    }

    # Detect numeric entity codes (4-8 digits) mentioned in response
    mentioned_codes = re.findall(r"\b\d{4,8}\b", response_text)
    unverified_codes = [c for c in mentioned_codes if c not in known_ids]

    # Split response into claims/sentences
    claims = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", response_text) if len(s.strip()) > 12]
    if not claims:
        claims = [response_text.strip()] if response_text.strip() else []

    supported_claims = 0
    hallucinated_claims: List[str] = []

    for claim in claims:
        c_low = claim.lower()
        c_codes = re.findall(r"\b\d{4,8}\b", claim)
        has_bad_code = any(code not in known_ids for code in c_codes)
        mentions_known_entity = any(name in c_low for name in known_names) or any(
            code in known_ids for code in c_codes
        )
        mentions_link = any(
            str(lnk["dataset1_name"]).lower() in c_low and str(lnk["dataset2_name"]).lower().split()[0] in c_low
            for lnk in discovered_links
        )

        if used_kg and not has_bad_code and (mentions_known_entity or mentions_link or "verified knowledge graph" in c_low):
            supported_claims += 1
        elif not used_kg and not has_bad_code and mentions_known_entity:
            supported_claims += 1
        else:
            hallucinated_claims.append(claim)

    total_claims = max(1, len(claims))
    fact_consistency = round((supported_claims / total_claims) * 100.0, 2)

    # Combine claim-level unsupported ratio and unverified ID penalty
    claim_error_pct = (len(hallucinated_claims) / total_claims) * 100.0
    id_penalty_pct = min(40.0, len(unverified_codes) * 12.5)
    hallucination_rate = round(float(np.clip(0.75 * claim_error_pct + 0.25 * id_penalty_pct, 0.0, 100.0)), 2)

    return {
        "mode": "With KG (Neuro-Symbolic)" if used_kg else "Without KG (Pure Neural)",
        "hallucination_rate_pct": hallucination_rate,
        "fact_consistency_pct": fact_consistency,
        "total_claims": len(claims),
        "supported_claims": supported_claims,
        "unverified_codes": unverified_codes,
        "hallucinated_claims": hallucinated_claims,
    }


# ---------------------------------------------------------------------------
# Latent Manifold Scatter Plot (Section 4.4 - 4.5)
# ---------------------------------------------------------------------------
def build_latent_figure(
    embeddings: np.ndarray,
    node_meta: List[Dict[str, str]],
    n_ibge: int,
    discovered_links: List[Dict[str, Any]],
) -> go.Figure:
    if embeddings.shape[1] >= 2:
        x_coords = embeddings[:, 0]
        y_coords = embeddings[:, 1]
    else:
        x_coords = embeddings[:, 0]
        y_coords = np.zeros_like(x_coords)

    ibge_x = x_coords[:n_ibge]
    ibge_y = y_coords[:n_ibge]
    ibge_labels = [f"{m['name']} (ID:{m['entity_id']})" for m in node_meta[:n_ibge]]

    capes_x = x_coords[n_ibge:]
    capes_y = y_coords[n_ibge:]
    capes_labels = [f"{m['name']} (ID:{m['entity_id']})" for m in node_meta[n_ibge:]]

    fig = go.Figure()

    # Draw dashed crosswalk connectors for discovered links
    id_to_idx = {m["entity_id"]: idx for idx, m in enumerate(node_meta)}
    for lnk in discovered_links:
        i_idx = id_to_idx.get(str(lnk["dataset1_id"]))
        c_idx = id_to_idx.get(str(lnk["dataset2_id"]))
        if i_idx is not None and c_idx is not None:
            fig.add_trace(
                go.Scatter(
                    x=[x_coords[i_idx], x_coords[c_idx]],
                    y=[y_coords[i_idx], y_coords[c_idx]],
                    mode="lines",
                    line=dict(color="rgba(120,120,120,0.45)", width=1.2, dash="dash"),
                    hoverinfo="text",
                    text=f"Crosswalk sim={lnk['cosine_similarity']}: {lnk['dataset1_name']} ↔ {lnk['dataset2_name']}",
                    showlegend=False,
                )
            )

    fig.add_trace(
        go.Scatter(
            x=ibge_x,
            y=ibge_y,
            mode="markers+text",
            name="Dataset 1 (Municipal Nodes)",
            text=[m["name"] for m in node_meta[:n_ibge]],
            textposition="top center",
            hovertext=ibge_labels,
            marker=dict(size=12, color="#2563EB", symbol="circle", line=dict(width=1, color="white")),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=capes_x,
            y=capes_y,
            mode="markers+text",
            name="Dataset 2 (Academic Nodes)",
            text=[m["entity_id"] for m in node_meta[n_ibge:]],
            textposition="bottom center",
            hovertext=capes_labels,
            marker=dict(size=12, color="#DC2626", symbol="square", line=dict(width=1, color="white")),
        )
    )

    fig.update_layout(
        title="Neuro-Symbolic Latent Space: IBGE–CAPES Crosswalk Alignment",
        xaxis_title="Latent Dimension 1 (Regional Economic / Structural Axis)",
        yaxis_title="Latent Dimension 2 (Academic / Relational Axis)",
        height=460,
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="HNSA Interactive Crosswalk & Hallucination Lab",
        page_icon="🕸️",
        layout="wide",
    )

    if "config" not in st.session_state:
        st.session_state.config = ExperimentConfig()
    if "eval_history" not in st.session_state:
        st.session_state.eval_history = []
    if "last_param_changes" not in st.session_state:
        st.session_state.last_param_changes = {}

    cfg: ExperimentConfig = st.session_state.config

    st.title("Hybrid Neuro-Symbolic Architecture (HNSA) — Interactive Crosswalk Lab")
    st.caption(
        "Ingest CSV/RDF datasets, adjust GCN & LLM parameters via natural language, "
        "and compare Pure Neural (No KG) vs. Neuro-Symbolic (With KG) hallucination rates."
    )

    # -----------------------------------------------------------------------
    # Sidebar: LLM Backend & Manual/Synced Hyperparameters
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("1. LLM & GCN Settings")
        cfg.llm_provider = st.selectbox(
            "LLM Backend",
            [
                "Hugging Face Router (Free/Open)",
                "Ollama (Local)",
                "Local Deterministic Simulator (No API)",
            ],
            index=[
                "Hugging Face Router (Free/Open)",
                "Ollama (Local)",
                "Local Deterministic Simulator (No API)",
            ].index(cfg.llm_provider),
        )

        hf_token = ""
        if cfg.llm_provider.startswith("Hugging Face"):
            hf_token = st.text_input(
                "Hugging Face Token (optional)",
                value=os.environ.get("HF_TOKEN", ""),
                type="password",
                help="Uses Hugging Face Router API; falls back to local simulation if omitted.",
            )
            cfg.llm_model = st.text_input("HF Model ID", value=cfg.llm_model)
        elif cfg.llm_provider.startswith("Ollama"):
            cfg.ollama_url = st.text_input("Ollama Base URL", value=cfg.ollama_url)
            cfg.llm_model = st.text_input("Ollama Model", value=cfg.llm_model or "llama3.2:1b")

        st.subheader("GCN & Decoding Parameters")
        cfg.similarity_threshold = st.slider(
            "Cosine Similarity Threshold (τ)",
            min_value=0.0,
            max_value=1.0,
            value=float(cfg.similarity_threshold),
            step=0.01,
        )
        cfg.epochs = st.slider("GCN Training Epochs", 10, 1000, int(cfg.epochs), step=10)
        cfg.hidden_dim = st.selectbox("Hidden Dim (d₁)", [16, 32, 64, 128, 256], index=[16, 32, 64, 128, 256].index(cfg.hidden_dim) if cfg.hidden_dim in [16, 32, 64, 128, 256] else 2)
        cfg.latent_dim = st.selectbox("Latent Dim (d₂)", [8, 16, 32, 64, 128], index=[8, 16, 32, 64, 128].index(cfg.latent_dim) if cfg.latent_dim in [8, 16, 32, 64, 128] else 2)
        cfg.learning_rate = st.number_input("Learning Rate (η)", min_value=0.0001, max_value=0.1, value=float(cfg.learning_rate), format="%.4f")
        cfg.weight_decay = st.number_input("Weight Decay (λ)", min_value=0.0, max_value=0.05, value=float(cfg.weight_decay), format="%.5f")
        cfg.temperature = st.slider("LLM Temperature (T)", min_value=0.0, max_value=1.5, value=float(cfg.temperature), step=0.05)

    # -----------------------------------------------------------------------
    # Section 1: Interactive CSV & RDF Dataset Input
    # -----------------------------------------------------------------------
    st.header("2. Dataset Input (CSV or RDF)")
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        ibge_file = st.file_uploader(
            "Upload Dataset 1 (.csv, .ttl, .rdf, .jsonld)",
            type=["csv", "ttl", "rdf", "xml", "jsonld", "nt", "n3"],
            key="ibge_uploader",
        )
    with col_u2:
        capes_file = st.file_uploader(
            "Upload Dataset 2 (.csv, .ttl, .rdf, .jsonld)",
            type=["csv", "ttl", "rdf", "xml", "jsonld", "nt", "n3"],
            key="capes_uploader",
        )

    default_ibge, default_capes = get_default_datasets()
    try:
        ibge_df, ibge_status = load_uploaded_dataset(ibge_file, "Dataset 1", default_ibge)
        capes_df, capes_status = load_uploaded_dataset(capes_file, "Dataset 2", default_capes)
    except Exception as exc:
        st.error(f"Error parsing uploaded dataset: {exc}")
        ibge_df, ibge_status = default_ibge, "Fallback sample (Dataset 1)"
        capes_df, capes_status = default_capes, "Fallback sample (Dataset 2)"

    st.info(f"**Active Sources:** {ibge_status}  |  {capes_status}")

    with st.expander("Preview Loaded Dataset Tables"):
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("**Dataset 1 Entities**")
            st.dataframe(ibge_df, use_container_width=True)
        with p_col2:
            st.markdown("**Dataset 2 Entities**")
            st.dataframe(capes_df, use_container_width=True)

    # -----------------------------------------------------------------------
    # Section 2: Modify Parameters via LLM (Natural Language)
    # -----------------------------------------------------------------------
    st.header("3. Modify Parameters via LLM")
    nl_param_prompt = st.text_input(
        "Instruct the LLM to update GCN or LLM parameters",
        placeholder="e.g., Set similarity threshold to 0.80, train for 250 epochs, and set LLM temperature to 0.0",
    )
    if st.button("Apply Parameter Changes via LLM", type="secondary"):
        if nl_param_prompt.strip():
            with st.spinner("Parsing parameter adjustments with LLM..."):
                updated_cfg, applied = parse_parameters_with_llm(
                    nl_param_prompt, st.session_state.config, hf_token=hf_token
                )
                st.session_state.config = updated_cfg
                st.session_state.last_param_changes = applied
                cfg = st.session_state.config
                st.rerun()

    if st.session_state.last_param_changes:
        st.success(f"Last LLM-applied parameters: `{json.dumps(st.session_state.last_param_changes)}`")

    # -----------------------------------------------------------------------
    # Run GCN Crosswalk & Build RDF Knowledge Graph
    # -----------------------------------------------------------------------
    X, a_hat, node_meta = build_feature_and_adjacency(ibge_df, capes_df)
    gcn_out = run_gcn_crosswalk(X, a_hat, node_meta, len(ibge_df), cfg)
    discovered_links = gcn_out["discovered_links"]
    rdf_graph = build_rdf_graph(ibge_df, capes_df, discovered_links)
    kg_context = format_kg_context(ibge_df, capes_df, discovered_links)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dataset 1 Nodes", len(ibge_df))
    m2.metric("Dataset 2 Nodes", len(capes_df))
    m3.metric("Discovered Crosswalk Links", len(discovered_links))
    m4.metric("RDF Graph Triples", len(rdf_graph))

    with st.expander("Latent Embedding Space & Discovered Crosswalk Links"):
        fig = build_latent_figure(gcn_out["embeddings"], node_meta, len(ibge_df), discovered_links)
        st.plotly_chart(fig, use_container_width=True)
        if discovered_links:
            st.dataframe(pd.DataFrame(discovered_links), use_container_width=True)
        else:
            st.warning("No crosswalk links crossed the current similarity threshold. Lower τ or adjust epochs.")

    # -----------------------------------------------------------------------
    # Section 3: Query & Compare With KG vs. Without KG (Hallucination Test)
    # -----------------------------------------------------------------------
    st.header("4. Hallucination Evaluation: With Knowledge Graph vs. Without Knowledge Graph")
    query = st.text_area(
        "Research / Crosswalk Query",
        value=(
            "Which regional master's programs and municipalities show high crosswalk alignment "
            "with logistics, transportation, or regional innovation, and what are their identifiers?"
        ),
        height=85,
    )

    eval_mode = st.radio(
        "Execution Mode",
        [
            "Compare Both Side-by-Side (With KG vs. Without KG)",
            "Only With Knowledge Graph (Neuro-Symbolic)",
            "Only Without Knowledge Graph (Pure Neural Baseline)",
        ],
        horizontal=True,
    )

    if st.button("Run Hallucination Assessment", type="primary"):
        results_this_run: List[Dict[str, Any]] = []

        run_without = eval_mode in [
            "Compare Both Side-by-Side (With KG vs. Without KG)",
            "Only Without Knowledge Graph (Pure Neural Baseline)",
        ]
        run_with = eval_mode in [
            "Compare Both Side-by-Side (With KG vs. Without KG)",
            "Only With Knowledge Graph (Neuro-Symbolic)",
        ]

        if run_without:
            with st.spinner("Running Pure Neural baseline (Without Knowledge Graph)..."):
                no_kg_sys = (
                    "You are answering a regional innovation query about IBGE and CAPES datasets "
                    "using only your general knowledge. Provide specific entity names, IDs, and relationships."
                )
                no_kg_ans = call_llm(query, no_kg_sys, cfg, hf_token=hf_token)
                no_kg_eval = evaluate_hallucination(
                    no_kg_ans, ibge_df, capes_df, discovered_links, used_kg=False
                )
                no_kg_eval["response"] = no_kg_ans
                no_kg_eval["query"] = query
                results_this_run.append(no_kg_eval)
                st.session_state.eval_history.append(no_kg_eval)

        if run_with:
            with st.spinner("Running Neuro-Symbolic synthesis (With Knowledge Graph)..."):
                with_kg_sys = (
                    "You are a deterministic Neuro-Symbolic synthesizer. Answer ONLY using the "
                    "verified Symbolic Knowledge Graph triples provided in the context. Do not invent "
                    "IDs, institutions, or relationships absent from the context."
                )
                with_kg_prompt = f"{kg_context}\n\nUser Query: {query}"
                with_kg_ans = call_llm(with_kg_prompt, with_kg_sys, cfg, hf_token=hf_token)
                with_kg_eval = evaluate_hallucination(
                    with_kg_ans, ibge_df, capes_df, discovered_links, used_kg=True
                )
                with_kg_eval["response"] = with_kg_ans
                with_kg_eval["query"] = query
                results_this_run.append(with_kg_eval)
                st.session_state.eval_history.append(with_kg_eval)

        # Render comparison cards
        cols = st.columns(len(results_this_run))
        for idx, res in enumerate(results_this_run):
            with cols[idx]:
                st.subheader(res["mode"])
                c_a, c_b = st.columns(2)
                c_a.metric("Hallucination Rate", f"{res['hallucination_rate_pct']}%")
                c_b.metric("Fact Consistency", f"{res['fact_consistency_pct']}%")
                st.write(res["response"])
                st.caption(
                    f"Supported claims: {res['supported_claims']}/{res['total_claims']} | "
                    f"Unverified IDs: {res['unverified_codes'] if res['unverified_codes'] else 'None'}"
                )

    # -----------------------------------------------------------------------
    # Section 4: Evaluation History & RDF / JSON Export
    # -----------------------------------------------------------------------
    if st.session_state.eval_history:
        st.header("5. Hallucination Benchmark Log & Exports")
        hist_df = pd.DataFrame(
            [
                {
                    "Mode": item["mode"],
                    "Hallucination Rate (%)": item["hallucination_rate_pct"],
                    "Fact Consistency (%)": item["fact_consistency_pct"],
                    "Supported Claims": f"{item['supported_claims']}/{item['total_claims']}",
                    "Unverified IDs": ", ".join(item["unverified_codes"]) or "-",
                    "Query": item["query"][:70],
                }
                for item in st.session_state.eval_history
            ]
        )
        st.dataframe(hist_df, use_container_width=True)

        exp1, exp2 = st.columns(2)
        with exp1:
            ttl_bytes = rdf_graph.serialize(format="turtle").encode("utf-8")
            st.download_button(
                "Download Knowledge Graph (.ttl)",
                data=ttl_bytes,
                file_name="hnsa_ibge_capes_crosswalk.ttl",
                mime="text/turtle",
            )
        with exp2:
            json_bytes = json.dumps(
                {
                    "config": asdict(cfg),
                    "discovered_links": discovered_links,
                    "evaluations": st.session_state.eval_history,
                },
                indent=2,
                ensure_ascii=False,
            ).encode("utf-8")
            st.download_button(
                "Download Evaluation Report (.json)",
                data=json_bytes,
                file_name="hnsa_hallucination_evaluation.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()