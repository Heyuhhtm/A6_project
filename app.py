"""Unified A6 CSE Portfolio Hub launching all four standalone projects."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Callable

import streamlit as st

st.set_page_config(page_title="A6 CSE Portfolio Hub — Uttam Kumar Gupta", page_icon="🎓", layout="wide")

ROOT = Path(__file__).resolve().parent


def _load_project_renderer(pkg_alias: str, folder_name: str) -> Callable[[], None]:
    """Load a project's ui.render_app cleanly inside its own isolated package namespace."""
    folder = ROOT / folder_name
    if pkg_alias not in sys.modules:
        pkg = types.ModuleType(pkg_alias)
        pkg.__path__ = [str(folder)]  # type: ignore[attr-defined]
        sys.modules[pkg_alias] = pkg

    logic_name = f"{pkg_alias}.logic"
    if logic_name not in sys.modules:
        logic_spec = importlib.util.spec_from_file_location(logic_name, folder / "logic.py")
        logic_mod = importlib.util.module_from_spec(logic_spec)
        sys.modules[logic_name] = logic_mod
        assert logic_spec and logic_spec.loader
        logic_spec.loader.exec_module(logic_mod)

    ui_name = f"{pkg_alias}.ui"
    if ui_name not in sys.modules:
        ui_spec = importlib.util.spec_from_file_location(ui_name, folder / "ui.py")
        ui_mod = importlib.util.module_from_spec(ui_spec)
        sys.modules[ui_name] = ui_mod
        assert ui_spec and ui_spec.loader
        ui_spec.loader.exec_module(ui_mod)

    return sys.modules[ui_name].render_app  # type: ignore[return-value]


def _render_home() -> None:
    st.title("🎓 A6 CSE Integrated Project Suite")
    st.caption("Uttam Kumar Gupta · Enrollment: 24TEC2CS173 · B.Tech CSE, Sem V, Section B · Batch 2024–2028")
    st.markdown(
        """
        Welcome to the unified **A6 Evaluation Portfolio** combining four modular CSE applications aligned
        with Coursera certifications. Use the **Navigation** menu in the sidebar to explore each application
        live, or run any project independently from its own folder.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("📊 1. DAA Algorithm Visualizer & Analyzer")
            st.write(
                "Interactive step-by-step scrubber for 6 sorting algorithms (including randomized/median-of-three "
                "Quick Sort), 3 searching algorithms, empirical runtime/operation benchmarks, and BFS/DFS/Dijkstra "
                "graph shortest-path visualization."
            )
            st.caption("Course: Stanford Online — Divide & Conquer, Sorting, Searching & Randomized Algorithms")

        with st.container(border=True):
            st.subheader("🤖 3. Supervised ML Student Performance Lab")
            st.write(
                "Deterministic synthetic dataset EDA, 5-model regression comparison (MAE/RMSE/R²/CV), 5-model "
                "at-risk classification with ROC & Precision-Recall curves, interactive what-if simulator, and CSV batch scoring."
            )
            st.caption("Course: DeepLearning.AI & Stanford — Supervised Machine Learning")

    with c2:
        with st.container(border=True):
            st.subheader("🌐 2. Department Network Design & Simulator")
            st.write(
                "Hierarchical campus VLAN topology, IPv4 CIDR & binary mask inspector, automated VLSM subnet "
                "allocator, customizable ordered firewall ACL engine with path highlighting, and TCP/DHCP/ARP walkthroughs."
            )
            st.caption("Course: Google — The Bits and Bytes of Computer Networking")

        with st.container(border=True):
            st.subheader("💬 4. AI-Powered Student Assistance System")
            st.write(
                "Conversational multi-turn assistant powered by hybrid Word TF-IDF + Character N-Gram + Keyword retrieval, "
                "explainable candidate ranking, built-in IR benchmark (Top-1, Top-3, MRR), and live Knowledge Base editor."
            )
            st.caption("Course: DeepLearning.AI — AI For Everyone")

    st.info(
        "**Academic Integrity Note:** All ML data is synthetic, network simulations are conceptual, and the AI assistant "
        "uses local curated FAQ retrieval with an explicit similarity fallback rather than an external LLM."
    )


PAGES = {
    "🏠 Portfolio Overview": _render_home,
    "📊 01 · DAA Visualizer": lambda: _load_project_renderer("proj_01", "01_DAA_Algorithm_Visualizer")(),
    "🌐 02 · CN Simulator": lambda: _load_project_renderer("proj_02", "02_CN_Network_Simulator")(),
    "🤖 03 · ML Workbench": lambda: _load_project_renderer("proj_03", "03_ML_Student_Performance")(),
    "💬 04 · AI Assistant": lambda: _load_project_renderer("proj_04", "04_AI_Student_Assistant")(),
}

with st.sidebar:
    st.title("A6 CSE Portfolio")
    selected_page = st.radio("Select Module", list(PAGES.keys()), key="hub_nav")
    st.divider()
    st.caption("Vivekananda Global University, Jaipur\nB.Tech CSE (2024–2028)")

PAGES[selected_page]()
