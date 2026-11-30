"""Streamlit UI for Project 1: Algorithm Visualizer and Performance Analyzer."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

try:
    from .logic import (
        ALGORITHM_COMPLEXITY,
        SAMPLE_GRAPHS,
        SEARCH_ALGORITHMS,
        SORT_ALGORITHMS,
        StepFrame,
        benchmark_sorts,
        generate_preset_array,
        parse_values,
        quick_sort_steps,
        run_graph_algorithm,
    )
except ImportError:
    from logic import (
        ALGORITHM_COMPLEXITY,
        SAMPLE_GRAPHS,
        SEARCH_ALGORITHMS,
        SORT_ALGORITHMS,
        StepFrame,
        benchmark_sorts,
        generate_preset_array,
        parse_values,
        quick_sort_steps,
        run_graph_algorithm,
    )


def _draw_step_bars(frame: StepFrame, title: str) -> plt.Figure:
    """Render color-coded bar chart for a single algorithm step."""
    arr = frame.array
    colors = []
    active_set = set(frame.active_indices)
    sorted_set = set(frame.sorted_indices)
    for idx in range(len(arr)):
        if frame.pivot_index is not None and idx == frame.pivot_index:
            colors.append("#e11d48")  # rose: pivot / midpoint
        elif idx in sorted_set:
            colors.append("#0d9488")  # teal: sorted / found
        elif idx in active_set:
            colors.append("#f59e0b")  # amber: active range / compared
        else:
            colors.append("#60a5fa")  # sky blue: unprocessed

    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.bar(range(len(arr)), arr, color=colors, edgecolor="#1e293b", linewidth=0.6)
    if len(arr) <= 25:
        for idx, bar in enumerate(bars):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(1, max(arr) * 0.02 if arr else 1),
                str(arr[idx]),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Array Index")
    ax.set_ylabel("Value")
    ax.set_xticks(range(len(arr)))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig


def render_app() -> None:
    """Render the full DAA Algorithm Visualizer & Performance Analyzer UI."""
    st.title("📊 Algorithm Visualizer and Performance Analyzer")
    st.caption("A6 Project 1 | Design and Analysis of Algorithms | Uttam Kumar Gupta | 24TEC2CS173")

    st.markdown(
        "Explore sorting, searching, and graph algorithms step-by-step, compare empirical "
        "operation counts across input sizes, and inspect theoretical time/space complexities. "
        "Browser timing measurements are illustrative and depend on hardware and Python overhead."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎬 Step-by-Step Visualizer",
            "📈 Empirical Benchmark",
            "🕸️ Graph Traversal & Shortest Path",
            "📚 Complexity & Recurrences",
        ]
    )

    # ------------------------------------------------------------------ TAB 1
    with tab1:
        c_left, c_right = st.columns([1, 2.2])
        with c_left:
            st.subheader("Configuration")
            mode = st.radio("Operation", ["Sorting", "Searching"], key="daa_mode")
            if mode == "Sorting":
                algorithm = st.selectbox("Algorithm", list(SORT_ALGORITHMS.keys()), key="daa_sort_algo")
                pivot_strategy = (
                    st.selectbox(
                        "Quick Sort Pivot Strategy",
                        ["Last Element", "First Element", "Median-of-Three", "Random"],
                        key="daa_pivot",
                    )
                    if algorithm == "Quick Sort"
                    else "Last Element"
                )
            else:
                algorithm = st.selectbox("Algorithm", list(SEARCH_ALGORITHMS.keys()), key="daa_search_algo")
                pivot_strategy = "Last Element"

            preset = st.selectbox(
                "Input Preset",
                ["Default Example", "Random", "Nearly Sorted", "Reverse Sorted (Worst Case)", "Many Duplicates", "Custom"],
                key="daa_preset",
            )
            if preset == "Custom":
                raw = st.text_input("Comma-separated integers (max 60)", "38, 27, 43, 3, 9, 82, 10", key="daa_raw")
            else:
                size = st.slider("Array Size", 6, 30, 12, key="daa_size") if preset != "Default Example" else 7
                seed = st.number_input("Seed", min_value=1, max_value=999, value=42, key="daa_seed") if preset != "Default Example" else 42
                generated = generate_preset_array(preset, size, int(seed))
                raw = ", ".join(map(str, generated))
                st.code(raw, language="text")

            key_val = st.number_input("Search Key", value=43, step=1, key="daa_search_key") if mode == "Searching" else None
            run_clicked = st.button("Run Algorithm", type="primary", use_container_width=True, key="daa_run_btn")

        values, err = parse_values(raw)
        if err:
            with c_right:
                st.error(f"Invalid input: {err}")
        else:
            if run_clicked or "daa_last_result" not in st.session_state:
                if mode == "Sorting":
                    if algorithm == "Quick Sort":
                        res = quick_sort_steps(values, pivot_strategy=pivot_strategy)
                    else:
                        res = SORT_ALGORITHMS[algorithm](values)
                else:
                    res = SEARCH_ALGORITHMS[algorithm](values, int(key_val))
                st.session_state["daa_last_result"] = {
                    "mode": mode,
                    "algorithm": algorithm,
                    "values": values,
                    "key": key_val,
                    "res": res,
                }

            saved = st.session_state["daa_last_result"]
            res = saved["res"]
            with c_right:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Recorded Steps", len(res.steps))
                m2.metric("Comparisons", res.comparisons)
                m3.metric("Writes / Swaps", res.writes)
                m4.metric("Elapsed (ms)", f"{res.elapsed_ms:.3f}")

                if saved["mode"] == "Sorting":
                    st.success(f"**Sorted Output:** {res.output}")
                else:
                    idx = res.output
                    if saved["algorithm"] != "Linear Search":
                        st.caption(f"Sorted search array: {res.extra_array}")
                    if isinstance(idx, int) and idx >= 0:
                        st.success(f"Key **{saved['key']}** found at index **{idx}**.")
                    else:
                        st.warning(f"Key **{saved['key']}** was not found in the array.")

                if res.steps:
                    step_num = (
                        st.slider(
                            "Inspect Step",
                            min_value=1,
                            max_value=len(res.steps),
                            value=len(res.steps),
                            key="daa_step_slider",
                        )
                        if len(res.steps) > 1
                        else 1
                    )
                    frame = res.steps[step_num - 1]
                    st.info(f"**Step {step_num}/{len(res.steps)}:** {frame.description}")
                    fig = _draw_step_bars(frame, f"{saved['algorithm']} — Step {step_num}")
                    st.pyplot(fig)
                    plt.close(fig)
                    st.caption("Legend: 🟦 Unprocessed | 🟨 Active Range / Compared | 🟥 Pivot / Midpoint | 🟩 Sorted / Found")

                    with st.expander("View Complete Step-by-Step Trace"):
                        trace_df = pd.DataFrame(
                            [
                                {
                                    "Step": i,
                                    "Description": s.description,
                                    "Comparisons": s.comparisons,
                                    "Writes": s.writes,
                                    "Array State": str(s.array),
                                }
                                for i, s in enumerate(res.steps, 1)
                            ]
                        )
                        st.dataframe(trace_df, hide_index=True, use_container_width=True)

    # ------------------------------------------------------------------ TAB 2
    with tab2:
        st.subheader("Head-to-Head Sorting Benchmark")
        st.write("Compare actual execution time and total primitive operations across increasing input sizes.")

        b1, b2 = st.columns([1.5, 1])
        with b1:
            chosen_algos = st.multiselect(
                "Select Sorting Algorithms",
                list(SORT_ALGORITHMS.keys()),
                default=["Merge Sort", "Quick Sort", "Heap Sort", "Insertion Sort"],
                key="daa_bench_algos",
            )
        with b2:
            dist = st.selectbox(
                "Input Distribution",
                ["Random", "Nearly Sorted", "Reverse Sorted (Worst Case)", "Many Duplicates"],
                key="daa_bench_dist",
            )
        max_n = st.select_slider("Maximum Array Size (n)", options=[200, 400, 600, 800, 1000], value=600, key="daa_max_n")
        sizes = [25, 50, 100, 200] + ([400] if max_n >= 400 else []) + ([600] if max_n >= 600 else []) + ([800] if max_n >= 800 else []) + ([1000] if max_n >= 1000 else [])

        if st.button("Run Benchmark", type="primary", key="daa_bench_btn"):
            if not chosen_algos:
                st.warning("Select at least one algorithm.")
            else:
                rows = benchmark_sorts(chosen_algos, sizes, distribution=dist)
                st.session_state["daa_bench_df"] = pd.DataFrame(rows)

        if "daa_bench_df" in st.session_state:
            bdf = st.session_state["daa_bench_df"]
            st.dataframe(bdf, hide_index=True, use_container_width=True)

            p1, p2 = st.columns(2)
            with p1:
                fig_t, ax_t = plt.subplots(figsize=(6, 4))
                for algo_name, grp in bdf.groupby("Algorithm"):
                    ax_t.plot(grp["n"], grp["Time (ms)"], marker="o", label=algo_name)
                ax_t.set_title("Runtime vs Input Size (n)")
                ax_t.set_xlabel("Input size (n)")
                ax_t.set_ylabel("Time (ms)")
                ax_t.grid(True, linestyle="--", alpha=0.35)
                ax_t.legend()
                st.pyplot(fig_t)
                plt.close(fig_t)

            with p2:
                fig_op, ax_op = plt.subplots(figsize=(6, 4))
                for algo_name, grp in bdf.groupby("Algorithm"):
                    ax_op.plot(grp["n"], grp["Total Ops"], marker="s", label=algo_name)
                ax_op.set_title("Comparisons + Writes vs Input Size (n)")
                ax_op.set_xlabel("Input size (n)")
                ax_op.set_ylabel("Operation Count")
                ax_op.grid(True, linestyle="--", alpha=0.35)
                ax_op.legend()
                st.pyplot(fig_op)
                plt.close(fig_op)

    # ------------------------------------------------------------------ TAB 3
    with tab3:
        st.subheader("Graph Traversal & Shortest Path Lab")
        g_left, g_right = st.columns([1, 1.8])
        with g_left:
            graph_name = st.selectbox("Select Graph", list(SAMPLE_GRAPHS.keys()), key="daa_graph_name")
            gdata = SAMPLE_GRAPHS[graph_name]
            nodes = gdata["nodes"]
            edges = gdata["edges"]
            g_algo = st.selectbox("Graph Algorithm", ["Dijkstra", "BFS", "DFS"], key="daa_graph_algo")
            start_node = st.selectbox("Start Node", nodes, index=0, key="daa_graph_start")
            target_node = st.selectbox("Target Node", nodes, index=len(nodes) - 1, key="daa_graph_target")

            g_res = run_graph_algorithm(edges, start_node, target_node, algo=g_algo)
            st.markdown(f"**Traversal Order:** `{' -> '.join(g_res['order'])}`")
            if g_res["path"]:
                metric_label = "Total Path Weight" if g_algo == "Dijkstra" else "Hop Count"
                st.success(f"**Path:** `{' -> '.join(g_res['path'])}` | **{metric_label}:** `{g_res['cost']}`")
            else:
                st.warning("No path found between selected nodes.")

            if g_res["distances"]:
                dist_rows = [
                    {"Node": n, "Shortest Distance": ("∞" if d == float("inf") else int(d))}
                    for n, d in g_res["distances"].items()
                ]
                st.dataframe(pd.DataFrame(dist_rows), hide_index=True, use_container_width=True)

            with st.expander("Execution Trace"):
                for line in g_res["trace"]:
                    st.text(line)

        with g_right:
            G = nx.Graph()
            for u, v, w in edges:
                G.add_edge(u, v, weight=w)
            pos = nx.spring_layout(G, seed=12)
            path_nodes = g_res["path"]
            path_edges = set(zip(path_nodes, path_nodes[1:])) | set(zip(path_nodes[1:], path_nodes))

            fig_g, ax_g = plt.subplots(figsize=(7.5, 5))
            node_colors = [
                "#10b981" if n == start_node else "#ef4444" if n == target_node else "#fbbf24" if n in path_nodes else "#bfdbfe"
                for n in G.nodes()
            ]
            edge_colors = ["#dc2626" if (u, v) in path_edges else "#94a3b8" for u, v in G.edges()]
            edge_widths = [3.2 if (u, v) in path_edges else 1.5 for u, v in G.edges()]

            nx.draw_networkx(
                G,
                pos,
                ax=ax_g,
                node_color=node_colors,
                edge_color=edge_colors,
                width=edge_widths,
                node_size=1900,
                font_size=8.5,
                font_weight="bold",
            )
            edge_labels = nx.get_edge_attributes(G, "weight")
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax_g, font_size=9)
            ax_g.set_title(f"{graph_name} — {g_algo} ({start_node} → {target_node})")
            ax_g.axis("off")
            st.pyplot(fig_g)
            plt.close(fig_g)
            st.caption("Green: Start | Red: Target | Amber: Discovered Path | Red Edges: Selected Route")

    # ------------------------------------------------------------------ TAB 4
    with tab4:
        st.subheader("Algorithm Complexity & Recurrence Reference")
        st.dataframe(pd.DataFrame(ALGORITHM_COMPLEXITY), hide_index=True, use_container_width=True)
        st.markdown(
            """
            ### Key Analytical Takeaways
            - **Divide & Conquer (`Merge Sort`, `Quick Sort`)**: Splits problem into subproblems. Merge Sort guarantees $O(n \\log n)$ in all cases using $O(n)$ extra memory, while Quick Sort runs in-place with $O(n \\log n)$ expected time using randomized or median-of-three pivots (avoiding the $O(n^2)$ sorted-input pitfall of fixed-end pivots).
            - **Heap Sort**: Achieves $O(n \\log n)$ worst-case time and $O(1)$ auxiliary space using an implicit binary heap.
            - **Quadratic Sorts (`Insertion`, `Selection`, `Bubble`)**: Simple and low-overhead for tiny arrays; Insertion Sort reaches $O(n)$ on nearly sorted inputs.
            - **Graph Algorithms**: BFS finds unweighted shortest paths in $O(V + E)$; Dijkstra's greedy relaxation finds non-negative weighted shortest paths in $O((V + E) \\log V)$ using a min-heap.
            """
        )
