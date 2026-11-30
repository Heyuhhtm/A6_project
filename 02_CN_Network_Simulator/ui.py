"""Streamlit UI for Project 2: Department Network Design and Simulation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

try:
    from .logic import (
        DEFAULT_ACL_RULES,
        DEFAULT_VLANS,
        PROTOCOL_FLOWS,
        TOPOLOGY_EDGES,
        TOPOLOGY_POSITIONS,
        ACLRule,
        compute_link_delays,
        compute_vlsm,
        evaluate_packet,
        inspect_cidr,
    )
except ImportError:
    from logic import (
        DEFAULT_ACL_RULES,
        DEFAULT_VLANS,
        PROTOCOL_FLOWS,
        TOPOLOGY_EDGES,
        TOPOLOGY_POSITIONS,
        ACLRule,
        compute_link_delays,
        compute_vlsm,
        evaluate_packet,
        inspect_cidr,
    )


def _draw_topology(highlight_hops: list[str] | None = None, allowed: bool = True, drop_node: str | None = None) -> plt.Figure:
    """Render hierarchical department topology with optional packet path overlay."""
    G = nx.Graph()
    for u, v, _ in TOPOLOGY_EDGES:
        G.add_edge(u, v)

    hops = highlight_hops or []
    hop_set = set(hops)
    path_edges = set(zip(hops, hops[1:])) | set(zip(hops[1:], hops))

    node_colors = []
    for node in G.nodes():
        if drop_node and node == drop_node:
            node_colors.append("#ef4444")
        elif node in hop_set:
            node_colors.append("#34d399" if allowed else "#fbbf24")
        elif node in ("Internet", "Firewall"):
            node_colors.append("#fecaca")
        elif "Switch" in node or "AP" in node:
            node_colors.append("#bfdbfe")
        else:
            node_colors.append("#e2e8f0")

    edge_colors = []
    edge_widths = []
    for u, v in G.edges():
        if (u, v) in path_edges:
            edge_colors.append("#059669" if allowed else "#dc2626")
            edge_widths.append(3.2)
        else:
            edge_colors.append("#94a3b8")
            edge_widths.append(1.4)

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    nx.draw_networkx(
        G,
        TOPOLOGY_POSITIONS,
        ax=ax,
        node_size=2100,
        font_size=7.8,
        font_weight="bold",
        node_color=node_colors,
        edge_color=edge_colors,
        width=edge_widths,
        with_labels=True,
    )
    edge_labels = {(u, v): lbl for u, v, lbl in TOPOLOGY_EDGES}
    nx.draw_networkx_edge_labels(G, TOPOLOGY_POSITIONS, edge_labels=edge_labels, ax=ax, font_size=6.5)
    ax.set_title("Hierarchical Campus Department Topology", fontsize=11, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    return fig


def render_app() -> None:
    """Render the full Computer Networks Simulator UI."""
    st.title("🌐 Department Network Design and Simulation")
    st.caption("A6 Project 2 | Computer Networks | Uttam Kumar Gupta | 24TEC2CS173")

    st.markdown(
        "Design a segmented departmental LAN using VLANs, VLSM IPv4 subnetting, ordered ACL firewall rules, "
        "and protocol walkthroughs. All routing and policy checks are conceptual simulations and do not connect "
        "to physical routers or university infrastructure."
    )

    if "cn_acl_rules" not in st.session_state:
        st.session_state["cn_acl_rules"] = [ACLRule(**vars(r)) for r in DEFAULT_ACL_RULES]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Topology & VLAN Plan",
            "🧮 CIDR & VLSM Planner",
            "🛡️ Packet Tracer & Firewall ACL",
            "📡 Protocols & Delay Lab",
        ]
    )

    # ------------------------------------------------------------------ TAB 1
    with tab1:
        left, right = st.columns([1.15, 1.35])
        with left:
            st.subheader("Logical VLAN & Subnet Plan")
            vlan_df = pd.DataFrame(DEFAULT_VLANS)
            st.dataframe(vlan_df, hide_index=True, use_container_width=True)
            st.markdown(
                """
                **Design Principles Applied:**
                - **Hierarchical Star Topology**: Separates Core L3 switching from access-layer switches and Wi-Fi AP.
                - **802.1Q VLAN Trunking**: Isolates broadcast domains across Faculty, Labs, Administration, Student Wi-Fi, and Management.
                - **Least-Privilege Zoning**: Guest/Student wireless traffic cannot reach internal management planes.
                """
            )
        with right:
            st.subheader("Hierarchical Network Diagram")
            fig = _draw_topology()
            st.pyplot(fig)
            plt.close(fig)

    # ------------------------------------------------------------------ TAB 2
    with tab2:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.subheader("IPv4 CIDR Calculator")
            cidr = st.text_input("IPv4 Network (CIDR)", "192.168.20.0/24", key="cn_cidr_input")
            try:
                info = inspect_cidr(cidr)
                m1, m2, m3 = st.columns(3)
                m1.metric("Network", info["network_address"])
                m2.metric("Broadcast", info["broadcast_address"])
                m3.metric("Usable Hosts", info["usable_hosts"])
                st.dataframe(
                    pd.DataFrame(
                        [
                            ("Canonical CIDR", info["cidr"]),
                            ("Subnet Mask", info["netmask"]),
                            ("Wildcard Mask", info["wildcard_mask"]),
                            ("Binary Mask", info["binary_mask"]),
                            ("Usable Host Range", f"{info['first_usable']} – {info['last_usable']}"),
                            ("Address Scope", "Private (RFC 1918)" if info["is_private"] else "Public / Other"),
                        ],
                        columns=["Property", "Value"],
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
            except ValueError as exc:
                st.error(f"Invalid CIDR: {exc}")

        with c2:
            st.subheader("VLSM Subnet Allocator")
            base_block = st.text_input("Base IPv4 Block", "192.168.0.0/22", key="cn_vlsm_base")
            default_reqs = pd.DataFrame(
                [
                    {"Department": "Student Wi-Fi", "Hosts Needed": 200},
                    {"Department": "Computer Lab", "Hosts Needed": 110},
                    {"Department": "Faculty", "Hosts Needed": 50},
                    {"Department": "Administration", "Hosts Needed": 25},
                    {"Department": "Network Management", "Hosts Needed": 10},
                ]
            )
            edited_reqs = st.data_editor(default_reqs, num_rows="dynamic", use_container_width=True, key="cn_vlsm_editor")
            reqs = [
                (str(row["Department"]), int(row["Hosts Needed"]))
                for _, row in edited_reqs.dropna().iterrows()
            ]
            allocs, vlsm_err = compute_vlsm(base_block, reqs)
            if vlsm_err:
                st.warning(vlsm_err)
            if allocs:
                st.dataframe(pd.DataFrame(allocs), hide_index=True, use_container_width=True)

    # ------------------------------------------------------------------ TAB 3
    with tab3:
        st.subheader("Stateful Packet Routing & Firewall ACL Simulator")
        vlan_names = [row["Department"] for row in DEFAULT_VLANS]
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        src_name = p_col1.selectbox("Source VLAN", vlan_names, index=3, key="cn_src")
        dst_name = p_col2.selectbox("Destination VLAN", vlan_names, index=1, key="cn_dst")
        svc_name = p_col3.selectbox(
            "Destination Service",
            ["Internet", "Internal department resource", "Network management interface"],
            key="cn_svc",
        )
        proto = p_col4.selectbox("Protocol / Port", ["TCP/443 (HTTPS)", "TCP/22 (SSH)", "UDP/53 (DNS)", "ICMP (Ping)"], key="cn_proto")

        sim_clicked = st.button("Simulate Packet Flow", type="primary", key="cn_sim_btn")
        if sim_clicked or "cn_last_sim" not in st.session_state:
            st.session_state["cn_last_sim"] = evaluate_packet(
                src_name, dst_name, svc_name, protocol=proto, rules=st.session_state["cn_acl_rules"]
            )

        res = st.session_state["cn_last_sim"]
        s_left, s_right = st.columns([1.05, 1.35])
        with s_left:
            if res["allowed"]:
                st.success(f"SIMULATED VERDICT: **ALLOWED** (Matched `{res['matched_rule'].rule_id}`)")
            else:
                st.error(f"SIMULATED VERDICT: **BLOCKED** (Matched `{res['matched_rule'].rule_id}`)")
            st.write(f"**Source Subnet:** `{res['source_subnet']}` | **Destination Subnet:** `{res['dest_subnet']}`")
            for step in res["trace_steps"]:
                st.markdown(step)
            st.caption("Conceptual security policy for demonstration only; does not represent live campus firewall rules.")

        with s_right:
            fig_path = _draw_topology(
                highlight_hops=res["hops"],
                allowed=res["allowed"],
                drop_node=res["drop_node"],
            )
            st.pyplot(fig_path)
            plt.close(fig_path)

        with st.expander("Inspect & Customize Ordered Firewall ACL Table"):
            rules_df = pd.DataFrame(
                [
                    {
                        "Enabled": r.enabled,
                        "Priority": r.priority,
                        "Rule ID": r.rule_id,
                        "Source": r.source,
                        "Destination": r.destination,
                        "Service": r.service,
                        "Action": r.action,
                        "Rationale": r.rationale,
                    }
                    for r in st.session_state["cn_acl_rules"]
                ]
            )
            edited_acl = st.data_editor(
                rules_df,
                hide_index=True,
                use_container_width=True,
                disabled=["Rule ID"],
                key="cn_acl_editor",
            )
            c_apply, c_reset = st.columns(2)
            if c_apply.button("Apply ACL Changes", key="cn_acl_apply"):
                st.session_state["cn_acl_rules"] = [
                    ACLRule(
                        rule_id=str(row["Rule ID"]),
                        priority=int(row["Priority"]),
                        source=str(row["Source"]),
                        destination=str(row["Destination"]),
                        service=str(row["Service"]),
                        action=str(row["Action"]),
                        rationale=str(row["Rationale"]),
                        enabled=bool(row["Enabled"]),
                    )
                    for _, row in edited_acl.iterrows()
                ]
                st.session_state["cn_last_sim"] = evaluate_packet(
                    src_name, dst_name, svc_name, protocol=proto, rules=st.session_state["cn_acl_rules"]
                )
                st.rerun()
            if c_reset.button("Reset Default ACL Policy", key="cn_acl_reset"):
                st.session_state["cn_acl_rules"] = [ACLRule(**vars(r)) for r in DEFAULT_ACL_RULES]
                st.rerun()

    # ------------------------------------------------------------------ TAB 4
    with tab4:
        st.subheader("Core Protocol Walkthroughs & Link Delay Calculator")
        pr_left, pr_right = st.columns([1.3, 1])
        with pr_left:
            selected_proto = st.selectbox("Select Protocol Sequence", list(PROTOCOL_FLOWS.keys()), key="cn_proto_walk")
            st.dataframe(pd.DataFrame(PROTOCOL_FLOWS[selected_proto]), hide_index=True, use_container_width=True)
        with pr_right:
            st.markdown("#### Transmission + Propagation Delay Model")
            pkt_bytes = st.slider("Packet Size (Bytes)", 64, 1500, 1024, key="cn_pkt_bytes")
            bw_mbps = st.select_slider("Link Bandwidth (Mbps)", options=[10, 100, 1000, 10000], value=100, key="cn_bw")
            dist_km = st.slider("Link Distance (km)", 0.1, 200.0, 5.0, key="cn_dist")
            delays = compute_link_delays(pkt_bytes, float(bw_mbps), float(dist_km))
            d1, d2 = st.columns(2)
            d1.metric("Transmission Delay", f"{delays['transmission_ms']:.4f} ms")
            d2.metric("Propagation Delay", f"{delays['propagation_ms']:.4f} ms")
            d3, d4 = st.columns(2)
            d3.metric("One-Way Latency", f"{delays['one_way_ms']:.4f} ms")
            d4.metric("Estimated RTT", f"{delays['rtt_ms']:.4f} ms")
