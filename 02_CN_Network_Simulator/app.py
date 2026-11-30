import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import ipaddress

st.set_page_config(page_title="CN Network Simulator", page_icon="🌐", layout="wide")
st.title("🌐 Department Network Design and Simulation")
st.caption("A6 Project | Computer Networks | Uttam Kumar Gupta | 24TEC2CS")

st.markdown("""
Design a small departmental LAN using VLANs and IPv4 subnets. The application visualizes
a conceptual topology and simulates routing and access-control decisions. It does not
configure physical routers or connect to the university network.
""")

vlans = pd.DataFrame([
    [10, "Faculty", "192.168.10.0/24", "192.168.10.1"],
    [20, "Computer Lab", "192.168.20.0/24", "192.168.20.1"],
    [30, "Administration", "192.168.30.0/24", "192.168.30.1"],
    [40, "Student Wi-Fi", "192.168.40.0/24", "192.168.40.1"],
    [99, "Network Management", "192.168.99.0/24", "192.168.99.1"],
], columns=["VLAN ID","Department","Subnet","Gateway"])

left, right = st.columns([1,1])
with left:
    st.subheader("Logical addressing plan")
    st.dataframe(vlans, hide_index=True, use_container_width=True)
with right:
    st.subheader("Topology")
    G=nx.Graph()
    edges=[
        ("Internet","Firewall"),("Firewall","Core Switch"),
        ("Core Switch","Faculty Switch"),("Core Switch","Lab Switch"),
        ("Core Switch","Admin Switch"),("Core Switch","Wi-Fi AP"),
        ("Faculty Switch","Faculty PCs"),("Lab Switch","Lab PCs"),
        ("Admin Switch","Admin PCs"),("Wi-Fi AP","Student Devices")
    ]
    G.add_edges_from(edges)
    pos=nx.spring_layout(G, seed=8)
    fig,ax=plt.subplots(figsize=(7,5))
    nx.draw_networkx(G,pos,ax=ax,node_size=1600,font_size=7,
                     node_color="#cfe8ff",edge_color="#64748b",with_labels=True)
    ax.axis("off")
    st.pyplot(fig)

st.divider()
st.subheader("IPv4 subnet calculator")
cidr = st.text_input("Enter an IPv4 network in CIDR notation", "192.168.20.0/24")
try:
    net=ipaddress.ip_network(cidr, strict=False)
    c1,c2,c3=st.columns(3)
    c1.metric("Network address", str(net.network_address))
    c2.metric("Broadcast address", str(net.broadcast_address))
    c3.metric("Usable hosts", str(net.num_addresses-2 if net.version==4 and net.prefixlen<31 else net.num_addresses))
    st.write(f"Subnet mask: **{net.netmask}** | Prefix: **/{net.prefixlen}**")
except ValueError:
    st.error("Enter a valid IPv4 CIDR network, for example 192.168.1.0/24.")

st.divider()
st.subheader("Packet routing and access-policy simulation")
vlan_options = {row["Department"]: row for _,row in vlans.iterrows()}
src_name=st.selectbox("Source network", list(vlan_options), index=3)
dst_name=st.selectbox("Destination network", list(vlan_options), index=1)
destination_service=st.selectbox("Destination service", ["Internet","Internal department resource","Network management interface"])
# Example least-privilege policy: student Wi-Fi may reach internet, not management or internal admin resources.
def allowed(source, destination, service):
    if source == "Student Wi-Fi":
        return service == "Internet"
    if service == "Network management interface":
        return source == "Network Management"
    if source == destination:
        return True
    if source == "Administration":
        return destination in ["Faculty","Computer Lab"]
    if source == "Faculty":
        return destination in ["Computer Lab","Administration"]
    if source == "Computer Lab":
        return destination == "Faculty"
    return False

if st.button("Simulate packet", type="primary"):
    src=vlan_options[src_name]["Subnet"]
    dst=vlan_options[dst_name]["Subnet"]
    permitted=allowed(src_name,dst_name,destination_service)
    st.write(f"**Source subnet:** {src}")
    st.write(f"**Destination subnet:** {dst}")
    st.write("1. Source host creates an IP packet.")
    st.write("2. Host forwards off-subnet traffic to its default gateway.")
    st.write("3. Layer 3 gateway checks routing and access policy.")
    st.write("4. Packet is evaluated against the illustrative rule set.")
    if permitted:
        st.success("SIMULATED RESULT: ALLOWED by the example policy.")
    else:
        st.error("SIMULATED RESULT: BLOCKED by the example policy.")
    st.caption("These are illustrative policy rules for the project demonstration. They are not university security rules.")

st.info("Concepts demonstrated: LAN, star topology, switches, router/firewall, VLANs, IPv4 subnetting, default gateway and access control.")
