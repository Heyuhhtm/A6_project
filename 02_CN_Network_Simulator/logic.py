"""Pure networking, subnetting, VLSM, ACL policy, and protocol simulation logic for Project 2 (CN)."""

from __future__ import annotations

import ipaddress
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


DEFAULT_VLANS = [
    {
        "VLAN ID": 10,
        "Department": "Faculty",
        "Subnet": "192.168.10.0/24",
        "Gateway": "192.168.10.1",
        "Switch / AP": "Faculty Switch",
        "Endpoint": "Faculty PCs",
        "Zone": "Internal Trusted",
    },
    {
        "VLAN ID": 20,
        "Department": "Computer Lab",
        "Subnet": "192.168.20.0/24",
        "Gateway": "192.168.20.1",
        "Switch / AP": "Lab Switch",
        "Endpoint": "Lab PCs",
        "Zone": "Lab Zone",
    },
    {
        "VLAN ID": 30,
        "Department": "Administration",
        "Subnet": "192.168.30.0/24",
        "Gateway": "192.168.30.1",
        "Switch / AP": "Admin Switch",
        "Endpoint": "Admin PCs",
        "Zone": "Restricted Admin",
    },
    {
        "VLAN ID": 40,
        "Department": "Student Wi-Fi",
        "Subnet": "192.168.40.0/24",
        "Gateway": "192.168.40.1",
        "Switch / AP": "Wi-Fi AP",
        "Endpoint": "Student Devices",
        "Zone": "Guest / Untrusted",
    },
    {
        "VLAN ID": 99,
        "Department": "Network Management",
        "Subnet": "192.168.99.0/24",
        "Gateway": "192.168.99.1",
        "Switch / AP": "Core Switch",
        "Endpoint": "NMS Console",
        "Zone": "Management",
    },
]

TOPOLOGY_EDGES = [
    ("Internet", "Firewall", "10 Gbps WAN"),
    ("Firewall", "Core Switch", "10 Gbps Trunk"),
    ("Core Switch", "Faculty Switch", "1 Gbps (VLAN 10)"),
    ("Core Switch", "Lab Switch", "1 Gbps (VLAN 20)"),
    ("Core Switch", "Admin Switch", "1 Gbps (VLAN 30)"),
    ("Core Switch", "Wi-Fi AP", "1 Gbps (VLAN 40)"),
    ("Core Switch", "NMS Console", "1 Gbps (VLAN 99)"),
    ("Faculty Switch", "Faculty PCs", "Access Port"),
    ("Lab Switch", "Lab PCs", "Access Port"),
    ("Admin Switch", "Admin PCs", "Access Port"),
    ("Wi-Fi AP", "Student Devices", "802.11ax"),
]

TOPOLOGY_POSITIONS = {
    "Internet": (0.0, 3.2),
    "Firewall": (0.0, 2.2),
    "Core Switch": (0.0, 1.2),
    "Faculty Switch": (-2.4, 0.2),
    "Lab Switch": (-0.8, 0.2),
    "Admin Switch": (0.8, 0.2),
    "Wi-Fi AP": (2.4, 0.2),
    "NMS Console": (1.6, 1.2),
    "Faculty PCs": (-2.4, -0.9),
    "Lab PCs": (-0.8, -0.9),
    "Admin PCs": (0.8, -0.9),
    "Student Devices": (2.4, -0.9),
}


@dataclass
class ACLRule:
    """Ordered firewall/L3 ACL policy rule."""

    rule_id: str
    priority: int
    source: str
    destination: str
    service: str
    action: str  # "ALLOW" or "DENY"
    rationale: str
    enabled: bool = True


DEFAULT_ACL_RULES: List[ACLRule] = [
    ACLRule("ACL-100", 100, "Student Wi-Fi", "Any", "Internet", "ALLOW", "Student Wi-Fi may access the public Internet."),
    ACLRule("ACL-110", 110, "Student Wi-Fi", "Any", "Any", "DENY", "Isolate Student Wi-Fi from internal VLANs and management."),
    ACLRule("ACL-120", 120, "Network Management", "Any", "Network management interface", "ALLOW", "Dedicated management VLAN may administer devices."),
    ACLRule("ACL-130", 130, "Any", "Any", "Network management interface", "DENY", "Block non-management VLANs from SSH/SNMP management."),
    ACLRule("ACL-140", 140, "Same VLAN", "Same VLAN", "Internal department resource", "ALLOW", "Intra-VLAN communication permitted within subnet."),
    ACLRule("ACL-150", 150, "Faculty", "Computer Lab", "Internal department resource", "ALLOW", "Faculty may reach lab servers and machines."),
    ACLRule("ACL-160", 160, "Faculty", "Administration", "Internal department resource", "ALLOW", "Faculty may access academic admin services."),
    ACLRule("ACL-170", 170, "Administration", "Faculty", "Internal department resource", "ALLOW", "Administration may communicate with Faculty."),
    ACLRule("ACL-180", 180, "Administration", "Computer Lab", "Internal department resource", "ALLOW", "Administration may audit/manage Lab inventory."),
    ACLRule("ACL-190", 190, "Computer Lab", "Faculty", "Internal department resource", "ALLOW", "Lab hosts may submit coursework to Faculty servers."),
    ACLRule("ACL-200", 200, "Faculty", "Any", "Internet", "ALLOW", "Faculty outbound Internet access allowed."),
    ACLRule("ACL-210", 210, "Administration", "Any", "Internet", "ALLOW", "Administration outbound Internet access allowed."),
    ACLRule("ACL-220", 220, "Computer Lab", "Any", "Internet", "ALLOW", "Lab outbound Internet access allowed."),
    ACLRule("ACL-999", 999, "Any", "Any", "Any", "DENY", "Implicit deny-all least-privilege default."),
]


def inspect_cidr(cidr: str) -> Dict[str, object]:
    """Return detailed IPv4 CIDR breakdown including binary netmask and address range."""
    net = ipaddress.ip_network(cidr.strip(), strict=False)
    if net.version != 4:
        raise ValueError("Please provide an IPv4 CIDR network.")
    num_addrs = net.num_addresses
    if net.prefixlen < 31:
        usable = num_addrs - 2
        first_usable = str(ipaddress.IPv4Address(int(net.network_address) + 1))
        last_usable = str(ipaddress.IPv4Address(int(net.broadcast_address) - 1))
    else:
        usable = num_addrs
        first_usable = str(net.network_address)
        last_usable = str(net.broadcast_address)

    mask_int = int(net.netmask)
    binary_mask = ".".join(f"{(mask_int >> shift) & 0xFF:08b}" for shift in (24, 16, 8, 0))
    wildcard_int = (~mask_int) & 0xFFFFFFFF
    wildcard_mask = str(ipaddress.IPv4Address(wildcard_int))

    return {
        "cidr": str(net),
        "network_address": str(net.network_address),
        "broadcast_address": str(net.broadcast_address),
        "netmask": str(net.netmask),
        "wildcard_mask": wildcard_mask,
        "prefixlen": net.prefixlen,
        "total_addresses": num_addrs,
        "usable_hosts": usable,
        "first_usable": first_usable,
        "last_usable": last_usable,
        "binary_mask": binary_mask,
        "is_private": net.is_private,
    }


def compute_vlsm(base_cidr: str, requirements: List[Tuple[str, int]]) -> Tuple[List[Dict[str, object]], Optional[str]]:
    """Allocate non-overlapping VLSM subnets largest-host-requirement-first."""
    try:
        base_net = ipaddress.ip_network(base_cidr.strip(), strict=False)
        if base_net.version != 4:
            return [], "VLSM allocator supports IPv4 networks only."
    except ValueError:
        return [], "Invalid base IPv4 CIDR block."

    cleaned = [(name.strip() or f"Subnet-{idx+1}", int(hosts)) for idx, (name, hosts) in enumerate(requirements) if hosts > 0]
    cleaned.sort(key=lambda x: x[1], reverse=True)

    current_ip = int(base_net.network_address)
    end_ip = int(base_net.broadcast_address)
    allocations: List[Dict[str, object]] = []

    for name, needed_hosts in cleaned:
        # Need at least needed_hosts + 2 addresses (network + broadcast)
        host_bits = max(2, math.ceil(math.log2(needed_hosts + 2)))
        prefix = 32 - host_bits
        block_size = 2 ** host_bits

        # Align current_ip to block_size boundary
        if current_ip % block_size != 0:
            current_ip = ((current_ip // block_size) + 1) * block_size

        if current_ip + block_size - 1 > end_ip:
            return allocations, f"Base block {base_net} exhausted before allocating '{name}' ({needed_hosts} hosts)."

        subnet = ipaddress.ip_network((ipaddress.IPv4Address(current_ip), prefix))
        usable = subnet.num_addresses - 2
        allocations.append(
            {
                "Department / Zone": name,
                "Hosts Needed": needed_hosts,
                "Allocated Subnet": str(subnet),
                "Mask": str(subnet.netmask),
                "Usable Capacity": usable,
                "Gateway (.1)": str(ipaddress.IPv4Address(int(subnet.network_address) + 1)),
                "Broadcast": str(subnet.broadcast_address),
                "Utilization (%)": round((needed_hosts / usable) * 100, 1),
            }
        )
        current_ip += block_size

    return allocations, None


def evaluate_packet(
    source_dept: str,
    dest_dept: str,
    service: str,
    protocol: str = "TCP/443 (HTTPS)",
    rules: Optional[List[ACLRule]] = None,
    vlan_rows: Optional[List[Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Evaluate packet against ordered ACL rules and return hop-by-hop path trace."""
    rules = sorted((r for r in (rules or DEFAULT_ACL_RULES) if r.enabled), key=lambda r: r.priority)
    vlan_map = {row["Department"]: row for row in (vlan_rows or DEFAULT_VLANS)}

    matched_rule: Optional[ACLRule] = None
    for rule in rules:
        src_match = (
            rule.source == "Any"
            or rule.source == source_dept
            or (rule.source == "Same VLAN" and source_dept == dest_dept)
        )
        dst_match = (
            rule.destination == "Any"
            or rule.destination == dest_dept
            or (rule.destination == "Same VLAN" and source_dept == dest_dept)
        )
        svc_match = rule.service == "Any" or rule.service == service
        if src_match and dst_match and svc_match:
            matched_rule = rule
            break

    if matched_rule is None:
        matched_rule = ACLRule("ACL-DEFAULT", 999, "Any", "Any", "Any", "DENY", "No rule matched; implicit deny.")

    allowed = matched_rule.action == "ALLOW"

    src_row = vlan_map[source_dept]
    dst_row = vlan_map[dest_dept]

    # Build conceptual hop path
    src_end = str(src_row["Endpoint"])
    src_sw = str(src_row["Switch / AP"])
    hops = [src_end]
    if src_sw != "Core Switch":
        hops.append(src_sw)
    hops.append("Core Switch")

    if service == "Internet":
        hops.append("Firewall")
        if allowed:
            hops.append("Internet")
        drop_node = None if allowed else "Firewall"
    elif service == "Network management interface":
        if source_dept != "Network Management":
            hops.append("Firewall")
            drop_node = None if allowed else "Firewall"
        else:
            drop_node = None if allowed else "Core Switch"
        if allowed:
            hops.append("NMS Console")
    else:
        if source_dept == dest_dept:
            hops = [src_end, src_sw] if src_sw != "Core Switch" else [src_end, "Core Switch"]
            drop_node = None
        else:
            hops.append("Firewall")
            if allowed:
                dst_sw = str(dst_row["Switch / AP"])
                if dst_sw != "Core Switch":
                    hops.append(dst_sw)
                hops.append(str(dst_row["Endpoint"]))
                drop_node = None
            else:
                drop_node = "Firewall"

    trace_steps = [
        f"1. **L2/L3 Encapsulation**: {src_end} (`{src_row['Subnet']}`, VLAN {src_row['VLAN ID']}) builds {protocol} packet.",
        f"2. **Default Gateway**: Off-subnet or policy-inspected frame tagged 802.1Q VLAN {src_row['VLAN ID']} reaches `{src_row['Gateway']}` on Core Switch.",
        f"3. **Firewall / ACL Inspection**: Evaluated against ordered policy table — matched **{matched_rule.rule_id}** (`{matched_rule.action}`: {matched_rule.rationale}).",
        (
            f"4. **Forwarding Decision**: Packet permitted and routed along `{' -> '.join(hops)}`."
            if allowed
            else f"4. **Drop Decision**: Packet dropped at **{drop_node}**; destination `{dest_dept}` ({service}) is unreachable under policy."
        ),
    ]

    return {
        "allowed": allowed,
        "matched_rule": matched_rule,
        "hops": hops,
        "drop_node": drop_node,
        "source_subnet": src_row["Subnet"],
        "dest_subnet": dst_row["Subnet"],
        "trace_steps": trace_steps,
    }


def compute_link_delays(
    packet_bytes: int,
    bandwidth_mbps: float,
    distance_km: float,
    propagation_speed_km_s: float = 200_000.0,
) -> Dict[str, float]:
    """Compute transmission and propagation delay (educational single-hop model)."""
    transmission_ms = ((packet_bytes * 8) / (bandwidth_mbps * 1_000_000)) * 1000.0
    propagation_ms = (distance_km / propagation_speed_km_s) * 1000.0
    total_one_way_ms = transmission_ms + propagation_ms
    return {
        "transmission_ms": round(transmission_ms, 5),
        "propagation_ms": round(propagation_ms, 5),
        "one_way_ms": round(total_one_way_ms, 5),
        "rtt_ms": round(2 * total_one_way_ms, 5),
    }


PROTOCOL_FLOWS = {
    "TCP 3-Way Handshake": [
        {"Step": 1, "Direction": "Client → Server", "Message": "SYN (seq=100)", "Purpose": "Client initiates connection and advertises initial sequence number."},
        {"Step": 2, "Direction": "Server → Client", "Message": "SYN-ACK (seq=300, ack=101)", "Purpose": "Server acknowledges client SYN and sends its own sequence number."},
        {"Step": 3, "Direction": "Client → Server", "Message": "ACK (seq=101, ack=301)", "Purpose": "Client acknowledges server SYN; full-duplex session is ESTABLISHED."},
    ],
    "DHCP DORA": [
        {"Step": 1, "Direction": "Client → Broadcast", "Message": "DHCP DISCOVER", "Purpose": "Host without an IP broadcasts to locate available DHCP servers."},
        {"Step": 2, "Direction": "Server → Client", "Message": "DHCP OFFER", "Purpose": "Server proposes an available IPv4 lease, mask, gateway, and DNS."},
        {"Step": 3, "Direction": "Client → Broadcast", "Message": "DHCP REQUEST", "Purpose": "Client formally requests the offered IP lease."},
        {"Step": 4, "Direction": "Server → Client", "Message": "DHCP ACK", "Purpose": "Server confirms lease assignment and timer; client configures NIC."},
    ],
    "ARP Resolution": [
        {"Step": 1, "Direction": "Host → Broadcast (FF:FF:FF:FF:FF:FF)", "Message": "ARP Request: Who has 192.168.10.1?", "Purpose": "Sender needs gateway MAC address to build Ethernet frame."},
        {"Step": 2, "Direction": "Gateway → Host (Unicast)", "Message": "ARP Reply: 192.168.10.1 is at 00:1A:2B:3C:4D:01", "Purpose": "Gateway responds with its L2 MAC; sender caches it in ARP table."},
    ],
}
