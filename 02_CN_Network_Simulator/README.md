# Project 2 — Department Network Design and Simulation

**Course alignment:** Google / Coursera — *The Bits and Bytes of Computer Networking*.

## Features
- **Hierarchical Campus Topology:** Layered Core/Access/Wireless diagram with 5 segmented VLANs (`Faculty`, `Computer Lab`, `Administration`, `Student Wi-Fi`, `Network Management`).
- **IPv4 CIDR Inspector:** Network, broadcast, wildcard mask, binary netmask, usable host range, and RFC 1918 scope check.
- **VLSM Subnet Allocator:** Automated largest-first non-overlapping subnetting from a base CIDR block with utilization percentages.
- **Stateful Packet Tracer & Editable ACL Engine:** Ordered priority firewall ACL table with hop-by-hop encapsulation trace and green/red path highlighting on the topology graph.
- **Protocol & Delay Lab:** Step-by-step walkthroughs for TCP 3-Way Handshake, DHCP DORA, and ARP Resolution plus transmission/propagation RTT modeling.

## Run
```bash
pip install -r ../requirements.txt
streamlit run app.py
```

## Test cases
| Test | Source | Destination / Service | Expected |
|---|---|---|---|
| CN-01 | Student Wi-Fi | Internet | Allowed |
| CN-02 | Student Wi-Fi | Network management | Blocked |
| CN-03 | Faculty | Computer Lab | Allowed |
| CN-04 | Computer Lab | Administration | Blocked |
| CN-05 | Administration | Faculty | Allowed |

## Limitation
Models logical network behaviour only. It does not send real packets, configure switches, enforce real firewall rules, or represent VGU's actual network.
