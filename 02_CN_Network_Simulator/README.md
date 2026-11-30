# Project 2 — Department Network Design and Simulation

**Course alignment:** Google / Coursera — *The Bits and Bytes of Computer Networking*.

## Problem
A department needs organized connectivity for faculty, labs, administration and student Wi-Fi. A flat network can be harder to manage and secure.

## Proposed design
A hierarchical star topology connects access switches and a wireless access point to a core switch and firewall. Five illustrative VLANs separate user groups.

## Features
- Interactive topology visualization.
- VLAN and IPv4 subnet plan.
- CIDR subnet calculator.
- Simulated packet path and example access-control policy.
- Allowed/blocked decision display.

## Run
```bash
pip install -r ../requirements.txt
streamlit run app.py
```

## Demonstration
1. Inspect the five VLANs and their private subnets.
2. Calculate `192.168.20.0/24`; explain network, broadcast and usable host addresses.
3. Simulate Student Wi-Fi to Internet (allowed).
4. Simulate Student Wi-Fi to Network Management (blocked).
5. Explain why segmentation and least privilege matter.

## Test cases
| Test | Source | Destination / Service | Expected |
|---|---|---|---|
| CN-01 | Student Wi-Fi | Internet | Allowed |
| CN-02 | Student Wi-Fi | Network management | Blocked |
| CN-03 | Faculty | Computer Lab | Allowed |
| CN-04 | Computer Lab | Administration | Blocked |
| CN-05 | Administration | Faculty | Allowed |

## Limitation
The tool models logical network behaviour. It does not send real packets, configure switches, enforce real firewall rules or represent VGU's actual network.
