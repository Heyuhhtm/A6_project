# Project 1 — Algorithm Visualizer and Performance Analyzer

**Course alignment:** Stanford Online / Coursera — *Divide and Conquer, Sorting and Searching, and Randomized Algorithms*.

## Problem
Students often understand algorithm definitions but find it difficult to visualize how data changes during execution. This application shows sorting and searching states.

## Features
- Merge Sort, Quick Sort and Insertion Sort.
- Linear Search and Binary Search.
- Step-by-step state display.
- Input validation and complexity reference.
- Before/after visualization.

## Run
```bash
pip install -r ../requirements.txt
streamlit run app.py
```

## Test cases
| Test | Input | Expected |
|---|---|---|
| DAA-01 | `5, 1, 4, 2` with Merge Sort | `1, 2, 4, 5` |
| DAA-02 | `9, 8, 7` with Quick Sort | `7, 8, 9` |
| DAA-03 | `2, 2, 1` with Insertion Sort | `1, 2, 2` |
| DAA-04 | `3, 8, 5`, search 8 | Found |
| DAA-05 | `3, 8, 5`, search 10 | Not found |

## Limitation
This is an educational visualizer, not a formal benchmarking suite. The Quick Sort implementation uses the last element as pivot and therefore demonstrates the quadratic worst case on some inputs.
