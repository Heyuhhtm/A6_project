# Project 1 — Algorithm Visualizer and Performance Analyzer

**Course alignment:** Stanford Online / Coursera — *Divide and Conquer, Sorting and Searching, and Randomized Algorithms*.

## Features
- **6 Sorting Algorithms:** Merge Sort, Quick Sort (Last, First, Median-of-Three, and Random pivot strategies), Heap Sort, Insertion Sort, Selection Sort, and Bubble Sort.
- **3 Searching Algorithms:** Linear Search, Binary Search, and Jump Search.
- **Interactive Step Scrubber:** Color-coded bar visualization (`Unprocessed`, `Active Range`, `Pivot/Midpoint`, `Sorted/Found`), live comparison/write counters, and complete step trace table.
- **Empirical Benchmark:** Head-to-head runtime and operation-count plots across input distributions (`Random`, `Nearly Sorted`, `Reverse Sorted`, `Many Duplicates`).
- **Graph Lab:** Interactive BFS, DFS, and Dijkstra shortest-path traversal with NetworkX path highlighting.
- **Complexity & Recurrence Reference:** Big-O bounds, stability, space complexity, and divide-and-conquer recurrences.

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
Educational visualizer and operation counter; browser/Python wall-clock timings depend on machine load and interpreter overhead.
