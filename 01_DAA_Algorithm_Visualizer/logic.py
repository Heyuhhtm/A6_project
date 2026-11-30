"""Pure algorithm, benchmarking, and graph traversal logic for Project 1 (DAA)."""

from __future__ import annotations

import random
import time
import heapq
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class StepFrame:
    """Single recorded visualization state for sorting or searching."""

    array: List[int]
    description: str
    active_indices: Tuple[int, ...] = ()
    sorted_indices: Tuple[int, ...] = ()
    pivot_index: Optional[int] = None
    comparisons: int = 0
    writes: int = 0


@dataclass
class AlgorithmResult:
    """Result container for sorting or searching executions."""

    output: List[int] | int
    steps: List[StepFrame] = field(default_factory=list)
    comparisons: int = 0
    writes: int = 0
    elapsed_ms: float = 0.0
    extra_array: Optional[List[int]] = None


ALGORITHM_COMPLEXITY = [
    {
        "Algorithm": "Merge Sort",
        "Category": "Sorting",
        "Best": "O(n log n)",
        "Average": "O(n log n)",
        "Worst": "O(n log n)",
        "Auxiliary Space": "O(n)",
        "Stable": "Yes",
        "In-Place": "No",
        "Recurrence / Technique": "Divide & Conquer: T(n) = 2T(n/2) + O(n)",
    },
    {
        "Algorithm": "Quick Sort",
        "Category": "Sorting",
        "Best": "O(n log n)",
        "Average": "O(n log n)",
        "Worst": "O(n²)",
        "Auxiliary Space": "O(log n) stack",
        "Stable": "No",
        "In-Place": "Yes",
        "Recurrence / Technique": "Divide & Conquer: T(n) = T(k) + T(n-k-1) + O(n)",
    },
    {
        "Algorithm": "Heap Sort",
        "Category": "Sorting",
        "Best": "O(n log n)",
        "Average": "O(n log n)",
        "Worst": "O(n log n)",
        "Auxiliary Space": "O(1)",
        "Stable": "No",
        "In-Place": "Yes",
        "Recurrence / Technique": "Binary Max-Heap extraction",
    },
    {
        "Algorithm": "Insertion Sort",
        "Category": "Sorting",
        "Best": "O(n)",
        "Average": "O(n²)",
        "Worst": "O(n²)",
        "Auxiliary Space": "O(1)",
        "Stable": "Yes",
        "In-Place": "Yes",
        "Recurrence / Technique": "Incremental sorted prefix",
    },
    {
        "Algorithm": "Selection Sort",
        "Category": "Sorting",
        "Best": "O(n²)",
        "Average": "O(n²)",
        "Worst": "O(n²)",
        "Auxiliary Space": "O(1)",
        "Stable": "No",
        "In-Place": "Yes",
        "Recurrence / Technique": "Repeated minimum selection",
    },
    {
        "Algorithm": "Bubble Sort",
        "Category": "Sorting",
        "Best": "O(n)",
        "Average": "O(n²)",
        "Worst": "O(n²)",
        "Auxiliary Space": "O(1)",
        "Stable": "Yes",
        "In-Place": "Yes",
        "Recurrence / Technique": "Adjacent swap with early exit",
    },
    {
        "Algorithm": "Linear Search",
        "Category": "Searching",
        "Best": "O(1)",
        "Average": "O(n)",
        "Worst": "O(n)",
        "Auxiliary Space": "O(1)",
        "Stable": "N/A",
        "In-Place": "Yes",
        "Recurrence / Technique": "Sequential scan",
    },
    {
        "Algorithm": "Binary Search",
        "Category": "Searching",
        "Best": "O(1)",
        "Average": "O(log n)",
        "Worst": "O(log n)",
        "Auxiliary Space": "O(1) iterative",
        "Stable": "N/A",
        "In-Place": "Yes",
        "Recurrence / Technique": "Decrease & Conquer: T(n) = T(n/2) + O(1)",
    },
    {
        "Algorithm": "Jump Search",
        "Category": "Searching",
        "Best": "O(1)",
        "Average": "O(√n)",
        "Worst": "O(√n)",
        "Auxiliary Space": "O(1)",
        "Stable": "N/A",
        "In-Place": "Yes",
        "Recurrence / Technique": "Block jump √n + linear scan",
    },
]


def parse_values(text: str, max_items: int = 60) -> Tuple[Optional[List[int]], Optional[str]]:
    """Parse comma-separated integers with bounds validation."""
    try:
        tokens = [x.strip() for x in text.split(",") if x.strip()]
        if not tokens:
            return None, "Please enter at least one integer."
        values = [int(x) for x in tokens]
        if len(values) > max_items:
            return None, f"Use at most {max_items} values for readable step visualization."
        return values, None
    except ValueError:
        return None, "All entries must be valid integers separated by commas."


def generate_preset_array(preset: str, size: int, seed: int = 42) -> List[int]:
    """Generate deterministic arrays for standard DAA test scenarios."""
    rng = random.Random(seed)
    if preset == "Random":
        return [rng.randint(5, 99) for _ in range(size)]
    if preset == "Nearly Sorted":
        arr = sorted(rng.randint(5, 99) for _ in range(size))
        swaps = max(1, size // 6)
        for _ in range(swaps):
            i, j = rng.randrange(size), rng.randrange(size)
            arr[i], arr[j] = arr[j], arr[i]
        return arr
    if preset == "Reverse Sorted (Worst Case)":
        return sorted((rng.randint(5, 99) for _ in range(size)), reverse=True)
    if preset == "Many Duplicates":
        pool = [10, 25, 40, 55, 70]
        return [rng.choice(pool) for _ in range(size)]
    return [38, 27, 43, 3, 9, 82, 10]


def merge_sort_steps(values: List[int]) -> AlgorithmResult:
    """Merge Sort with step frames and operation counters."""
    t0 = time.perf_counter()
    a = values[:]
    steps: List[StepFrame] = [StepFrame(a[:], "Initial array")]
    comps = 0
    writes = 0

    def _merge_sort(lo: int, hi: int) -> None:
        nonlocal comps, writes
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        _merge_sort(lo, mid)
        _merge_sort(mid, hi)
        left, right = a[lo:mid], a[mid:hi]
        i = j = 0
        merged: List[int] = []
        while i < len(left) and j < len(right):
            comps += 1
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
            writes += 1
        while i < len(left):
            merged.append(left[i])
            i += 1
            writes += 1
        while j < len(right):
            merged.append(right[j])
            j += 1
            writes += 1
        a[lo:hi] = merged
        steps.append(
            StepFrame(
                a[:],
                f"Merged subarrays [{lo}..{mid - 1}] and [{mid}..{hi - 1}]",
                active_indices=tuple(range(lo, hi)),
                sorted_indices=tuple(range(lo, hi)) if (hi - lo == len(a)) else (),
                comparisons=comps,
                writes=writes,
            )
        )

    _merge_sort(0, len(a))
    steps.append(
        StepFrame(
            a[:],
            "Array is completely sorted",
            sorted_indices=tuple(range(len(a))),
            comparisons=comps,
            writes=writes,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(a, steps, comps, writes, elapsed_ms)


def quick_sort_steps(values: List[int], pivot_strategy: str = "Last Element") -> AlgorithmResult:
    """Quick Sort supporting Last, First, Median-of-Three, or Random pivot selection."""
    t0 = time.perf_counter()
    a = values[:]
    rng = random.Random(42)
    steps: List[StepFrame] = [StepFrame(a[:], f"Initial array (pivot strategy: {pivot_strategy})")]
    comps = 0
    writes = 0
    fixed: set[int] = set()

    def _choose_pivot(lo: int, hi: int) -> int:
        if pivot_strategy == "First Element":
            return lo
        if pivot_strategy == "Random":
            return rng.randint(lo, hi)
        if pivot_strategy == "Median-of-Three" and hi - lo >= 2:
            mid = (lo + hi) // 2
            trio = sorted([(a[lo], lo), (a[mid], mid), (a[hi], hi)], key=lambda x: x[0])
            return trio[1][1]
        return hi

    def _quick(lo: int, hi: int) -> None:
        nonlocal comps, writes
        if lo > hi:
            return
        if lo == hi:
            fixed.add(lo)
            return
        p_idx = _choose_pivot(lo, hi)
        if p_idx != hi:
            a[p_idx], a[hi] = a[hi], a[p_idx]
            writes += 2
        pivot = a[hi]
        i = lo
        for j in range(lo, hi):
            comps += 1
            if a[j] <= pivot:
                if i != j:
                    a[i], a[j] = a[j], a[i]
                    writes += 2
                i += 1
        a[i], a[hi] = a[hi], a[i]
        writes += 2
        fixed.add(i)
        steps.append(
            StepFrame(
                a[:],
                f"Placed pivot {pivot} at index {i} for range [{lo}..{hi}]",
                active_indices=tuple(range(lo, hi + 1)),
                sorted_indices=tuple(sorted(fixed)),
                pivot_index=i,
                comparisons=comps,
                writes=writes,
            )
        )
        _quick(lo, i - 1)
        _quick(i + 1, hi)

    _quick(0, len(a) - 1)
    steps.append(
        StepFrame(
            a[:],
            "Array is completely sorted",
            sorted_indices=tuple(range(len(a))),
            comparisons=comps,
            writes=writes,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(a, steps, comps, writes, elapsed_ms)


def heap_sort_steps(values: List[int]) -> AlgorithmResult:
    """Heap Sort with max-heap build and extraction trace."""
    t0 = time.perf_counter()
    a = values[:]
    n = len(a)
    steps: List[StepFrame] = [StepFrame(a[:], "Initial array")]
    comps = 0
    writes = 0
    sorted_idx: List[int] = []

    def _heapify(size: int, root: int) -> None:
        nonlocal comps, writes
        largest = root
        left = 2 * root + 1
        right = 2 * root + 2
        if left < size:
            comps += 1
            if a[left] > a[largest]:
                largest = left
        if right < size:
            comps += 1
            if a[right] > a[largest]:
                largest = right
        if largest != root:
            a[root], a[largest] = a[largest], a[root]
            writes += 2
            _heapify(size, largest)

    for i in range(n // 2 - 1, -1, -1):
        _heapify(n, i)
    if n > 1:
        steps.append(StepFrame(a[:], "Built initial max-heap", active_indices=(0,), comparisons=comps, writes=writes))

    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        writes += 2
        sorted_idx.append(end)
        _heapify(end, 0)
        steps.append(
            StepFrame(
                a[:],
                f"Extracted max {a[end]} to index {end} and restored heap",
                active_indices=(0, end),
                sorted_indices=tuple(sorted_idx),
                comparisons=comps,
                writes=writes,
            )
        )

    steps.append(
        StepFrame(
            a[:],
            "Array is completely sorted",
            sorted_indices=tuple(range(n)),
            comparisons=comps,
            writes=writes,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(a, steps, comps, writes, elapsed_ms)


def insertion_sort_steps(values: List[int]) -> AlgorithmResult:
    """Insertion Sort with prefix-maintenance trace."""
    t0 = time.perf_counter()
    a = values[:]
    steps: List[StepFrame] = [StepFrame(a[:], "Initial array", sorted_indices=(0,) if a else ())]
    comps = 0
    writes = 0
    for i in range(1, len(a)):
        keyv = a[i]
        j = i - 1
        while j >= 0:
            comps += 1
            if a[j] > keyv:
                a[j + 1] = a[j]
                writes += 1
                j -= 1
            else:
                break
        a[j + 1] = keyv
        writes += 1
        steps.append(
            StepFrame(
                a[:],
                f"Inserted {keyv} at index {j + 1}",
                active_indices=(j + 1, i),
                sorted_indices=tuple(range(i + 1)),
                comparisons=comps,
                writes=writes,
            )
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(a, steps, comps, writes, elapsed_ms)


def selection_sort_steps(values: List[int]) -> AlgorithmResult:
    """Selection Sort selecting the minimum element at each pass."""
    t0 = time.perf_counter()
    a = values[:]
    n = len(a)
    steps: List[StepFrame] = [StepFrame(a[:], "Initial array")]
    comps = 0
    writes = 0
    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            comps += 1
            if a[j] < a[min_idx]:
                min_idx = j
        if min_idx != i:
            a[i], a[min_idx] = a[min_idx], a[i]
            writes += 2
        steps.append(
            StepFrame(
                a[:],
                f"Selected minimum {a[i]} into position {i}",
                active_indices=(i, min_idx),
                sorted_indices=tuple(range(i + 1)),
                comparisons=comps,
                writes=writes,
            )
        )
    steps.append(
        StepFrame(
            a[:],
            "Array is completely sorted",
            sorted_indices=tuple(range(n)),
            comparisons=comps,
            writes=writes,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(a, steps, comps, writes, elapsed_ms)


def bubble_sort_steps(values: List[int]) -> AlgorithmResult:
    """Optimized Bubble Sort with early termination."""
    t0 = time.perf_counter()
    a = values[:]
    n = len(a)
    steps: List[StepFrame] = [StepFrame(a[:], "Initial array")]
    comps = 0
    writes = 0
    for i in range(n - 1):
        swapped = False
        for j in range(0, n - 1 - i):
            comps += 1
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
                writes += 2
                swapped = True
        steps.append(
            StepFrame(
                a[:],
                f"Pass {i + 1}: bubbled {a[n - 1 - i]} to index {n - 1 - i}",
                active_indices=(n - 1 - i,),
                sorted_indices=tuple(range(n - 1 - i, n)),
                comparisons=comps,
                writes=writes,
            )
        )
        if not swapped:
            break
    steps.append(
        StepFrame(
            a[:],
            "Array is completely sorted",
            sorted_indices=tuple(range(n)),
            comparisons=comps,
            writes=writes,
        )
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AlgorithmResult(a, steps, comps, writes, elapsed_ms)


SORT_ALGORITHMS: Dict[str, Callable[[List[int]], AlgorithmResult]] = {
    "Merge Sort": merge_sort_steps,
    "Quick Sort": quick_sort_steps,
    "Heap Sort": heap_sort_steps,
    "Insertion Sort": insertion_sort_steps,
    "Selection Sort": selection_sort_steps,
    "Bubble Sort": bubble_sort_steps,
}


def linear_search(values: List[int], target: int) -> AlgorithmResult:
    """Sequential scan search preserving input order."""
    t0 = time.perf_counter()
    steps: List[StepFrame] = []
    comps = 0
    for i, val in enumerate(values):
        comps += 1
        found = val == target
        steps.append(
            StepFrame(
                values[:],
                f"Checking index {i}: value {val} {'== target!' if found else '!= target'}",
                active_indices=(i,),
                sorted_indices=(i,) if found else (),
                comparisons=comps,
            )
        )
        if found:
            return AlgorithmResult(i, steps, comps, 0, (time.perf_counter() - t0) * 1000.0, values[:])
    return AlgorithmResult(-1, steps, comps, 0, (time.perf_counter() - t0) * 1000.0, values[:])


def binary_search(values: List[int], target: int) -> AlgorithmResult:
    """Iterative Binary Search on sorted copy of input."""
    t0 = time.perf_counter()
    arr = sorted(values)
    lo, hi = 0, len(arr) - 1
    steps: List[StepFrame] = []
    comps = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        comps += 1
        found = arr[mid] == target
        steps.append(
            StepFrame(
                arr[:],
                f"Range [{lo}..{hi}] -> mid {mid} (value {arr[mid]})",
                active_indices=tuple(range(lo, hi + 1)),
                pivot_index=mid,
                sorted_indices=(mid,) if found else (),
                comparisons=comps,
            )
        )
        if found:
            return AlgorithmResult(mid, steps, comps, 0, (time.perf_counter() - t0) * 1000.0, arr)
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return AlgorithmResult(-1, steps, comps, 0, (time.perf_counter() - t0) * 1000.0, arr)


def jump_search(values: List[int], target: int) -> AlgorithmResult:
    """Jump Search in blocks of floor(sqrt(n)) on sorted input."""
    t0 = time.perf_counter()
    arr = sorted(values)
    n = len(arr)
    if n == 0:
        return AlgorithmResult(-1, [], 0, 0, 0.0, arr)
    step_size = max(1, int(n ** 0.5))
    prev = 0
    curr = 0
    steps: List[StepFrame] = []
    comps = 0

    while curr < n and arr[min(curr, n - 1)] < target:
        comps += 1
        steps.append(
            StepFrame(
                arr[:],
                f"Jumping to index {curr} (value {arr[curr]} < {target})",
                active_indices=(curr,),
                comparisons=comps,
            )
        )
        prev = curr
        curr += step_size

    end = min(curr + 1, n)
    for idx in range(prev, end):
        comps += 1
        found = arr[idx] == target
        steps.append(
            StepFrame(
                arr[:],
                f"Linear scan in block [{prev}..{end - 1}] at index {idx} (value {arr[idx]})",
                active_indices=(idx,),
                sorted_indices=(idx,) if found else (),
                comparisons=comps,
            )
        )
        if found:
            return AlgorithmResult(idx, steps, comps, 0, (time.perf_counter() - t0) * 1000.0, arr)
    return AlgorithmResult(-1, steps, comps, 0, (time.perf_counter() - t0) * 1000.0, arr)


SEARCH_ALGORITHMS = {
    "Linear Search": linear_search,
    "Binary Search": binary_search,
    "Jump Search": jump_search,
}


def benchmark_sorts(
    algorithms: List[str],
    sizes: List[int],
    distribution: str = "Random",
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Run empirical comparison across input sizes without building verbose UI frames."""
    rows: List[Dict[str, object]] = []
    for n in sizes:
        base = generate_preset_array(distribution, n, seed=seed + n)
        for name in algorithms:
            fn = SORT_ALGORITHMS[name]
            res = fn(base)
            rows.append(
                {
                    "Algorithm": name,
                    "n": n,
                    "Time (ms)": round(res.elapsed_ms, 3),
                    "Comparisons": res.comparisons,
                    "Writes / Swaps": res.writes,
                    "Total Ops": res.comparisons + res.writes,
                }
            )
    return rows


SAMPLE_GRAPHS: Dict[str, Dict[str, object]] = {
    "Campus Network Backbone": {
        "nodes": ["Main Gate", "Admin", "Library", "CSE Block", "Lab Complex", "Hostel"],
        "edges": [
            ("Main Gate", "Admin", 4),
            ("Main Gate", "Library", 2),
            ("Admin", "CSE Block", 5),
            ("Library", "Admin", 1),
            ("Library", "Lab Complex", 8),
            ("CSE Block", "Lab Complex", 2),
            ("CSE Block", "Hostel", 6),
            ("Lab Complex", "Hostel", 3),
        ],
    },
    "City Delivery Grid": {
        "nodes": ["Hub", "North", "East", "South", "West", "Airport"],
        "edges": [
            ("Hub", "North", 3),
            ("Hub", "West", 4),
            ("North", "East", 6),
            ("West", "South", 2),
            ("South", "East", 3),
            ("East", "Airport", 5),
            ("South", "Airport", 9),
        ],
    },
}


def run_graph_algorithm(
    edges: List[Tuple[str, str, int]],
    start: str,
    target: str,
    algo: str = "Dijkstra",
) -> Dict[str, object]:
    """Execute BFS, DFS, or Dijkstra on an undirected weighted graph."""
    adj: Dict[str, List[Tuple[str, int]]] = {}
    for u, v, w in edges:
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, w))
    for k in adj:
        adj[k].sort(key=lambda x: x[0])

    trace: List[str] = []
    if algo == "BFS":
        from collections import deque

        q = deque([start])
        visited = {start}
        parent: Dict[str, Optional[str]] = {start: None}
        order: List[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            trace.append(f"Visit {u} (queue frontier: {list(q)})")
            if u == target:
                break
            for v, _ in adj.get(u, []):
                if v not in visited:
                    visited.add(v)
                    parent[v] = u
                    q.append(v)
        path = _reconstruct_path(parent, start, target)
        return {"order": order, "path": path, "cost": max(0, len(path) - 1) if path else None, "trace": trace, "distances": {}}

    if algo == "DFS":
        stack = [start]
        visited: set[str] = set()
        parent = {start: None}
        order = []
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            order.append(u)
            trace.append(f"Explore {u} (stack: {stack[:]})")
            if u == target:
                break
            for v, _ in reversed(adj.get(u, [])):
                if v not in visited:
                    if v not in parent:
                        parent[v] = u
                    stack.append(v)
        path = _reconstruct_path(parent, start, target)
        return {"order": order, "path": path, "cost": max(0, len(path) - 1) if path else None, "trace": trace, "distances": {}}

    # Dijkstra
    dist: Dict[str, float] = {node: float("inf") for node in adj}
    dist[start] = 0.0
    parent = {start: None}
    pq: List[Tuple[float, str]] = [(0.0, start)]
    visited = set()
    order = []
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        order.append(u)
        trace.append(f"Settled {u} at distance {int(d)}")
        for v, w in adj.get(u, []):
            if d + w < dist[v]:
                dist[v] = d + w
                parent[v] = u
                heapq.heappush(pq, (dist[v], v))
                trace.append(f"  Relaxed edge ({u} -> {v}, w={w}): new dist[{v}] = {int(dist[v])}")
    path = _reconstruct_path(parent, start, target)
    cost = None if dist.get(target, float("inf")) == float("inf") else int(dist[target])
    return {"order": order, "path": path, "cost": cost, "trace": trace, "distances": dist}


def _reconstruct_path(parent: Dict[str, Optional[str]], start: str, target: str) -> List[str]:
    if target not in parent:
        return []
    path: List[str] = []
    cur: Optional[str] = target
    while cur is not None:
        path.append(cur)
        if cur == start:
            break
        cur = parent.get(cur)
    path.reverse()
    return path if path and path[0] == start else []
