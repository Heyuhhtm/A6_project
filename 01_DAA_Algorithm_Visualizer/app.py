import streamlit as st
import random
import time
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="DAA Algorithm Visualizer", page_icon="📊", layout="wide")
st.title("📊 Algorithm Visualizer and Performance Analyzer")
st.caption("A6 Project | Design and Analysis of Algorithms | Uttam Kumar Gupta | 24TEC2CS")

st.markdown("""
Explore sorting and searching algorithms, inspect their steps, and compare theoretical
complexities. This teaching tool visualizes algorithm behaviour; timing measurements in
a browser session are illustrative and depend on the machine and input size.
""")

with st.sidebar:
    st.header("Input")
    mode = st.radio("Operation", ["Sorting", "Searching"])
    algorithm = st.selectbox(
        "Algorithm",
        ["Merge Sort", "Quick Sort", "Insertion Sort"] if mode == "Sorting"
        else ["Linear Search", "Binary Search"]
    )
    raw = st.text_input("Comma-separated integers", "38, 27, 43, 3, 9, 82, 10")
    key = st.number_input("Search key", value=43, step=1) if mode == "Searching" else None
    run = st.button("Run algorithm", type="primary", use_container_width=True)

def parse_values(text):
    try:
        values = [int(x.strip()) for x in text.split(",") if x.strip()]
        if not values:
            raise ValueError
        if len(values) > 60:
            raise ValueError("Use at most 60 values for readable step visualization.")
        return values, None
    except Exception as exc:
        return None, str(exc)

def merge_sort_steps(a):
    a = a[:]
    steps = []
    def merge_sort(lo, hi):
        if hi - lo <= 1:
            return
        mid = (lo + hi) // 2
        merge_sort(lo, mid)
        merge_sort(mid, hi)
        left, right = a[lo:mid], a[mid:hi]
        i = j = 0
        merged = []
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i]); i += 1
            else:
                merged.append(right[j]); j += 1
        merged.extend(left[i:]); merged.extend(right[j:])
        a[lo:hi] = merged
        steps.append((a[:], f"Merged positions {lo} to {hi-1}"))
    merge_sort(0, len(a))
    return a, steps

def quick_sort_steps(values):
    a = values[:]
    steps = []
    def quick(lo, hi):
        if lo >= hi:
            return
        pivot = a[hi]
        i = lo
        for j in range(lo, hi):
            if a[j] <= pivot:
                a[i], a[j] = a[j], a[i]
                i += 1
        a[i], a[hi] = a[hi], a[i]
        steps.append((a[:], f"Placed pivot {pivot} at index {i}"))
        quick(lo, i - 1)
        quick(i + 1, hi)
    quick(0, len(a)-1)
    return a, steps

def insertion_sort_steps(values):
    a = values[:]
    steps = []
    for i in range(1, len(a)):
        keyv = a[i]
        j = i - 1
        while j >= 0 and a[j] > keyv:
            a[j+1] = a[j]
            j -= 1
        a[j+1] = keyv
        steps.append((a[:], f"Inserted {keyv} into sorted prefix"))
    return a, steps

def linear_search(a, target):
    steps=[]
    for i, value in enumerate(a):
        steps.append((a[:], f"Checking index {i}: {value}"))
        if value == target:
            return i, steps
    return -1, steps

def binary_search(a, target):
    arr=sorted(a)
    lo, hi=0,len(arr)-1
    steps=[]
    while lo <= hi:
        mid=(lo+hi)//2
        steps.append((arr[:], f"Checking middle index {mid}: {arr[mid]}"))
        if arr[mid] == target:
            return mid, steps, arr
        if arr[mid] < target: lo=mid+1
        else: hi=mid-1
    return -1, steps, arr

values, error = parse_values(raw)
if error:
    st.error(f"Invalid input: {error}")
elif run:
    st.session_state["last_run"] = (mode, algorithm, values, key)
if "last_run" in st.session_state:
    mode, algorithm, values, key = st.session_state["last_run"]
    st.subheader("Execution")
    if mode == "Sorting":
        fn = {"Merge Sort": merge_sort_steps, "Quick Sort": quick_sort_steps,
              "Insertion Sort": insertion_sort_steps}[algorithm]
        result, steps = fn(values)
        st.success(f"Sorted output: {result}")
        st.write(f"Number of recorded algorithm steps: **{len(steps)}**")
        show = st.checkbox("Show step-by-step states", value=True)
        if show:
            for idx, (state, explanation) in enumerate(steps, 1):
                st.write(f"**Step {idx}:** {explanation}")
                st.code(str(state))
        st.subheader("Before and after")
        fig, ax = plt.subplots()
        ax.bar(range(len(values)), values, alpha=.65, label="Input")
        ax.plot(range(len(result)), result, marker="o", label="Sorted")
        ax.set_xlabel("Index"); ax.set_ylabel("Value"); ax.legend()
        st.pyplot(fig)
        st.info("Complexity: Merge Sort O(n log n) time and O(n) auxiliary space; "
                "Quick Sort average O(n log n), worst O(n²); Insertion Sort worst O(n²).")
    else:
        if algorithm == "Linear Search":
            found, steps = linear_search(values, key)
            display_values = values
            st.write("Input order is preserved.")
        else:
            found, steps, display_values = binary_search(values, key)
            st.write(f"Binary search first sorts the input: {display_values}")
        st.success(f"Key {key} found at index {found}." if found >= 0 else f"Key {key} not found.")
        for idx, (state, explanation) in enumerate(steps, 1):
            st.write(f"**Step {idx}:** {explanation}")
            st.code(str(state))
        st.info("Linear Search: O(n). Binary Search: O(log n) after sorting; it requires sorted data.")
else:
    st.info("Enter integers and click **Run algorithm** to begin.")
    st.subheader("Algorithm complexity reference")
    st.dataframe(pd.DataFrame([
        ["Merge Sort","O(n log n)","O(n log n)","O(n log n)","O(n)"],
        ["Quick Sort","O(n log n)","O(n log n)","O(n²)","O(log n) expected stack"],
        ["Insertion Sort","O(n)","O(n²)","O(n²)","O(1)"],
        ["Linear Search","O(1)","O(n)","O(n)","O(1)"],
        ["Binary Search","O(1)","O(log n)","O(log n)","O(1) iterative"]
    ], columns=["Algorithm","Best","Average","Worst","Auxiliary space"]), hide_index=True)
