"""Automated unit tests for all four A6 CSE project logic modules."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_logic(alias: str, folder: str):
    path = ROOT / folder / "logic.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


daa = _load_logic("daa_logic", "01_DAA_Algorithm_Visualizer")
cn = _load_logic("cn_logic", "02_CN_Network_Simulator")
ml = _load_logic("ml_logic", "03_ML_Student_Performance")
ai = _load_logic("ai_logic", "04_AI_Student_Assistant")


class TestDAAProject(unittest.TestCase):
    def test_all_sorting_algorithms_correctness(self):
        cases = [
            [5, 1, 4, 2],
            [9, 8, 7],
            [2, 2, 1],
            [38, 27, 43, 3, 9, 82, 10],
            [1],
        ]
        for arr in cases:
            expected = sorted(arr)
            for name, fn in daa.SORT_ALGORITHMS.items():
                res = fn(arr)
                self.assertEqual(res.output, expected, f"{name} failed on {arr}")

    def test_quick_sort_pivot_strategies(self):
        arr = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
        for strat in ("Last Element", "First Element", "Median-of-Three", "Random"):
            res = daa.quick_sort_steps(arr, pivot_strategy=strat)
            self.assertEqual(res.output, sorted(arr))

    def test_searching_algorithms(self):
        arr = [3, 8, 5, 1, 9]
        self.assertEqual(daa.linear_search(arr, 8).output, 1)
        self.assertEqual(daa.linear_search(arr, 10).output, -1)
        for search_fn in (daa.binary_search, daa.jump_search):
            idx = search_fn(arr, 8).output
            self.assertGreaterEqual(idx, 0)
            self.assertEqual(search_fn(arr, 10).output, -1)

    def test_graph_dijkstra_and_bfs(self):
        edges = daa.SAMPLE_GRAPHS["Campus Network Backbone"]["edges"]
        d_res = daa.run_graph_algorithm(edges, "Main Gate", "Hostel", algo="Dijkstra")
        self.assertEqual(d_res["cost"], 13)
        self.assertEqual(d_res["path"], ["Main Gate", "Library", "Lab Complex", "Hostel"])

        b_res = daa.run_graph_algorithm(edges, "Main Gate", "Hostel", algo="BFS")
        self.assertEqual(b_res["path"][0], "Main Gate")
        self.assertEqual(b_res["path"][-1], "Hostel")


class TestCNProject(unittest.TestCase):
    def test_cidr_inspection(self):
        info = cn.inspect_cidr("192.168.20.0/24")
        self.assertEqual(info["network_address"], "192.168.20.0")
        self.assertEqual(info["broadcast_address"], "192.168.20.255")
        self.assertEqual(info["usable_hosts"], 254)
        self.assertTrue(info["is_private"])

    def test_vlsm_non_overlapping(self):
        reqs = [("Student Wi-Fi", 200), ("Lab", 100), ("Faculty", 40), ("Mgmt", 10)]
        allocs, err = cn.compute_vlsm("192.168.0.0/22", reqs)
        self.assertIsNone(err)
        self.assertEqual(len(allocs), 4)
        import ipaddress

        nets = [ipaddress.ip_network(a["Allocated Subnet"]) for a in allocs]
        for i in range(len(nets)):
            for j in range(i + 1, len(nets)):
                self.assertFalse(nets[i].overlaps(nets[j]))

    def test_acl_policy_test_cases(self):
        # CN-01: Student Wi-Fi -> Internet -> Allowed
        self.assertTrue(cn.evaluate_packet("Student Wi-Fi", "Student Wi-Fi", "Internet")["allowed"])
        # CN-02: Student Wi-Fi -> Network management -> Blocked
        self.assertFalse(cn.evaluate_packet("Student Wi-Fi", "Network Management", "Network management interface")["allowed"])
        # CN-03: Faculty -> Computer Lab -> Allowed
        self.assertTrue(cn.evaluate_packet("Faculty", "Computer Lab", "Internal department resource")["allowed"])
        # CN-04: Computer Lab -> Administration -> Blocked
        self.assertFalse(cn.evaluate_packet("Computer Lab", "Administration", "Internal department resource")["allowed"])
        # CN-05: Administration -> Faculty -> Allowed
        self.assertTrue(cn.evaluate_packet("Administration", "Faculty", "Internal department resource")["allowed"])


class TestMLProject(unittest.TestCase):
    def test_dataset_and_pipelines(self):
        df = ml.generate_synthetic_students(n=250, seed=42)
        self.assertEqual(len(df), 250)
        for col in ml.FEATURE_COLUMNS + ["final_score", "at_risk"]:
            self.assertIn(col, df.columns)

        reg = ml.train_regression_suite(df)
        self.assertEqual(len(reg["metrics_df"]), 5)
        self.assertGreater(reg["metrics_df"].iloc[0]["Test R²"], 0.5)

        clf = ml.train_classification_suite(df)
        self.assertEqual(len(clf["metrics_df"]), 5)
        self.assertGreater(clf["metrics_df"].iloc[0]["Accuracy"], 0.7)

        best_reg = reg["models"][reg["metrics_df"].iloc[0]["Model"]]
        best_clf = clf["models"][clf["metrics_df"].iloc[0]["Model"]]
        scored, err = ml.score_batch_dataframe(df[ml.FEATURE_COLUMNS].head(5), best_reg, best_clf)
        self.assertIsNone(err)
        self.assertEqual(len(scored), 5)
        self.assertIn("predicted_score", scored.columns)


class TestAIProject(unittest.TestCase):
    def test_retrieval_accuracy_and_fallback(self):
        retriever = ai.HybridFAQRetriever(ai.DEFAULT_FAQ)
        res = retriever.search("What is the difference between regression and classification?")
        self.assertTrue(res["matches"])
        self.assertEqual(res["matches"][0]["entry"].id, "ML-02")
        self.assertGreaterEqual(res["matches"][0]["score"], 0.18)

        unrelated = retriever.search("purple elephant quantum banana recipe")
        self.assertLess(unrelated["matches"][0]["score"], 0.18)

        bench = retriever.evaluate_benchmark(threshold=0.18)
        self.assertGreaterEqual(bench["top1_accuracy"], 0.85)


if __name__ == "__main__":
    unittest.main()
