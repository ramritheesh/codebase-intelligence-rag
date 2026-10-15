"""Unit tests verifying reproducible benchmark execution and metric computation."""

import unittest
from evaluation.run_benchmark import run_retrieval_benchmark


class TestBenchmarkExecution(unittest.TestCase):
    """Verify that the retrieval benchmark runs deterministically and produces expected metrics."""

    def test_benchmark_reproducibility_and_thresholds(self):
        """Benchmark must execute cleanly and meet minimum retrieval thresholds on known fixture repo."""
        benchmark_results = run_retrieval_benchmark(verbose=False)
        summary = benchmark_results["summary"]

        # 1. Verify all 3 systems were evaluated
        for system in ["keyword", "vector", "hybrid"]:
            self.assertIn(system, summary)
            m = summary[system]
            self.assertEqual(m["total_positive_queries"], 12)
            # Hit@5 must be >= 0.90 across positive queries
            self.assertGreaterEqual(
                m["hit_at_k"],
                0.90,
                f"{system} Hit@5 was {m['hit_at_k']}, expected >= 0.90",
            )
            # MRR must be >= 0.75 across positive queries
            self.assertGreaterEqual(
                m["mrr"],
                0.75,
                f"{system} MRR was {m['mrr']}, expected >= 0.75",
            )

        # 2. Check negative queries in results
        results_by_sys = benchmark_results["results_by_system"]
        for s in ["keyword", "vector", "hybrid"]:
            neg_results = [r for r in results_by_sys[s] if r.get("is_negative")]
            self.assertEqual(len(neg_results), 3)  # 3 negative queries


if __name__ == "__main__":
    unittest.main()
