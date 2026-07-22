"""
Benchmark script — measures real CV-worthy metrics:
  1. Cold query latency (full pipeline)
  2. Cached query throughput + latency (Redis only)
  3. Cache speedup ratio
"""

import asyncio
import time
import statistics
import httpx

BASE_URL = "http://localhost:8000"

QUERIES = [
    "What is multi-head attention?",
    "How does positional encoding work?",
    "What is the Transformer architecture?",
    "How does self-attention work?",
    "What BLEU score did the Transformer achieve?",
]


async def single_request(client, query):
    start = time.perf_counter()
    resp = await client.post(f"{BASE_URL}/query/", json={"query": query}, timeout=60)
    latency = time.perf_counter() - start
    data = resp.json()
    return latency, data.get("cached", False), resp.status_code


async def main():
    async with httpx.AsyncClient() as client:
        print("\n" + "="*55)
        print("  RAG System Benchmark")
        print("="*55)

        # ── Phase 1: Cold queries ──────────────────────────
        print("\n[1/3] Warming cache with cold queries...")
        cold_latencies = []
        for q in QUERIES:
            lat, cached, status = await single_request(client, q)
            if status == 200 and not cached:
                cold_latencies.append(lat)
                print(f"  COLD  {lat:.2f}s  — {q[:45]}")
            elif status == 400:
                print(f"  SKIP (rate limited): {q[:45]}")

        # ── Phase 2: Cached throughput ─────────────────────
        print("\n[2/3] Benchmarking cached throughput (concurrency=50)...")
        cached_latencies = []

        # repeat queries 200 times (all will be cache hits)
        tasks_queries = (QUERIES * 40)[:200]

        semaphore = asyncio.Semaphore(50)

        async def bounded(q):
            async with semaphore:
                return await single_request(client, q)

        wall_start = time.perf_counter()
        results = await asyncio.gather(*[bounded(q) for q in tasks_queries])
        wall_time = time.perf_counter() - wall_start

        cached_latencies = [lat for lat, cached, status in results if status == 200 and cached]
        errors = sum(1 for _, _, s in results if s != 200)

        throughput = len(cached_latencies) / wall_time

        # ── Phase 3: Report ───────────────────────────────
        print("\n[3/3] Results\n")

        def pct(lst, p):
            return round(statistics.quantiles(lst, n=100)[p-1]*1000, 1) if len(lst) >= 2 else None

        print("="*55)
        print("  COLD QUERY (full pipeline: embed→pgvector→rerank→LLM)")
        print("="*55)
        if cold_latencies:
            print(f"  Samples  : {len(cold_latencies)}")
            print(f"  p50      : {statistics.median(cold_latencies)*1000:.0f} ms")
            print(f"  min      : {min(cold_latencies)*1000:.0f} ms")
            print(f"  max      : {max(cold_latencies)*1000:.0f} ms")

        print("\n" + "="*55)
        print("  CACHED QUERY (Redis lookup only)")
        print("="*55)
        if cached_latencies:
            print(f"  Samples    : {len(cached_latencies)}")
            print(f"  p50        : {pct(cached_latencies,50)} ms")
            print(f"  p95        : {pct(cached_latencies,95)} ms")
            print(f"  p99        : {pct(cached_latencies,99)} ms")
            print(f"  max        : {round(max(cached_latencies)*1000,1)} ms")
            print(f"  Throughput : {throughput:.0f} req/s")
            print(f"  Errors     : {errors}")

        if cold_latencies and cached_latencies:
            speedup = statistics.median(cold_latencies) / statistics.median(cached_latencies)
            print(f"\n  Cache speedup : {speedup:.0f}x faster")
            print(f"  (median {statistics.median(cold_latencies)*1000:.0f}ms cold → {statistics.median(cached_latencies)*1000:.1f}ms cached)")

        print("\n" + "="*55)
        print("  CV METRICS SUMMARY")
        print("="*55)
        if cold_latencies and cached_latencies:
            print(f"  • End-to-end RAG latency     : {statistics.median(cold_latencies)*1000:.0f}ms (p50)")
            print(f"  • Redis cache latency        : {pct(cached_latencies,50)}ms (p50), {pct(cached_latencies,99)}ms (p99)")
            print(f"  • Cached query throughput    : {throughput:.0f} req/s @ concurrency=50")
            print(f"  • Cache speedup              : {speedup:.0f}x")
        print(f"  • Embedding dimensions       : 3072d (Gemini gemini-embedding-001)")
        print(f"  • Reranker                   : Qwen3-Reranker-0.6B CrossEncoder")
        print(f"  • Hybrid search              : pgvector + tsvector RRF fusion")
        print(f"  • Guardrails                 : input (PII, injection, rate-limit) + output (toxicity, hallucination)")
        print("="*55 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
