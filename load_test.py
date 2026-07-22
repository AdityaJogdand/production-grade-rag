"""
Load test: simulate N concurrent users hitting POST /query/
Reports latency percentiles, throughput, error rate, and cache hit rate.
"""

import asyncio
import time
import statistics
import httpx

BASE_URL = "http://localhost:8000"
TOTAL_USERS = 1000
CONCURRENCY = 50          # concurrent requests at a time
REQUEST_TIMEOUT = 60.0    # seconds per request

QUERIES = [
    "What is multi-head attention?",
    "How does positional encoding work?",
    "What is the Transformer architecture?",
    "How does self-attention work?",
    "What is the difference between encoder and decoder?",
    "What BLEU score did the Transformer achieve?",
    "Why is self-attention better than recurrence?",
    "What is scaled dot-product attention?",
    "How are attention heads combined?",
    "What optimizer was used to train the Transformer?",
]


async def single_request(client: httpx.AsyncClient, user_id: int, query: str) -> dict:
    query_text = query
    start = time.perf_counter()
    try:
        resp = await client.post(
            f"{BASE_URL}/query/",
            json={"query": query_text},
            timeout=REQUEST_TIMEOUT,
        )
        latency = time.perf_counter() - start
        cached = resp.json().get("cached", False) if resp.status_code == 200 else False
        return {
            "user_id": user_id,
            "status": resp.status_code,
            "latency": latency,
            "cached": cached,
            "error": None,
        }
    except Exception as e:
        latency = time.perf_counter() - start
        return {
            "user_id": user_id,
            "status": 0,
            "latency": latency,
            "cached": False,
            "error": str(e),
        }


async def run_load_test():
    print(f"\n{'='*60}")
    print(f"  Load Test: {TOTAL_USERS} users | concurrency={CONCURRENCY}")
    print(f"{'='*60}\n")

    semaphore = asyncio.Semaphore(CONCURRENCY)
    results = []
    completed = 0

    async def bounded_request(client, user_id, query):
        async with semaphore:
            return await single_request(client, user_id, query)

    async with httpx.AsyncClient() as client:
        # Health check first
        try:
            h = await client.get(f"{BASE_URL}/health", timeout=5)
            print(f"Health: {h.json()['status']}\n")
        except Exception as e:
            print(f"Server not reachable: {e}\nMake sure uvicorn is running on port 8000.\n")
            return

        wall_start = time.perf_counter()

        tasks = [
            bounded_request(client, i, QUERIES[i % len(QUERIES)])
            for i in range(TOTAL_USERS)
        ]

        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            completed += 1
            if completed % 100 == 0:
                elapsed = time.perf_counter() - wall_start
                rps = completed / elapsed
                print(f"  Progress: {completed}/{TOTAL_USERS} | {rps:.1f} req/s")

    wall_time = time.perf_counter() - wall_start

    # ── Analyse results ──────────────────────────────────────
    success = [r for r in results if r["status"] == 200]
    errors  = [r for r in results if r["status"] != 200]
    cached  = [r for r in success if r["cached"]]
    cold    = [r for r in success if not r["cached"]]

    latencies     = [r["latency"] for r in success]
    cold_lats     = [r["latency"] for r in cold]
    cached_lats   = [r["latency"] for r in cached]

    def pct(lst, p):
        return round(statistics.quantiles(lst, n=100)[p - 1], 3) if lst else None

    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"  Total requests : {TOTAL_USERS}")
    print(f"  Successful     : {len(success)} ({100*len(success)/TOTAL_USERS:.1f}%)")
    print(f"  Errors         : {len(errors)}  ({100*len(errors)/TOTAL_USERS:.1f}%)")
    print(f"  Cache hits     : {len(cached)} ({100*len(cached)/max(len(success),1):.1f}% of success)")
    print(f"  Cold requests  : {len(cold)}")
    print(f"  Wall time      : {wall_time:.1f}s")
    print(f"  Throughput     : {len(success)/wall_time:.2f} req/s")

    if latencies:
        print(f"\n  --- All successful latency (s) ---")
        print(f"  p50  : {pct(latencies,50)}")
        print(f"  p90  : {pct(latencies,90)}")
        print(f"  p95  : {pct(latencies,95)}")
        print(f"  p99  : {pct(latencies,99)}")
        print(f"  max  : {round(max(latencies),3)}")

    if cold_lats:
        print(f"\n  --- Cold (cache miss) latency (s) ---")
        print(f"  p50  : {pct(cold_lats,50)}")
        print(f"  p90  : {pct(cold_lats,90)}")
        print(f"  p95  : {pct(cold_lats,95)}")
        print(f"  max  : {round(max(cold_lats),3)}")

    if cached_lats:
        print(f"\n  --- Cached latency (s) ---")
        print(f"  p50  : {pct(cached_lats,50)}")
        print(f"  p99  : {pct(cached_lats,99)}")
        print(f"  max  : {round(max(cached_lats),3)}")

    if errors:
        from collections import Counter
        err_counts = Counter(r["error"] or f"HTTP {r['status']}" for r in errors)
        print(f"\n  --- Error breakdown ---")
        for msg, count in err_counts.most_common(5):
            print(f"  {count:4d}x  {msg[:80]}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    asyncio.run(run_load_test())
