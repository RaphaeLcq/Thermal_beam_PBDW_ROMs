
import runpy
import time
from pathlib import Path


def main():

    benchmark_dir = Path(__file__).resolve().parent / "benchmarks"

    benchmarks = [
        "PGD_numericalBenchmark.py",
        "POD_numericalBenchmark.py",
        "PBDW_PGD.py",
        "PBDW_POD.py",
    ]

    results = []

    print("\n========== RUNNING BENCHMARKS ==========\n")

    for filename in benchmarks:

        benchmark_path = benchmark_dir / filename
        name = benchmark_path.stem

        print(f"\n{'=' * 60}")
        print(f"Running: {name}")
        print(f"{'=' * 60}\n")

        start = time.perf_counter()

        try:
            runpy.run_path(str(benchmark_path), run_name="__main__")

            elapsed = time.perf_counter() - start
            results.append((name, elapsed, "SUCCESS"))

            print(f"\n{name} completed in {elapsed:.3f} s")

        except Exception as error:

            elapsed = time.perf_counter() - start
            results.append((name, elapsed, "FAILED"))

            print(f"\n{name} failed: {error}")

    # Final summary
    print("\n\n========== BENCHMARK SUMMARY ==========\n")

    print(f"{'Benchmark':<30} {'Time (s)':>12} {'Status':>12}")
    print("-" * 56)

    for name, elapsed, status in results:
        print(f"{name:<30} {elapsed:>12.3f} {status:>12}")

    total_time = sum(result[1] for result in results)

    print("-" * 56)
    print(f"{'Total execution time':<30} {total_time:>12.3f} s")


if __name__ == "__main__":
    main()
