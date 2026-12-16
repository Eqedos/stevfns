# Desktop benchmark prompt

Copy this prompt into Codex on the RX 9070 XT computer.

> Clone https://github.com/Eqedos/stevfns.git into a new working folder,
> or use a clean up-to-date checkout of main without overwriting local work.
> Read AGENTS.md and experiments/gpu/README.md. Benchmark the AMD Radeon
> RX 9070 XT using the locked gpu group and Python 3.14. Record the Git SHA,
> CPU, GPU, OS, driver and backend. Run the library tests and check.py.
>
> List adapters and require --device "9070 XT" --backend Vulkan. Do not use
> an integrated or software GPU. If Vulkan is missing, report that and use
> D3D12 only if the same physical card is clearly identified. Run both
> documented benchmark.py configurations (4 and 16 scenarios, then 64)
> and both report.py comparisons against the committed 860M baselines.
> Keep settings identical to the guide. Save fresh JSON files under
> benchmark-results/. Set STEVFNS_GPU and STEVFNS_BACKEND to the selected
> device and API before running stress.py. Verify all 48 cases and report
> any failure without loosening tolerances.
>
> Compare warm screening, CPU finish, total time, ranges, first calls and
> device setup. Report speedups against the local eight-worker CPU path and
> separately against the laptop. Identify the bottleneck and recommend the
> next optimization. Leave the library unchanged. Do not publish results.
