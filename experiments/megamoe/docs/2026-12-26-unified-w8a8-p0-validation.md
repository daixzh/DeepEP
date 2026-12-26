# Unified W8A8 P0 validation record

- Target branch: feature/megamoe-flexbal
- Previous W8A8 branch: feature/megamoe-flexbal-w8a8 (not modified)
- Source tip at build: e8e9a844
- Candidate wheel build: lab12-3, CPU-only container, CANN 9.2.1, flexbal_train, exit 0 and perf/ready
- Build artifact: /mnt/share/z00956592/bf16-port-1226/builds/e8e9a844ede2a554303c004b736427527e92dee2/perf

## Offline checks

The focused ABI, package, runner, epoch, quota, CQ and UDMA checks passed. The final targeted CPU run reported 105 passed, 8 skipped. The skips are CQ cases requiring the pinned SHMEM submodule on the local host. The W8A8 runner checks EP8/16/32, 4K/8K, F1 to F2 to B2 to B1, eight output/gradient gates, capacity, QP and 2 ms interval metadata.

## Device status

No NPU result is claimed in this record. At the final admission scans, lab12 had no node with all 8 cards idle and no reservation. lab1 SSH was unavailable during the scan. The candidate wheel is staged for the next safe run. The required device comparison remains EP32 4K/8K first, then EP16 or EP8 if fewer nodes are available, using a same-node baseline, Timer OFF, FP32 dW, 5 warmups, 30 samples, and 2 ms kernel spacing.
