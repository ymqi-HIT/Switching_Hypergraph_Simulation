# Averaged prefix-rank comparison

Base repository commit: 4bc395b18a95c8b061e9b6b15bce067866c8a5a2.

Apply the four Python files in this archive to an isolated checkout of that commit, preserving the paths. Run from the checkout root. The checked input archive was updated_topk, with 139 included episodes out of 156 planned and 1,946 existing rank rows. No raw data need to be ingested or reoriented. SHA256SUMS covers the files delivered in this patch.

## Fig. 3B

Run the preflight and then the paired comparison. Use an output directory outside updated_topk.

    python run_avg_lambda_topk.py --source updated_topk --out updated_topk_with_avg --preflight
    python run_avg_lambda_topk.py --source updated_topk --out updated_topk_with_avg --workers 6

If interrupted, run the second command with --resume. Resume checks the input manifest, solver configuration and Python sources before reusing and replaying each saved case. Use one process per output directory. The source archive stays read-only.

The preflight checks the source CSV checksums, solver configuration checksum, case identities, cohort, and presence of the referenced receipts. In the full run, both rankings use the mandatory node set and optional pool of the original switching system. They share the optional quota, the 64 reference permutations and the archived seed. Tail columns in the average are combined after weighting by duration. The selected drivers are evaluated on the original switching schedule. The new rank search uses the same per-case seed as the ordered ranking. When both rankings choose the same set, the ordered record is replayed and reused. The paired difference is then exactly zero.

Look for 139 new thac_static rows, 2,085 total verified rank rows and 139 pairs in the all_cases contrast of topk_accessibility_paired.csv. The contrast is ordered minus averaged. Read the per-case integers for further aggregation. Formatted CSV endpoints are rounded to four decimal places and should not be used to re-round a guaranteed bound for publication.

The default run replays the new average records and keeps the source records unchanged. Add --verify-all to replay the full merged archive, including the existing 1,946 records. This final replay is serial and can take substantially longer. The input preflight does not itself replay rank records.

## Fig. 4

For a new timing comparison, run all five methods on the same host under the same worker policy. Use a fresh output directory and no --reuse-dir when reporting the five-way timing comparison.

    python -m paper_suite.dong_timing_benchmark --sizes 6 10 20 30 50 --repeats 5 --seed-root 20261118 --timeout 30 --fractions 1/2 2/3 --workers 6 --out dong_five_methods

This design gives 25 systems, two quotas per system and 250 method tasks. The labels thac_forward and thac_static denote the two prefix rankings. Plot full terminal dimension over all tasks. For a common-cohort rank panel, use the tasks with rank records for all five methods and report that denominator. Timing on a different host can change the number of certificates found under the registered limits.

## Pre-release checks

The 139 frozen cases were used to recompute both rankings. All ordered sets matched the archived selections, and 28 average sets matched the corresponding ordered sets. The full patched entry point was exercised on five archived episodes spanning DFA, assigned-direction email and the grid proxy. The pilot included both identical and different sets. All 75 merged rank records in that pilot replayed, and resume reproduced the same CSV. A separate five-method Fig. 4 smoke test completed all ten tasks at n=6. The full terminal-rank batch was left for the server.
