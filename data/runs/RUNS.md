# Run log

One line per measured run: date, git commit, command, seed(s), result.

| Date | Commit | Command | Seeds | Result |
|---|---|---|---|---|
| 2026-11-26 | 2257f34 | `make eval CAGE=beam SEEDS=0-19` (8 views, D405-like 1280x720, stride 2) | 0-19 | 840 GT crossings (676 seen), 641 detected, 0 unmatched. OPEN recall 0.848 (seen: 0.970), precision 0.832; without needs_review: recall 0.578, precision 0.861. State acc. (matched) 0.877; confusion gt open/tied/welded -> det open/tied/welded/missed: [390 0 0 70] [36 147 0 117] [43 0 25 12]. Pos. error mean 0.66 / median 0.25 / p95 5.71 mm; normal median 0.7 deg, p95 42.6 deg. 5.1 s/scene detect (bars 4.7) + 2.5 s scan |
| 2026-11-26 | 2257f34 | `make eval CAGE=mat SEEDS=0-19` (8 views, D405-like 1280x720, stride 2) | 0-19 | 680 GT crossings (680 seen), 631 detected, 0 unmatched. OPEN recall 0.979, precision 0.861; without needs_review: recall 0.929, precision 0.878. State acc. (matched) 0.891; confusion: [372 0 8 0] [26 164 1 49] [34 0 26 0]. Pos. error mean 0.72 / median 0.23 / p95 1.80 mm; normal median 0.7 deg, p95 7.3 deg (19 flipped). 3.7 s/scene detect (bars 3.4) + 2.2 s scan |
