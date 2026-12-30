# History

This repository was re-created on 30 Dec 2026 from an earlier copy. History was rewritten before publication: commit authors and commit time zones were normalised, some wording was edited and clock times in prose were converted to UTC. Earlier commit ids do not resolve here.

- Every commit was rewritten, so commit SHAs differ from the earlier copy. SHAs cited inside files (README, docs, results and tests) are the earlier ones and do not resolve here. [`history-map.tsv`](history-map.tsv) maps each earlier commit SHA of `main` to its SHA here. Where a commit message named a kept commit by SHA, the rewrite updated it.
- Commit times are stored in UTC. Each instant is unchanged.
- Clock times written in prose (docs and commit messages) are given in UTC; each instant is unchanged. Recorded data, stamped files and test inputs keep the offsets they were written with.
- Issue and pull request numbers (#N) in files and commit messages refer to the earlier tracker, which is not public.
- Only `main` was kept; other branches are not included.

One commit SHA in `tests/test_gelu_provenance.py` (`ORIGINAL_COMMIT`) names a state whose files the test reads with `git show`. It was replaced with the SHA of the same state here (see the map); the files it reads are byte-identical to the earlier ones.
