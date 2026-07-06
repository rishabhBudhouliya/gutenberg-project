# BPE — Next Steps

Goal: from-scratch BPE → train on a real book → profile & optimize (Python, then Rust/PyO3) → demo like tiktokenizer (last).

Core algorithm (train / encode / decode) is done and verified. Everything below is realism, speed, and demo.

## Phase 0 — Lock the safety net (do first)
- [ ] Turn the two checks into `assert`s: `encode(train_str) == list_ids`, decode round-trip == original bytes.
- [ ] Delete dead code + stray imports (`select`, `unicodedata`), and the unreachable `len(merged_ids) == 0` branch.
- [ ] (Optional) Clone `stanford-cs336/assignment1-basics` and run `test_train_bpe.py` / `test_tokenizer.py` as a correctness oracle.

## Phase 1 — Realism (reshapes train/encode; do before profiling)
- [ ] **Pretokenization**: split with the GPT-2 regex (handout §2.4 `PAT`, via `regex.finditer`). Represent corpus as `dict[pretoken → count]`; count pairs **frequency-weighted**. Merges must **not cross pretoken boundaries**.
- [ ] **Vocab-size stop**: train until vocab reaches a target (e.g. 10k) instead of "no pair repeats".
- [ ] **Deterministic tie-break**: on frequency ties, prefer the lexicographically greater pair (replaces `Counter.most_common` order).
- [ ] **Decode → str**: concatenate bytes, `bytes.decode("utf-8", errors="replace")`.

## Phase 2 — Real corpus
- [ ] Pull a Project Gutenberg book into `data/`. Start small (a chapter / short book) so naive training finishes fast.
- [ ] Train; sanity-check the longest tokens "look like" real word fragments.
- [ ] Serialize vocab + merges to disk (needed later for the demo; avoids retraining).

## Phase 3 — Profile (the fun part)
- [ ] Profile naive training with `py-spy` (flamegraph, no code changes) and/or `scalene` (Python vs native time).
- [ ] Confirm the hotspot: pair recount every merge (`O(merges × N)`), encode's per-round rescan.
- [ ] Write down a baseline: bytes/sec throughput + training time on the chosen book.

## Phase 4 — Optimize in Python (algorithmic first)
- [ ] **Incremental pair-count caching**: after a merge, only update counts for pairs overlapping the merged positions — don't recount the corpus (handout §2.5).
- [ ] Re-profile; record the speedup vs baseline.

## Phase 5 — Rust / FFI
- [ ] Port the hot inner loop (pair counting / merge application) to Rust via **PyO3 + maturin**; keep the Python API.
- [ ] Cross the FFI boundary **once** (whole sequence + merges), not per-token.
- [ ] Benchmark Python vs Rust on the same corpus.

## Phase 6 — Demo (last)
- [ ] Load serialized tokenizer; visualize token boundaries + count (terminal `rich`, or FastAPI + minimal frontend à la tiktokenizer).

## Deferred / conditional
- Special tokens (`<|endoftext|>`): only if moving to a document-delimited corpus (TinyStories/OWT); a single book doesn't need them.
- `encode_iterable` streaming: for tokenizing files too big for memory (the "scale up" case).
- Canonical `dict[int, bytes]` / `list[tuple[bytes, bytes]]` formats: only if matching the CS336 tests.

## Notes
- This is a CS336 assignment repo — code is student-written; assistant is review/concepts only.
- Keep Phase 0 asserts green after every change; they are the regression net for the refactor + optimizations.
