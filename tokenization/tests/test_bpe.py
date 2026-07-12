import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bpe import BPE


def test_bpe():
    # 1. Setup: small fixed iteration count, trained on the toy corpus from
    # the docstring in bpe.py. Deterministic, tiny, fast.
    sample = [
        "low low low low low",
        "lower lower widest widest widest",
        "newest newest newest newest newest newest",
    ]
    bpe = BPE(10)
    bpe.train(bpe.pretokenization(sample))

    # 2. Merges actually happen: encode must not be a no-op. This is the
    # check that catches a ratio-1.0 bug loudly.
    input_str = "newest widest lower low"
    original_bytes = list(bytearray(input_str, "UTF-8"))
    encoded = []
    for chunk in bpe.find_word_boundaries([input_str]):
        encoded.extend(bpe.encode(list(chunk)))
    assert len(encoded) < len(original_bytes), (
        f"encode was a no-op: {len(encoded)} tokens for {len(original_bytes)} bytes"
    )

    # 3. Round-trip: catches ordering/duplication and flatten bugs.
    decoded = bpe.decode(encoded)
    assert decoded == input_str, f"round-trip failed: {decoded!r} != {input_str!r}"

    # 4. Known merges pin the training half. With counts low=5, lower=2,
    # widest=3, newest=6, the pair frequencies are (e,s)=9, (s,t)=9,
    # (w,e)=8, (l,o)=7, ... The 9-9 tie between (e,s) and (s,t) is broken
    # by the max() key comparing vocab bytes, and b"s" > b"e", so (s,t)
    # merges first -> 256. After that merge, (e, "st") appears 9 times
    # (widest 3 + newest 6) and wins the second round -> 257 ("est").
    assert bpe.encode_table.get((ord("s"), ord("t"))) == 256, (
        f"first merge is not (s,t)->256: {bpe.encode_table}"
    )
    assert bpe.encode_table.get((ord("e"), 256)) == 257, (
        f"second merge is not (e,st)->257: {bpe.encode_table}"
    )
    assert bpe.vocab[256] == b"st" and bpe.vocab[257] == b"est"

    print("all BPE tests passed")


if __name__ == "__main__":
    test_bpe()
