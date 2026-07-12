from collections import defaultdict

import ebooklib
import regex as re
from bs4 import BeautifulSoup
from ebooklib import epub

# BPE has two phases: 1) Training 2) Encoding/Decoding
# Training loop:
"""
1. Count adjacent pair of symbols across entire corpus
2. Find the single next frequent pair
3. Replace the pair with a new id, record it in a lookup table
4.
"""


def nothing_to_scan(output_ids, lookup_table) -> bool:
    for key in lookup_table.keys():
        if key in output_ids:
            return False

    return True


class BPE:
    def __init__(self, iterations: int):
        self.iterations = iterations
        self.lookahead = 256
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.encode_table = {bytes([idx]): idx for idx in range(256)}

    # train need to train on a dict now
    def train(self, input_table: dict):
        for _ in range(self.iterations):
            return_table = self.train_single_step(
                input_table, self.vocab, self.encode_table
            )
            if not return_table:
                print("training stopped")
                break
            input_table = return_table.copy()

        return input_table

    """
    Encode takes in the pretokenized input dictionary and should return a reduced set of tokens (compressed via trained vocabulary)
    """

    # [(108, 111, 119), (32, 108, 111, 119), (32, 108, 111, 119), (32, 108, 111, 119)]
    def encode(self, ids: list) -> list:
        # two scan approach
        # first scan: find the rank
        # second scan: apply the ranked pair to all occurences in the pair id
        while True:
            seek = 0
            merged_ids = []
            smallest_id = float("inf")
            # for a single pass, can we collect the merged pairs, sort them based on their rank (smallest id) and then do the merge based on that
            for i in range(len(ids) - 1):
                pairwise_byte = (ids[i], ids[i + 1])
                if pairwise_byte in self.encode_table:
                    smallest_id = min(smallest_id, self.encode_table[pairwise_byte])
            # if the smallest id doesn't change, we need to stop
            if smallest_id == float("inf"):
                break
            # second pass for the merge process
            while seek < len(ids):
                if (
                    seek < len(ids) - 1
                    and (ids[seek], ids[seek + 1]) in self.encode_table
                    and self.encode_table[(ids[seek], ids[seek + 1])] == smallest_id
                ):
                    merged_ids.append(self.encode_table[(ids[seek], ids[seek + 1])])
                    seek += 2
                else:
                    merged_ids.append(ids[seek])
                    seek += 1

            if len(merged_ids) == len(ids):
                print("no encoding happening")
                return ids

            ids[:] = merged_ids

        return ids

    # merge loop
    def train_single_step(self, token_table: dict, lookup_table, encode_table):
        byte_pair_frequency_table = defaultdict(int)
        # (116, 104, 101): 1
        for k in token_table.keys():
            for i in range(len(k) - 1):
                # weighted frequency calculation for each byte pair
                byte_pair_frequency_table[(k[i], k[i + 1])] += token_table[k]

        if not byte_pair_frequency_table:
            print("we're done with training!")
            return
        # ir_table possess the byte wise most common token
        # ordered_ir_table = dict(
        #     sorted(ir_table.items(), key=lambda item: item[1], reverse=True)
        # )
        # no need to sort the entire dictionary, just take the max
        merge_candidate = max(
            byte_pair_frequency_table.keys(),
            key=lambda p: (
                byte_pair_frequency_table[p],
                lookup_table[p[0]],
                lookup_table[p[1]],
            ),
        )

        if not merge_candidate:
            return {}
        # merge_candidate = list(ordered_ir_table.keys())[0]
        current_lookahead = self.lookahead

        lookup_table[current_lookahead] = (
            lookup_table[merge_candidate[0]] + lookup_table[merge_candidate[1]]
        )
        encode_table[merge_candidate] = current_lookahead
        merge_id = current_lookahead
        self.lookahead += 1

        # Optimization smell: building the scratchpad again (for each loop) instead of considering the pairs that need to be swapped?
        scratchpad_table = defaultdict(int)
        for key in token_table.keys():
            itr_key = list(key)
            copy_key = []
            seek = 0
            while seek < len(itr_key):
                if (
                    seek < len(itr_key) - 1
                    and (itr_key[seek], itr_key[seek + 1]) == merge_candidate
                ):
                    copy_key.append(merge_id)
                    seek += 2
                else:
                    copy_key.append(itr_key[seek])
                    seek += 1
            scratchpad_table[tuple(copy_key)] = token_table[key]
        return scratchpad_table

    def decode(self, encoded_ids: list) -> str:
        decoded_ids = []
        output_ids = encoded_ids[:]
        while True:
            if nothing_to_scan(output_ids, self.vocab):
                if not decoded_ids:
                    decoded_ids = output_ids
                break
            decoded_ids = self.internal_decode(output_ids, self.vocab)
        return b"".join(decoded_ids).decode()

    def internal_decode(self, output_ids, lookup_table):
        """
        output_ids = [258, 99, 259, 32, 105, 110, 32, 258, 104, 259]
        lookup_table = {256: [116, 104], 257: [256, 101], 258: [257, 32], 259: [97, 116]}

        i = 0
        if nums[i] in lookup_table:
           ids = lookup_table[nums[i]]

        """

        result = []
        for id in output_ids:
            if id in lookup_table:
                result.append(lookup_table[id])
            else:
                result.append(id)

        output_ids[:] = result
        return output_ids

    """
    low low low low low
    lower lower widest widest widest
    newest newest newest newest newest newest

    the cat in the hat
    """

    # i assume we will have a list of string to pretokenize
    def pretokenization(self, input: list) -> dict:
        boundaries = self.find_word_boundaries(input)
        corpus_table = defaultdict(int)
        for word in boundaries:
            corpus_table[word] += 1

        return corpus_table

    def find_word_boundaries(self, input: list) -> list:
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        result = []
        for line in input:
            # line is a string
            tokens = re.finditer(PAT, line)
            for token in tokens:
                result.append(tuple(bytearray(token.group(), "UTF-8")))

        return result

    # return trained vocabulary for inspection
    def debug_lookup_table(self):
        return self.vocab


def read(input_path: str) -> list[str]:
    book = epub.read_epub(input_path)

    # href = "8647304830250799261_28054-h-86.htm.xhtml"  # strip the #anchor
    # item = book.get_item_with_href(href)
    # text = BeautifulSoup(item.get_content(), "html.parser").get_text()
    # text = text.strip()
    documents = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
    result = []
    for doc in documents:
        text = BeautifulSoup(doc.get_content(), "html.parser").get_text()
        result.append(text.strip())
    return result


# added by Claude
def test_bpe():
    # 1. Setup: small fixed iteration count, trained on the toy corpus from
    # the docstring above. Deterministic, tiny, fast.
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


def main():
    test_bpe()
    result = read("brothers-karamazov.epub")
    # read a file
    bpe = BPE(500)
    table = bpe.pretokenization(result)
    bpe.train(table)
    input_str = "Also notice that Sennrich et al.’s formulation above uses explicit end-of-word markers (</w>) to handle word boundaries. Modern byte-level BPE (GPT-2 and later) takes a different approach: instead of end-of-word markers, it uses a pretokenization regex (we’ll get into more detail in a bit) that splits text into chunks before applying BPE. Spaces are typically attached to the beginning of words ( the rather than the </w>), and the algorithm operates on raw UTF-8 bytes rather than characters. This eliminates the need for special markers while still respecting word boundaries."
    original_ids = list(bytearray(input_str, "UTF-8"))

    ## pretokenize the input string
    pretokenized_input = bpe.find_word_boundaries([input_str])
    encoded_result = []
    for chunk in pretokenized_input:
        encoded_result.extend(bpe.encode(list(chunk)))
    bpe.debug_lookup_table()
    result = bpe.decode(encoded_result)
    assert input_str == result

    # printing metrics for BPE
    total_bytes = len(original_ids)
    tokens = len(encoded_result)
    merges = len(bpe.vocab) - 256
    print(f"ratio of bytes/token: {total_bytes / tokens} in {merges} number of merges")


if __name__ == "__main__":
    main()


# ratio of bytes/token: 1.0 in 282 number of merges
