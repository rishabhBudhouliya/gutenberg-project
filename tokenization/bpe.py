import time
from collections import defaultdict

import regex as re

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
        self.byte_pair_index = defaultdict(list)
        self.pairwise_frequency_table = defaultdict(int)

    def o_train(self, input_table: dict):
        for i in range(self.iterations):
            return_table = self.opt_train_single_step(
                input_table, self.vocab, self.encode_table
            )
            if not return_table:
                print("training stopped")
                break
            input_table = return_table
        return input_table

    # train need to train on a dict now
    def train(self, input_table: dict):
        for i in range(self.iterations):
            return_table, numerator, denominator = self.train_single_step(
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

    # need to be run alongside pretokenization
    def seed_pair_index(self, input_tokens: dict):
        # shape: (t, o) -> {(to, together, towards)}
        # what about (a, a) -> {(rishaab)}
        for word in input_tokens:
            pairs = list(word)
            for idx in range(len(pairs) - 1):
                if word not in self.byte_pair_index[(pairs[idx], pairs[idx + 1])]:
                    self.byte_pair_index[(pairs[idx], pairs[idx + 1])].append(word)

    # need to be run alongside pretokenization
    def seed_frequency_table(self, input_tokens: dict, pair_index: dict):
        for p in pair_index.keys():
            frequency = 0
            for word in pair_index[p]:
                frequency += count_pairs_in_word(p, word) * input_tokens[word]
            self.pairwise_frequency_table[p] = frequency

    # optimize single step training step:
    # frequency[(l,o)] = Σ over words w containing (l,o) of  (times (l,o) occurs in w) × token_table[w]

    def opt_train_single_step(
        self, input_tokens: dict, vocab: dict, encode_table: dict
    ):
        # my job is to look at the highest frequency byte pair
        # to find that, I need to first know, hey, what words contain this pair?
        # second, how many times, that pair occurs in that word
        # third, how many times does that word occur in the input token table?

        # pick the most frequent pair and keep a lexicographic higher contention rule
        # select merge candidate
        merge_candidate = max(
            self.pairwise_frequency_table,
            key=lambda p: (self.pairwise_frequency_table[p], vocab[p[0]], vocab[p[1]]),
        )

        if not merge_candidate:
            print("No merge candidate found!, stopping the training")

        # merge process
        # update vocab state
        merge_id = self.lookahead
        vocab[merge_id] = vocab[merge_candidate[0]] + vocab[merge_candidate[1]]
        encode_table[merge_candidate] = merge_id
        self.lookahead += 1

        # update pair index
        # we need to delete the occurence of a pair that should not exist
        old_values = self.byte_pair_index[merge_candidate][:]
        # modify all pairs that will be affected by the merge: for example lo: 256 means low doesn't exist. 256w exists.
        """
        - for every pair in the old word: remove the old word from that bucket
        - for every pair in the new word: add the new word to that bucket
        """
        new_values = []
        for value in old_values:
            new_value = ()
            idx = 0
            while idx < len(value):
                if (
                    idx < len(value) - 1
                    and (value[idx], value[idx + 1]) == merge_candidate
                ):
                    new_value += (merge_id,)
                    idx += 2
                else:
                    new_value += (value[idx],)
                    idx += 1
            new_values.append(new_value)

        # we reduce the associations of words by removing the old ones (the ones like the after a merge of th:256 becomes 256e)
        for word in old_values:
            # this is the word: value
            for idx in range(len(word) - 1):
                byte_pair = (word[idx], word[idx + 1])
                list_words = self.byte_pair_index[byte_pair]
                if word in list_words:
                    # print(f"word that can be remove: {word}")
                    list_words.remove(word)
                self.byte_pair_index[byte_pair] = list_words

        # # we introduce the new associations of words by simply adding them to the byte pair inverted index
        for new_word in new_values:
            for idx in range(len(new_word) - 1):
                byte_pair = (new_word[idx], new_word[idx + 1])
                if new_word not in self.byte_pair_index[byte_pair]:
                    self.byte_pair_index[byte_pair].append(new_word)

        # updated input token dictionary
        for new_word in new_values:
            # (119, 105, 100, 101, 256)
            expanded_word = ()
            for w in new_word:
                if w == merge_id:
                    expanded_word += merge_candidate
                else:
                    expanded_word += (w,)
            value = input_tokens[expanded_word]
            del input_tokens[expanded_word]
            input_tokens[new_word] = value

        # update the frequency table now
        """
        Piece 2 — collect the affected pairs. You need one set(). Look at your removal loop (lines 171–181): it already visits every pair of every old word. Look at your addition loop (183–186): it already visits every pair of every new word. Those two loops are already enumerating exactly the pairs you need — as they visit each byte_pair, also toss it into the set. No new iteration logic, no new indices. Two add calls into loops that already exist.

        Piece 3 — resurrect your recompute loop with the set as its driver. Take the loop you deleted. Where it said "for each old word, for each position, get the byte pair" — replace all of that with "for each byte pair in my affected set." The body — bucket lookup, the sum, the assignment — stays what you already wrote. Put it after the input_tokens update, where your version already had it, because the buckets and counts it reads must be post-merge. That ordering was also already correct in your version.
        """
        # optimize single step training step:
        # frequency[(l,o)] = Σ over words w containing (l,o) of  (times (l,o) occurs in w) × token_table[w]
        # deletion of frequencies

        # how do I get only affected words associated with a byte pair?
        # freq[p] = (pairs of p in new word - pairs of p in old w) x count frequency of that word

        # what words have changed? the new values word are the words that have changed
        for old_word, new_word in zip(old_values, new_values):
            count = input_tokens[new_word]
            for idx in range(len(old_word) - 1):
                self.pairwise_frequency_table[(old_word[idx], old_word[idx + 1])] -= (
                    count
                )
            for idx in range(len(new_word) - 1):
                self.pairwise_frequency_table[(new_word[idx], new_word[idx + 1])] += (
                    count
                )

        return input_tokens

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
        numerator = 0
        denominator = len(list(token_table.keys()))
        for key in token_table.keys():
            itr_key = list(key)
            copy_key = []
            seek = 0
            while seek < len(itr_key):
                if (
                    seek < len(itr_key) - 1
                    and (itr_key[seek], itr_key[seek + 1]) == merge_candidate
                ):
                    numerator += 1
                    copy_key.append(merge_id)
                    seek += 2
                else:
                    copy_key.append(itr_key[seek])
                    seek += 1
            scratchpad_table[tuple(copy_key)] = token_table[key]

        return scratchpad_table, numerator, denominator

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

    # i assume we will have a list of string to pretokenize
    def pretokenization(self, input: list) -> dict:
        boundaries = self.find_word_boundaries(input)
        corpus_table = {}
        for word in boundaries:
            if word in corpus_table:
                corpus_table[word] += 1
            else:
                corpus_table[word] = 1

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


# def read(input_path: str) -> list[str]:
#     book = epub.read_epub(input_path)

#     # href = "8647304830250799261_28054-h-86.htm.xhtml"  # strip the #anchor
#     # item = book.get_item_with_href(href)
#     # text = BeautifulSoup(item.get_content(), "html.parser").get_text()
#     # text = text.strip()
#     documents = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
#     result = []
#     for doc in documents:
#         text = BeautifulSoup(doc.get_content(), "html.parser").get_text()
#         result.append(text.strip())
#     return result

"""
This function iterates through the bytes pairs of a given word -> O(len(word))
"""


def count_pairs_in_word(byte_pair, word) -> int:
    count = 0
    for idx in range(len(word) - 1):
        if (word[idx], word[idx + 1]) == byte_pair:
            count += 1
    return count


def main():
    # result = read("brothers-karamazov.epub")
    data = []
    with open("data/book.txt", encoding="utf-8") as f:
        for line in f:
            data.append(line)

    bpe = BPE(500)
    table = bpe.pretokenization(data)

    # time o_train (seeding is a prerequisite of o_train, so measure it too)
    seed_start = time.perf_counter()
    bpe.seed_pair_index(table)
    bpe.seed_frequency_table(table, bpe.byte_pair_index)
    seed_elapsed = time.perf_counter() - seed_start

    o_train_start = time.perf_counter()
    bpe.o_train(table)
    o_train_elapsed = time.perf_counter() - o_train_start

    print(f"seeding (pair index + frequency table): {seed_elapsed:.3f}s")
    print(f"optimized train: {o_train_elapsed:.3f}s")
    print(f"total (seeding + o_train): {seed_elapsed + o_train_elapsed:.3f}s")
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
