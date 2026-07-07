from collections import defaultdict, Counter
import regex as re

# BPE has two phases: 1) Training 2) Encoding/Decoding
# Training loop:
'''
1. Count adjacent pair of symbols across entire corpus
2. Find the single next frequent pair
3. Replace the pair with a new id, record it in a lookup table
4.
'''


# Example
'''
the cat in the hat

Iteration 1:
th is the most frequent term identified
<256>e cat in <256>e hat

look up table is
0:....
256: th

Iteration 2:
<256>e is the most frequent term

<257> cat in <257> hat

lookup table:
0..
256: th
257: <256>e

Iteration 3:

257 appears twice
Do we consider whitespace? We do
<258>cat in <258>hat

lookup table:
0..
256: th
257: <256>e
258: <257>

Iteration 4:
'''

# Questions
# Do we always seek pairs of bytes?
#

# modifies two states: list ids and the lookup table


def nothing_to_scan(output_ids, lookup_table) -> bool:
    for key in lookup_table.keys():
        if key in output_ids:
            return False

    return True


class BPE:
    def __init__(self, iterations: int):
        self.lookup_table = {}
        self.encode_table = {}
        self.list_ids = []
        self.decoded_ids = []
        self.iterations = iterations

    # train need to train on a dict now
    def train(self, input_table: dict):

        for _ in range(self.iterations):
            return_table = self.tokenize(input_table, self.lookup_table, self.encode_table)
            if not return_table:
                print("training stopped")
                break
            input_table = return_table.copy()

        return input_table

    def encode(self, input: str) -> list:
        '''
        How would encode work?
        "I am a hat"
        I need to be able to iterate through the input pairwise and use the encode table to swap it with pairs from the table
        and keep doing it unless no pair is found in the encode table
        '''
        ids = list(bytearray(input, 'UTF-8'))

        # two scan approach
        # first scan: find the rank
        # second scan: apply the ranked pair to all occurences in the pair id
        while True:
            seek = 0
            merged_ids = []
            smallest_id = float('inf')
            # for a single pass, can we collect the merged pairs, sort them based on their rank (smallest id) and then do the merge based on that
            for i in range(len(ids)-1):
                if (ids[i], ids[i+1]) in self.encode_table:
                    id = self.encode_table[(ids[i], ids[i+1])]
                    smallest_id = min(smallest_id, id)
            # if the smallest id doesn't change, we need to stop
            if smallest_id == float('inf'):
                print("No merges left, stopping encoding")
                break
            # second pass for the merge process
            while seek < len(ids):
                if seek < len(ids) - 1 and (ids[seek], ids[seek+1]) in self.encode_table and self.encode_table[(ids[seek], ids[seek+1])] == smallest_id:
                    merged_ids.append(self.encode_table[(ids[seek], ids[seek+1])])
                    seek+=2
                else:
                    merged_ids.append(ids[seek])
                    seek+=1

            ids[:] = merged_ids

        return ids

    # re-write tokenize
    def tokenize(self, token_table: dict, lookup_table, encode_table):
        ordered_token_table  = dict(sorted(token_table.items(), key = lambda item: item[1]))
        ir_table = defaultdict(int)
        # (116, 104, 101): 1
        for k in ordered_token_table.keys():
            for i in range(len(k)-1):
                # weighted frequency calculation for each byte pair
                ir_table[(k[i], k[i+1])]+=ordered_token_table[k]

        # ir_table possess the byte wise most common token
        ordered_ir_table = dict(sorted(ir_table.items(), key = lambda item: item[1]))
        if len(ordered_ir_table) == 0:
            return {}
        merge_candidate = list(ordered_ir_table.keys())[0]

        lookahead = 256
        while lookahead in lookup_table:
            lookahead+=1

        lookup_table[lookahead] = merge_candidate
        merge_id = lookahead

        n_token_table = defaultdict(int)
        for key in token_table.keys():
            itr_key = list(key)
            copy_key = []
            seek = 0
            while seek < len(itr_key):
                if seek < len(itr_key) - 1 and (itr_key[seek], itr_key[seek+1]) == merge_candidate:
                    copy_key.append(merge_id)
                    seek+=2
                else:
                    copy_key.append(itr_key[seek])
                    seek+=1
            n_token_table[tuple(copy_key)] = token_table[key]

        print(n_token_table)
        return n_token_table



    # def tokenize(self, list_ids, lookup_table, encode_table):
    #     # count pairs in the list
    #     freq = defaultdict(int)
    #     # indexing on tuples?
    #     for i in range(len(list_ids)-1):
    #         freq[(list_ids[i], list_ids[i+1])]+=1

    #     freq_c = Counter(freq)
    #     merge_candidate = (freq_c.most_common(1))
    #     if not merge_candidate or merge_candidate[0][1] < 2:
    #         return None, None

    #     # check if 256 is empty or not
    #     lookahead = 256
    #     while lookahead in lookup_table:
    #         lookahead+=1

    #     # assignment to lookup done
    #     lookup_table[lookahead] = list(merge_candidate[0][0])
    #     encode_table[merge_candidate[0][0]] = lookahead
    #     # this id is consumed,
    #     merge_id = lookahead

    #     # let me do something dirty here for the time being, I will create a new list id everytime a merge happen
    #     seek = 0
    #     merged_list_ids = []
    #     while seek < len(list_ids):
    #         if seek < len(list_ids) - 1 and (list_ids[seek], list_ids[seek+1]) == merge_candidate[0][0]:
    #             merged_list_ids.append(merge_id)
    #             seek+=2
    #         else:
    #             merged_list_ids.append(list_ids[seek])
    #             seek+=1

    #     list_ids[:] = merged_list_ids

    def decode(self, encoded_ids: list):
        while True:
            if nothing_to_scan(encoded_ids, self.lookup_table):
                break
            self.decoded_ids = self.internal_decode(encoded_ids, self.lookup_table)

    def internal_decode(self, output_ids, lookup_table):
        '''
        output_ids = [258, 99, 259, 32, 105, 110, 32, 258, 104, 259]
        lookup_table = {256: [116, 104], 257: [256, 101], 258: [257, 32], 259: [97, 116]}

        i = 0
        if nums[i] in lookup_table:
           ids = lookup_table[nums[i]]

        '''

        new_ids = []
        for id in output_ids:
            if id in lookup_table:
                pair = lookup_table[id]
                new_ids.append(pair[0])
                new_ids.append(pair[1])
            else:
                new_ids.append(id)

        output_ids[:] = new_ids
        return output_ids

    '''
    low low low low low
    lower lower widest widest widest
    newest newest newest newest newest newest

    the cat in the hat
    '''
    # i assume we will have a list of string to pretokenize
    def pretokenization(self, input: list) -> dict:
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        corpus_table = defaultdict(int)
        for line in input:
            # line is a string
            tokens = re.finditer(PAT, line)
            for token in tokens:
                corpus_table[tuple(bytearray(token.group(), 'UTF-8'))]+=1

        return corpus_table




def main():
    bpe = BPE(100)
    table = bpe.pretokenization(["the chat in the hat", "cat in the hat", "my luck's hat"])
    input = "the cat in the hat"
    original_ids = list(bytearray(input, 'UTF-8'))
    print(f"original ids: {original_ids}")
    bpe = BPE(100)
    trained_table = bpe.train(table)

    # ids = bpe.encode("the cat in the hat")
    # assert bpe.list_ids == ids
    # print(f"encoded ids: {bpe.list_ids}")

    # bpe.decode(bpe.list_ids)
    # assert original_ids == bpe.decoded_ids

    # ok think about how to verify the output, if we replace each id from the lookup table we should be able to get back to what we originally had

    # import tiktoken
    # enc = tiktoken.get_encoding("gpt2")
    # print(enc.encode("the cat in the hat"))


if __name__ == "__main__":
    main()
