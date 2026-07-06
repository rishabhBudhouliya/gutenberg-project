from collections import defaultdict, Counter
from select import kevent
from unicodedata import lookup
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

    def train(self, input: str):
        ids = bytearray(input, 'UTF-8')
        self.list_ids = list(ids)
        for _ in range(self.iterations):
            self.tokenize(self.list_ids, self.lookup_table, self.encode_table)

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




    def tokenize(self, list_ids, lookup_table, encode_table):
        # count pairs in the list
        freq = defaultdict(int)
        # indexing on tuples?
        for i in range(len(list_ids)-1):
            freq[(list_ids[i], list_ids[i+1])]+=1

        freq_c = Counter(freq)
        merge_candidate = (freq_c.most_common(1))
        if not merge_candidate or merge_candidate[0][1] < 2:
            return None, None

        # check if 256 is empty or not
        lookahead = 256
        while lookahead in lookup_table:
            lookahead+=1

        # assignment to lookup done
        lookup_table[lookahead] = list(merge_candidate[0][0])
        encode_table[merge_candidate[0][0]] = lookahead
        # this id is consumed,
        merge_id = lookahead

        # let me do something dirty here for the time being, I will create a new list id everytime a merge happen
        seek = 0
        merged_list_ids = []
        while seek < len(list_ids):
            if seek < len(list_ids) - 1 and (list_ids[seek], list_ids[seek+1]) == merge_candidate[0][0]:
                merged_list_ids.append(merge_id)
                seek+=2
            else:
                merged_list_ids.append(list_ids[seek])
                seek+=1

        list_ids[:] = merged_list_ids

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

def main():
    input = "the cat in the hat"
    original_ids = list(bytearray(input, 'UTF-8'))
    bpe = BPE(100)
    bpe.train(input)

    ids = bpe.encode("the cat in the hat")
    if bpe.list_ids == ids:
        print("encoding logic is fine!")

    bpe.decode(bpe.list_ids)
    if original_ids == bpe.decoded_ids:
        print("Tokenization works!")
    else:
        print("A BIG NOPE")


    # ok think about how to verify the output, if we replace each id from the lookup table we should be able to get back to what we originally had

    # import tiktoken
    # enc = tiktoken.get_encoding("gpt2")
    # print(enc.encode("the cat in the hat"))


if __name__ == "__main__":
    main()
