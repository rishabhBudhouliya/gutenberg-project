## memray observations

1. result.append(text.strip()) -- at the time of reading a book, this step is consuming a lot of memory allocations
2. sorted within the tokenize() function is also consuming significant memory
3.


# next steps
1. Take a look at the BPE implementation
2. Read the https://github.com/marta1994/efficient_bpe_explanation to get a concrete/supporting evidence
3. Implement algorithmic implementations



Goal 1:
Re-write the vocabulary to represented seeded characters + value should be byte instead of an integer

1. Store bytes in vocab instead of integers -- we eventually always need the bytes (no reason to store integers)
2. Why not keep the vocab flattened?
3. sometimes, through thinking about the access patterns, you get to know more about the shape of your data


Goal 2:
Time complexity analysis for the algorithm
(think about both runtime and space complexity)

2.1) Train phase

- Outer loop is dictated by iterations (a constant)
- cost(train_single_step): 
1. for each invocation, it constructs a byte pair frequency table (means it goes through the entire sample space) - O(n) for the input token table traversal
2. finding the merge candidate means O(n) where n is the all the pairs
3. scratchpad table is a reduced set of the token table (slowly being chipped away one merge candidate swap at a time) - space complexity: O(n-number of merges) 


2.2) Encoding phase
