## Hint 1: KV-cache memory
Each token stores one key and one value vector, in every layer and for every key/value head: `2 × layers × heads × head_dim × bytes`. That is 131,072 bytes per token here. Multiply by the tokens of a full request.

## Hint 2: Requests at the same time
Two different numbers matter. One is how many requests **fit** on a GPU: free memory divided by memory per request. The other is how many are **active** at the peak: arrival rate times the time each one stays (Little's law).

## Hint 3: GPU count
Calculate the GPUs needed for memory (`active / fit`) and for speed (`peak output tokens per second / 5,000`). Round both up and take the larger one.
