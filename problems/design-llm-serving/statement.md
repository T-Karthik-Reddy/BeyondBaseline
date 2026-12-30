# Serving an LLM Chat Product on GPUs

You run an open 8B-parameter model for a chat product. Find out how many GPUs the peak needs, and whether **memory** or **speed** sets that number.

## Traffic

- `2,592,000` requests per day (`86,400` seconds per day). The peak is `4×` the average.
- An average request has `1,500` input tokens and `500` output tokens.
- An average request stays on a GPU for `13` seconds.

## Model

- `8` billion parameters at `2` bytes each.
- `32` layers, `8` key/value heads per layer, `128` dimensions per head. Keys and values are stored at `2` bytes per number.

## GPU

- `80 GB` of memory, of which the server may use `90%`. The weights and `4 GB` of working memory must fit in that share. The KV-cache gets the rest.
- One GPU generates `5,000` output tokens per second across all its requests. This figure already includes the time spent reading prompts.
- `$2.50` per GPU-hour.

## Assumptions

- Use decimal units (`1 GB = 10⁹ bytes`).
- Reserve KV-cache for the full `2,000` tokens of each request.
- GPUs for the peak run all day. Do not add spare machines.

Fill in the six fields, then answer the question about long prompts.
