# Stage 2 inference wiring status

## Conditional `type_text` burst

The single-pass model selects the action first. Only a selected `type_text`
action invokes the optional burst decoder; all other actions skip it without
calling the decoder. Output is bounded to 256 characters and rejects empty,
non-string, overlong, or control-character payloads. A missing decoder or any
decoder error returns no payload, so callers must fail closed rather than type
an empty or guessed value.

The optional callback is an integration seam; the default PyTorch path reuses
the same local language model. That decoder is CPU-only and requires a quoted
literal of at most 256 characters immediately associated with an explicit
`type`, `enter`, `write`, `input`, `insert`, or `paste` instruction (for example,
`type "Quarterly plan" into the title field`). A quoted phrase elsewhere in the
instruction is not treated as typing intent; ambiguous, empty, or overlong
literals fail closed. The local generation is accepted only if it exactly
matches the requested literal. Missing literals, non-CPU placement, unavailable
decoding, or any mismatch produce no payload. Non-typing actions make zero
decoder calls. It does not infer text from screen pixels; such visual reading
remains unsupported without a locally-trained visual-conditioned decoder.
Invalid tokenizer IDs, an empty or malformed generated continuation, and
non-string decoded output are rejected.
Missing instruction or row context fails before calling the decoder. No cloud
fallback is permitted. Pointer context must be a non-empty, finite CPU row;
malformed, non-finite, or non-CPU context is rejected before invoking even a
custom decoder callback.

The current OpenVINO bundle has no `lm_head` or incremental KV-cache export,
so its manifest marks text bursts as unavailable. A future CPU-only export needs
`lm_head.xml`, a language model step graph that accepts and returns KV cache,
compatible token embeddings, and the checkpoint tokenizer. Measure burst
quality and per-step latency before enabling it for actuation.

The experimental PyTorch decoder is also narrower than a general screen-reading
typing feature: it receives the instruction text, while its pointer-state
argument is unused and it is not conditioned on the RGB frame. It can only be
trusted for literal text specified in the instruction. Typing text inferred
from screen pixels requires a local visual-conditioned decoder; OCR or an
external API is outside the architecture.

## Sequence-level ShowUI pruning

When explicitly enabled, the pruner selects visual tokens before LM prefill.
The complete original multimodal RoPE positions are computed first; retained
image tokens preserve raster order and their original position IDs, while all
text tokens remain in order. Pointer probabilities map back onto the original
visual grid for coordinate decoding. Padding is removed from each active
sequence and re-added only when batching requires it.

Pruning remains off by default. Production engine construction rejects the
option unless trained sequence-level `token_pruner` weights load. The trainer
has a dedicated salience objective (including target-region retention) and
position-preserving sequence compression. Training and inference must provide
the same cursor signal: it boosts nearby token scores, so omitting it during
training changes the selected sequence. A regression test now checks identical
kept indices on the same features/cursor in both modes. These mechanics and a
nonzero training loss do not establish quality; held-out retention and pointer
parity gates are still required before enabling pruning.

## Gate to enable

1. Train and save the sequence-level pruner with the 3B visual feature width.
2. Verify target-region and pointer accuracy against the unpruned baseline on
   held-out real desktop and Showdown frames at multiple resolutions.
3. Measure prefill latency, peak RAM, and output parity on CPU and Intel GPU.
4. Enable it only after the accuracy floor and resource budget pass.
