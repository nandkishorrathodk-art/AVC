# Stage 2 inference wiring status

## Conditional `type_text` burst

The single-pass model selects the action first. Only a selected `type_text`
action invokes the optional burst decoder; all other actions skip it without
calling the decoder. Output is bounded to 256 characters and rejects empty,
non-string, overlong, or control-character payloads. A missing decoder or any
decoder error returns no payload, so callers must fail closed rather than type
an empty or guessed value.

The callback is an integration seam, not a bundled language decoder. Keep it
local and inside the sovereign VLA runtime. The current OpenVINO bundle has no
`lm_head` or incremental KV-cache export, so its manifest marks text bursts as
unavailable. A future CPU-only export needs `lm_head.xml`, a language model
step graph that accepts and returns KV cache, compatible token embeddings, and
the checkpoint tokenizer. Then measure burst quality and per-step latency
before enabling it for actuation. No cloud fallback is permitted.

## Sequence-level ShowUI pruning

When explicitly enabled, the pruner selects visual tokens before LM prefill.
The complete original multimodal RoPE positions are computed first; retained
image tokens preserve raster order and their original position IDs, while all
text tokens remain in order. Pointer probabilities map back onto the original
visual grid for coordinate decoding. Padding is removed from each active
sequence and re-added only when batching requires it.

Pruning remains off by default. The current Stage 2 checkpoint has no trained
sequence-level `token_pruner` weights, so production engine construction rejects
the option before OpenVINO compilation. The existing ShowUI module is not
trained by the pointer loss: top-k selection is discrete, and the 3B prefill
compressor is a different shape/position contract than the older 512-dimensional
training helper. A dedicated training objective and retained-target validation
are still required. Do not treat an initialized pruner or a successful mechanics
dry-run as model validation.

## Gate to enable

1. Train and save the sequence-level pruner with the 3B visual feature width.
2. Verify target-region and pointer accuracy against the unpruned baseline on
   held-out real desktop and Showdown frames at multiple resolutions.
3. Measure prefill latency, peak RAM, and output parity on CPU and Intel GPU.
4. Enable it only after the accuracy floor and resource budget pass.
