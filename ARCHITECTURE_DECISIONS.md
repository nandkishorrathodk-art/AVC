# Architecture Decisions

## Locked north star

Build one sovereign, single-pass Pure-RGB streaming VLA for desktop control. The
owner's north star overrides the optional System 1 / System 2 split described in
`C:\Users\nandk\Downloads\Ace Pure-RGB VLA Roadmap.md` lines 93–104: no split
brains, DOM, accessibility tree, OCR, or external cloud/API dependency. Keep
legacy components isolated until their active-path dependencies are verified;
do not remove them as part of this decision.

“Single-pass” describes the normal per-observation policy call, not a claim that
the full desktop loop currently meets real-time latency. The `<350 ms` target is
unmet by measured production 3B runs. Local inference requires model weights and
a trained AVCS checkpoint that are not bundled in this repository. See
[`docs/VLA_MODEL_GUIDE.md`](docs/VLA_MODEL_GUIDE.md) for model, memory,
generation, and checkpoint scope.
