# Full-duplex control: implementation boundary

Target: keep RGB capture and transport running while the user supplies a new
instruction or STOP, and while the single-pass action policy is computing.
Full duplex describes concurrent transport and interruption; it does not imply
native audio understanding, chain-of-thought generation, or a measured speedup.

## H.264 server controls

`/ws/stream` receives JSON controls on the same WebSocket as binary H.264 frames:

```json
{"type":"config","instruction":"Open the practice folder"}
```

A changed instruction increments a connection-local revision and discards queued
work. In-flight results from older revisions become unauthorized WAIT responses,
including when the goal changes A -> B -> A. The revision is checked again under
the send lock. Inference is allowed to finish; this does not cancel a GPU kernel.

```json
{"type":"stop"}
```

STOP invalidates pending work and pauses new inference. Video packets are still
decoded to maintain H.264 reference continuity. They receive unauthorized WAIT
responses. Only a config carrying an explicit instruction resumes inference;
ordinary frame headers and dimension-only config messages cannot resume it.

## Remaining requirements before claiming end-to-end full duplex

- Client-side instruction revisions must invalidate queued and already-delivered
  proposals, and prevent delayed old frame headers from overriding new controls.
- Every local input dispatch must check the current revision and STOP latch.
  Pointer trajectories, dragging, scrolling, and typing need interruptible motor
  boundaries with key/button release on cancellation. Server acknowledgement
  alone cannot retract input already sent to Windows.
- Session memory needs a defined goal-change policy; stale inference can still
  update model memory even when its action response is suppressed.
- The JPEG compatibility endpoint needs equivalent control semantics.
- Microphone capture, streaming speech recognition, audio playback and barge-in
  are not supplied by this patch. The active 3B VLA is not a native audio model.
- Measure live Windows capture-to-action and user-interrupt-to-last-input P50,
  P95 and P99, including WAN, stalled inference, reconnects and queued input.
  CPU protocol tests are not measurements of real desktop performance.

Pure-RGB observation, explicit capability grants, finite peak probability >=0.75,
and distinct `click`/`left_click` grants remain mandatory at local execution.

## Verification

`tests/test_stream_goal_revision.py` blocks a fake inference handler while the
real WebSocket receives new controls. Before the revision fence, both goal-change
cases delivered the old authorized click. With the fix, they deliver WAIT. The
STOP test also checks paused frames and explicit resume. No trained-model or GPU
performance claim is made by these tests.
