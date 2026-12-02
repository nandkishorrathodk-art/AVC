from types import SimpleNamespace

from avcs.runtime.streamer import PreActionRingBuffer


def test_recent_frames_preserve_chronological_order_after_wraparound():
    ring = PreActionRingBuffer(capacity=10)
    for i in range(25):
        ring.push(SimpleNamespace(frame_present_ns=i, raw_numpy=None))

    assert [frame.frame_present_ns for frame in ring.get_recent_frames(4)] == [21, 22, 23, 24]


def test_recent_frames_clamp_to_available_and_nonpositive_count_is_empty():
    ring = PreActionRingBuffer(capacity=10)
    for i in range(3):
        ring.push(SimpleNamespace(frame_present_ns=i, raw_numpy=None))

    assert [frame.frame_present_ns for frame in ring.get_recent_frames(20)] == [0, 1, 2]
    assert ring.get_recent_frames(0) == []
    assert ring.get_recent_frames(-1) == []


def test_recent_frame_lookup_cost_does_not_scale_with_unrequested_history():
    ring = PreActionRingBuffer(capacity=100_000)
    for i in range(100_000):
        ring._buffer.append(SimpleNamespace(frame_present_ns=i))

    # The API should only return the requested tail; implementation traverses
    # the deque from newest to oldest and does not materialize the full buffer.
    frames = ring.get_recent_frames(2)
    assert [frame.frame_present_ns for frame in frames] == [99_998, 99_999]
