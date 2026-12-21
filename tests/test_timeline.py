from backend.comfy_runner import h3_continuation_frame_count, h3_frame_count


def test_h3_frame_count_uses_model_lattice():
    frames = h3_frame_count(12.0)
    assert frames == 294
    assert (frames - 5) % 17 == 0


def test_continuation_reserves_overlap_beyond_content_time():
    frames = h3_continuation_frame_count(12.0, 39)
    assert frames == 328
    assert frames - 39 >= 12 * 24
    assert (frames - 5) % 17 == 0

