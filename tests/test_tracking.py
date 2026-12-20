from counter import ZoneCounter
from detector import Detection, ObjectTracker


def det(cx, cy, cls="car", cid=2):
    return Detection(bbox=(cx - 10, cy - 10, cx + 10, cy + 10), class_name=cls, confidence=0.9, class_id=cid)


def test_new_objects_get_fresh_ids():
    t = ObjectTracker()
    out = t.update([det(50, 50), det(300, 300)])
    assert [d.track_id for d in out] == [0, 1]


def test_id_follows_a_moving_object():
    t = ObjectTracker()
    t.update([det(50, 50), det(300, 300)])
    out = t.update([det(305, 310), det(60, 55)])   # order swapped, both moved a little
    assert [d.track_id for d in out] == [1, 0]


def test_far_jump_is_a_new_object():
    t = ObjectTracker()
    t.update([det(50, 50)])
    out = t.update([det(400, 400)])                # 495 px away, beyond the 100 px limit
    assert out[0].track_id == 1


def test_class_change_is_a_new_object():
    t = ObjectTracker()
    t.update([det(50, 50, "car", 2)])
    out = t.update([det(52, 52, "person", 0)])
    assert out[0].track_id == 1


def test_object_dropped_after_max_disappeared():
    t = ObjectTracker(max_disappeared=2)
    t.update([det(50, 50)])
    for _ in range(3):
        t.update([])
    assert t.objects == {}


def test_line_counts_each_direction_once():
    zc = ZoneCounter(frame_height=100, line_y_ratio=0.5)   # line at y = 50
    down = [det(10, 40), det(10, 60), det(10, 40), det(10, 60)]  # crosses, returns, crosses again
    for i, d in enumerate(down):
        d.track_id = 7
        zc.update([d])
    up = det(80, 70); up.track_id = 8
    zc.update([up])
    up2 = det(80, 30); up2.track_id = 8
    zc.update([up2])
    assert zc.get_total_counts() == (1, 1)          # track 7 counted once, track 8 once
    assert zc.get_class_counts()["car"] == {"in": 1, "out": 1}


def test_untracked_detections_are_ignored():
    zc = ZoneCounter(frame_height=100)
    assert zc.update([det(10, 10), det(10, 90)]) == (0, 0)
