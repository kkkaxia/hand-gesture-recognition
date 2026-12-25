"""The video part on small made-up clips, without the data set."""

import struct

import numpy as np
import pytest

torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

from gestures import clips, live, network, prepare, training  # noqa: E402
from gestures.annotations import FRAMES, Gesture, frame_numbers  # noqa: E402
from gestures.labels import CODES, INDEX  # noqa: E402

LEFT, RIGHT = INDEX["G05"], INDEX["G06"]


@pytest.fixture
def video(tmp_path):
    """Frame k (counted from 0) has brightness 4k."""
    path = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for k in range(60):
        writer.write(np.full((48, 64, 3), 4 * k, np.uint8))
    writer.release()
    return path


def lose_frames(source, target, lost):
    """Copy an AVI file, leaving an empty chunk in place of some pictures, as a camera that is too slow does."""
    data = source.read_bytes()
    movi = data.index(b"movi")
    end = movi - 4 + struct.unpack("<I", data[movi - 4 : movi])[0] + 4
    chunks, at = [], movi + 4
    while at < end:
        name, size = data[at : at + 4], struct.unpack("<I", data[at + 4 : at + 8])[0]
        if name == b"00dc":
            chunks.append(b"" if len(chunks) in lost else data[at + 8 : at + 8 + size])
        at += 8 + size + size % 2
    body, index = b"movi", b""
    for chunk in chunks:
        index += b"00dc" + struct.pack("<III", 16, len(body), len(chunk))
        body += b"00dc" + struct.pack("<I", len(chunk)) + chunk + b"\0" * (len(chunk) % 2)
    tail = b"LIST" + struct.pack("<I", len(body)) + body + b"idx1" + struct.pack("<I", len(index)) + index
    whole = data[8 : movi - 8] + tail
    target.write_bytes(b"RIFF" + struct.pack("<I", len(whole)) + whole)
    return target


def number(frame):
    return round(float(frame.mean()) / 4)


def test_the_right_frames_are_read(video):
    gesture = Gesture("video", 0, start=11, end=42)
    frames = prepare.read_frames(video, set(frame_numbers(gesture).tolist()), last=60)
    assert [number(frames[n]) for n in frame_numbers(gesture)] == list(range(10, 42))


def test_first_version_was_one_frame_late(video):
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 11)  # start_frame of the list passed on unchanged
    assert number(capture.read()[1]) == 11  # the eleventh frame has number 10


def test_lost_frames_do_not_move_the_later_ones():
    times = np.array([0, 1, 3, 4, 7])  # frames 2, 5 and 6 were lost by the camera
    assert prepare.pictures_for(times, np.arange(9)).tolist() == [0, 1, 1, 2, 3, 3, 3, 4, 4]


def test_frames_are_found_by_time_in_a_video_with_lost_frames(video, tmp_path):
    lost = {5, 6, 7, 20, 41}
    broken = lose_frames(video, tmp_path / "broken.avi", lost)
    assert prepare.frame_times(broken).tolist() == [k for k in range(60) if k not in lost]
    frames = prepare.read_frames(broken, {4, 6, 8, 20, 50}, last=60)
    assert {n: number(f) for n, f in frames.items()} == {4: 4, 6: 4, 8: 8, 20: 19, 50: 50}


def test_numbering_is_decided_from_the_recording_and_its_list():
    assert prepare.numbering(pictures=100, length=100, last=100) == "nothing lost"
    assert prepare.numbering(pictures=95, length=100, last=95) == "by picture"
    assert prepare.numbering(pictures=95, length=100, last=100) == "by time"
    assert prepare.numbering(pictures=95, length=100, last=90) == "not confirmed"
    assert prepare.numbering(pictures=100, length=100, last=90) == "not confirmed"


def test_frames_are_counted_when_the_list_counts_pictures(video, tmp_path):
    broken = lose_frames(video, tmp_path / "broken.avi", {5, 6, 7, 20, 41})  # 55 pictures left out of 60
    by_time, by_count = prepare.read_frames(broken, {4, 30}, last=60), prepare.read_frames(broken, {4, 30}, last=55)
    assert [number(f) for f in by_time.values()] == [4, 30]
    assert [number(f) for f in by_count.values()] == [4, 34]


def test_time_of_every_picture(video):
    assert prepare.frame_times(video).tolist() == list(range(60))


def test_frames_after_the_end_repeat_the_last_one(video):
    frames = prepare.read_frames(video, {58, 59, 60, 61}, last=60)
    assert [number(frames[n]) for n in (58, 59, 60, 61)] == [58, 59, 59, 59]


def test_strip_keeps_order_and_colours(tmp_path):
    frames = [np.full((prepare.HEIGHT, prepare.WIDTH, 3), (10, 6 * k, 200), np.uint8) for k in range(FRAMES)]
    prepare.save_strip(tmp_path / "clip.jpg", frames)
    strip = prepare.load_strip(tmp_path / "clip.jpg")
    assert strip.shape == (FRAMES, prepare.HEIGHT, prepare.WIDTH, 3)
    middle = strip[:, 64, 85].astype(int)  # RGB, the frames were BGR
    assert np.abs(middle - [[200, 6 * k, 10] for k in range(FRAMES)]).max() <= 4


def ramp():
    """32 equal frames, dark on the left and bright on the right."""
    return torch.linspace(0.3, 0.6, 171).expand(FRAMES, 3, 128, 171).clone()


def bright_side(frames):
    return ["right" if f[..., -20:].mean() > f[..., :20].mean() else "left" for f in frames]


def test_one_change_for_the_whole_clip():
    out, _ = clips.augment(ramp(), 0, "clip", np.random.default_rng(1))
    assert out.shape == (FRAMES, 3, 112, 112)
    assert torch.equal(out, out[:1].expand_as(out))


def test_first_version_mirrored_single_frames():
    out, _ = clips.augment(ramp(), 0, "frame", np.random.default_rng(1))
    assert set(bright_side(out)) == {"left", "right"}


def test_label_follows_the_mirror():
    for seed in range(20):
        out, label = clips.augment(ramp(), LEFT, "clip", np.random.default_rng(seed))
        assert label == (RIGHT if bright_side(out[:1]) == ["left"] else LEFT)
        assert clips.augment(ramp(), LEFT, "label", np.random.default_rng(seed))[1] == LEFT


def test_folded_convolution_gives_the_same_numbers():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 9, 12, 12)
    for stride in ((1, 1, 1), (2, 2, 2), (1, 2, 2)):
        plain = torch.nn.Conv3d(4, 6, 3, stride=stride, padding=1, bias=False)
        folded = network.fold(torch.nn.Sequential(plain))
        expected = torch.nn.functional.conv3d(x, plain.weight, stride=stride, padding=1)
        assert torch.allclose(folded(x), expected, atol=1e-5)
        weight = plain.weight.detach().requires_grad_()
        torch.nn.functional.conv3d(x, weight, stride=stride, padding=1).square().sum().backward()
        folded(x).square().sum().backward()
        assert torch.allclose(plain.weight.grad, weight.grad, rtol=1e-3, atol=1e-3)


class Made(torch.utils.data.Dataset):
    """Random clips, small enough for a processor."""

    epoch = 0

    def __init__(self, count):
        self.x = torch.randn(count, 3, 8, 32, 32, generator=torch.Generator().manual_seed(count))
        self.y = [i % len(CODES) for i in range(count)]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_run(folder):
    torch.manual_seed(0)
    settings = training.Settings(epochs=2, batch=4, warmup=1)
    return training.Run(folder, network.GestureNet(pretrained=False), settings, 0, torch.device("cpu"))


def test_a_training_step_changes_only_the_free_layers(tmp_path):
    run = make_run(tmp_path)
    before = {k: v.clone() for k, v in run.model.state_dict().items()}
    run.step(Made(8), Made(4), np.arange(4), workers=0)
    changed = {k.split(".")[1] for k, v in run.model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed == {"layer2", "layer3", "layer4", "fc"}


def test_an_interrupted_run_ends_with_the_same_numbers(tmp_path):
    whole = make_run(tmp_path / "whole")
    for _ in range(2):
        whole.step(Made(8), Made(4), np.arange(4), workers=0)
    make_run(tmp_path / "parts").step(Made(8), Made(4), np.arange(4), workers=0)
    second = make_run(tmp_path / "parts")
    second.resume()
    second.step(Made(8), Made(4), np.arange(4), workers=0)
    for a, b in zip(whole.history, second.history, strict=True):
        assert a["train_loss"] == pytest.approx(b["train_loss"], abs=1e-5)
        assert a["validation_loss"] == pytest.approx(b["validation_loss"], abs=1e-5)


def test_camera_window_equals_a_prepared_clip(tmp_path):
    """The same frames must reach the network in the same form from a file and from the camera."""
    ramp = np.linspace(0, 250, 640).astype(np.uint8)
    frames = [
        np.dstack([np.tile(ramp, (480, 1)), np.full((480, 640), 3 * k), np.full((480, 640), 90)]) for k in range(64)
    ]
    frames = [f.astype(np.uint8) for f in frames]
    gesture = Gesture("video", 0, start=1, end=64)
    prepare.save_strip(tmp_path / "clips" / f"{gesture.clip}.jpg", [frames[n] for n in frame_numbers(gesture)])
    from_file, _ = clips.Clips(tmp_path, [gesture])[0]
    assert (live.window_input(frames)[0] - from_file).abs().max() < 0.12  # about 6 levels of 255, lost by JPEG


def test_uncertain_answers_are_not_shown():
    frames = [np.zeros((48, 64, 3), np.uint8)] * live.WINDOW
    scores = torch.zeros(1, len(CODES))
    assert live.answer(lambda x: scores, frames, torch.device("cpu")) == ""
    scores[0, LEFT] = 9
    assert live.answer(lambda x: scores, frames, torch.device("cpu")).startswith("throw left")
