<a id="readme-top"></a>

<p align="right"><b>English</b> | <a href="README.pl.md">Polski</a></p>

<img src="docs/banner.png" alt="Hand gesture recognition: 13 gestures in video, right in 88.3% of cases for 13 people never seen before. A hand drawn from its joints in a box with the answer throw right 0.78" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/hand-gesture-recognition/ci.yml?style=for-the-badge&label=tests&color=1e2648)](https://github.com/kkkaxia/hand-gesture-recognition/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![License: MIT](https://img.shields.io/badge/license-MIT-b5470f?style=for-the-badge)](LICENSE)

# Hand gesture recognition

A network watches a short video and names one of 13 hand gestures. For 13 people it has never seen it is right in **88.3%** of 1101 cases.
The 95% interval, counted by drawing the people again, is 83.4% to 92.6%. Always naming the most common gesture gives 24.1%.

<img src="docs/gestures.gif" alt="A moving hand drawn from 21 points, next to it the three likeliest answers of the network after every frame. Throw left, zoom in and open twice end with the right answer. A double click with two fingers ends with a wrong one, a single click" width="100%">

The network watches the video. The hand here is drawn from points found by MediaPipe, because the recordings with people are not published.

[Results](#results) | [Mirrored gestures](#a-throw-to-the-left-in-a-mirror) | [Mistakes found](#mistakes-found-while-rewriting) | [Run it](#run-it) | [Structure](#structure)

<img src="docs/figures/gestures.png" alt="Thirteen gestures drawn as hand bones with the path of the index finger: pointing, clicks, throws in four directions, opening the hand, zooming" width="100%">

## Results

| Method | Right answers | 95% interval |
|---|---:|---:|
| **video network, one run** | **88.3%** | **83.4% to 92.6%** |
| light network on 21 hand points, mean of 5 runs | 88.8% | 84.2% to 92.7% |
| mean of the answers of these two networks, first run of each | 91.1% | 86.7% to 94.5% |
| guess from the length of the gesture | 27.6% | |
| most common gesture | 24.1% | |
| published: ResNet-50, C3D, ResNeXt-101 on video | 73.1%, 77.75%, 83.59% | |
| published: ResNeXt-101 on video and optical flow | 86.32% | |

The interval comes from drawing the 13 people again, not single gestures, because gestures of one person are alike. The video network is a 3D
ResNet-18. It learned on 30 people, seven others chose the best epoch, and the test was opened once, with all the settings written down before.

The [published numbers](https://gibranbenitez.github.io/IPN_Hand/Results) use the same official lists: 37 people to learn from and the same 13
people and 1101 gestures in the test. The two best ones, 83.59% and 86.32%, lie inside the interval above, and the tests differ, so this is
not a claim of a better result. In the [public code of the authors](https://github.com/GibranBenitez/IPN-hand) the test takes 32 neighbouring
frames from the middle of a gesture, about one second. Here 32 frames are spread over the whole gesture, and 95% of the test gestures are
longer than 32 frames. The script there is for the network with optical flow, so for the other rows this is not certain. Those networks also started from Jester, a set of gestures,
and this one from Kinetics-400, a set of everyday actions.

It was decided before the test that the mean of the two networks is not the main result. With the other four runs on hand points it is 90.3% to 91.5%.

<img src="docs/figures/people.png" alt="Accuracy for each of the 13 people, two dots per person: the video network from 73.8% to 96.5%, hand points from 67.9% to 99.1%" width="100%">

The light network has 0.33 million parameters instead of 33.2 million. It answers in under 1 ms, but finding the hand in 32 frames takes about
230 ms on the processor of an Apple M5. The video network needs 42 ms on its graphics unit. The difference in accuracy between the two is within
noise. Tables for every gesture and person are in [`results/README.md`](results/README.md).

A test on new people matters. When the light network was checked on clips of people it had already seen, it got 93.4%, and on new people
88.2% (mean of five random splits of the 37 training people).

## A throw to the left in a mirror

During training every clip is changed at random: cropped, recoloured, mirrored. The first version made two mistakes here. It drew the
changes again for every frame, so about half of the frames in one clip were mirrored. It also kept the label, although a throw to the left
becomes a throw to the right in a mirror. To see what this costs, the same networks were trained with the mistakes put back.

<img src="docs/figures/mistakes.png" alt="Bars for three ways of changing training clips. Video network: 88.3%, 89.9% with a kept label, 77.1% with every frame changed on its own. Hand points: 88.8%, 88.1%, 87.9%" width="100%">

- **Every frame on its own**, with the label kept as in the first version, costs the video network 11.2 points (95% interval 7.9 to 14.1,
  one run of each variant). Both networks had 8 epochs and frozen first layers. The first version trained all the layers for 20 epochs, so
  77.1% is not its accuracy, and the cost there could be different.
- **The wrong label alone** makes no measurable difference for the video network: 1.6 points in favour of the mistake, which is within noise,
  also one run.
- For hand points, with five runs of each variant, the wrong label costs 5.8 points on the throws to the sides (0.8 to 12.7). On all gestures
  the difference is within noise.

The wrong label costs less than expected because nearly everybody in the recordings uses the right hand. A mirrored clip shows a left hand, and
a network trained with the wrong label learns to turn the direction round for left hands. The [notebook](notebooks/tour.ipynb) shows this on
hand points: for the only left-handed person among the seven validation people, such a network swaps the two throws.

## Mistakes found while rewriting

The costs are measured on the 1101 test gestures, the numbering of frames on recordings of the 37 training people.

| First version | Effect | Now |
|---|---|---|
| random changes drawn again for every frame | 77.1% instead of 88.3%, one run each, both in the new training | one draw per clip |
| a mirrored throw keeps its label | within noise on video, 5.8 points on the side throws with hand points | left and right change places |
| the best epoch chosen on the test people | the result is too optimistic for new people | chosen on 7 training people |
| the list counts frames from 1, OpenCV from 0 | start one frame late in 418 of 421 gestures from 20 recordings | one is subtracted |
| one way of counting frames for all recordings | 4 recordings count differently: 65 of 84 gestures cut 44 or 45 frames too early | read from the list of every recording |
| pictures normalised for ImageNet | not measured | values of Kinetics-400 |
| a frame that cannot be read goes to `cvtColor` as a wrong type | training stops while loading a clip | all frames of a gesture are in one file, checked before training |

## Run it

```bash
git clone https://github.com/kkkaxia/hand-gesture-recognition.git
cd hand-gesture-recognition
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,train]"
python -m gestures report
```

`report` counts all the numbers above from the saved answers and draws the figures. `python -m gestures train-points` trains the light network
on the hand points from `data/`. Neither needs the videos.

The recordings and the trained weights are not in the repository. To train the video network, put the 5 GB of recordings from
[IPN Hand](https://gibranbenitez.github.io/IPN_Hand/) in `data/videos/`
and make a second environment, because MediaPipe brings its own OpenCV:

```bash
python3 -m venv .venv-video && source .venv-video/bin/activate
pip install -e ".[video]"
python -m gestures prepare
python -m gestures train --run clip --seed 0    # about 50 minutes on an Apple M5, continues after a break
python -m gestures live                         # camera, not tested
```

Tests: `pytest`. They count the results again from the saved answers and check the rest on small made-up videos.

## Structure

```text
src/gestures/
  annotations.py   lists of gestures, people in training, validation and test
  prepare.py       frames and hand points from the videos
  clips.py         random changes of a clip
  network.py       3D ResNet-18, 3D convolution computed as a 2D one
  training.py      one epoch at a time, can be interrupted
  points.py        light network on hand points
  metrics.py       accuracy, intervals drawn over people
  report.py        numbers, with page.py, figures.py and replay.py for tables, figures and the animation
  live.py          camera
data/              lists of gestures, hand points, source and licence
results/           every answer for the test people, training history, summary
notebooks/         mirrored gestures step by step
tests/             made-up videos and tables with known answers
```

## Limitations

- The network has no answer "no gesture". It was tested on gestures cut out by hand, so in a live view it would name movements that mean nothing.
- `live` was not run with a camera.
- In 11 recordings, 8 of them in the test, the list of gestures ends 6 to 133 frames before the end of the file, so the gestures may be cut in the
  wrong place. They stay in the main result. Without them the accuracy is 90.8%. The rule written down before the test left out 6 of them and gives
  90.7%. It was corrected after the test, when two of these recordings turned out to be recognised only half of the time.
- 13 people are few. The result for a single person goes from 73.8% to 96.5%, and the interval above shows only this part of the uncertainty.
- The first layers of the video network are frozen, and it was trained for 8 epochs. Longer training of all the layers may give more.

## About

Part of an engineering thesis at Lublin University of Technology, autumn 2025: a pair project, an application that controls sound with gestures.
Only the recognition is here. The first version is in the [history](https://github.com/kkkaxia/hand-gesture-recognition/commits/main), the code
was rewritten in December 2026.

Data: [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/) by G. Benitez-Garcia, J. Olivares-Mercado, G. Sanchez-Perez and K. Yanai, ICPR 2020,
CC BY 4.0. The lists of gestures and the hand points in `data/` have the same license, the MIT license covers only the code. Details are in
[`data/README.md`](data/README.md).

Contact: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">back to top</a>)</p>
