# Data

The videos come from [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/), published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> G. Benitez-Garcia, J. Olivares-Mercado, G. Sanchez-Perez, K. Yanai, *IPN Hand: A Video Dataset and Benchmark for Real-Time
> Continuous Hand Gesture Recognition*, ICPR 2020, [arXiv:2005.02134](https://arxiv.org/abs/2005.02134)

50 people recorded four videos each, 640x480 pixels and about 30 frames per second. In every video a person performs 21 to 23 gestures.

| File | What it is | Changed |
|---|---|---|
| `annotations/Annot_TrainList.txt`, `Annot_TestList.txt` | video, gesture, first and last frame, counted from 1 | no |
| `annotations/classIdx.txt` | codes of the gestures, `D0X` is the time between gestures | no |
| `points.npz` | 21 hand points in 32 frames of every gesture, found with MediaPipe Hand Landmarker (Apache-2.0) | made here from the videos |

The files in this folder are under CC BY 4.0, like the data set. The MIT license of the repository covers only the code.
[`SHA256SUMS`](SHA256SUMS) has their checksums: `shasum -a 256 -c SHA256SUMS`.

**The videos, their frames and faces are not in this repository.** They take 5 GB and can be downloaded from the page of the data set. Put
the `.avi` files into `data/videos/`.

`points.npz` has only positions of finger joints, so the light method can be trained without the videos. `gestures.points.unpack` reads it.

Half of the recordings have fewer pictures than their length suggests, because the camera lost frames. The lists number the frames by time, so
a lost frame keeps its number. The four recordings of one person, `1CM1_4_R_#229` to `#232`, are different: there the lists count the pictures
in the file. The last number of the list shows which way was used, and `prepare` reads it from there.

In 11 recordings the last number fits neither way: the list ends 6 to 133 frames before the end of the file. They are read by time, and
[`results/README.md`](../results/README.md) gives the accuracy without them. `results/recordings.json` has the numbers, written by
`python -m gestures check-recordings`.
