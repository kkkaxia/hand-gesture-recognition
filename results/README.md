# Results

Written by `python -m gestures report` from the answers in [`test_predictions.csv`](test_predictions.csv).
The tests count them again.

All numbers are for 1101 gestures of 13 people who are in no training or validation
clip. An interval holds 95% of 10 000 results counted after drawing the people again. It says how much the result
depends on who is in the test, not on the random start of the training.

## Accuracy

| method | runs | accuracy | 95% interval | mean recall | throw left and right |
| --- | ---: | ---: | ---: | ---: | ---: |
| video network | 1 | 88.3% | 83.4% to 92.6% | 85.2% | 91.3% |
| video network, a mirrored throw keeps its label | 1 | 89.9% | 85.4% to 93.9% | 86.1% | 91.3% |
| video network, every frame changed on its own | 1 | 77.1% | 72.8% to 80.7% | 67.6% | 82.7% |
| hand points | 5 | 88.8% | 84.2% to 92.7% | 84.0% | 93.5% |
| hand points, a mirrored throw keeps its label | 5 | 88.1% | 83.4% to 92.2% | 83.2% | 87.7% |
| hand points, every frame changed on its own | 5 | 87.9% | 82.6% to 92.4% | 83.1% | 86.0% |
| mean of the video network and hand points | 1 | 91.1% | 86.7% to 94.5% | 87.2% | 94.2% |

The most common gesture is 24.1% of the test, and a guess made only from how
long a gesture lasts is right in 27.6% of cases.

The last row takes the first run of both networks. With the other runs of the network on hand points the mean of the
two gives 90.3% to 91.5%.

## Runs of the video network

The first run gives every number on this page. The other runs, when there are any, have the same settings and another
random start. They show how much the result moves.

| random changes | accuracy of every run |
| --- | ---: |
| video network | 88.3% |
| video network, a mirrored throw keeps its label | 89.9% |
| video network, every frame changed on its own | 77.1% |

## Differences

On the same gestures, in percentage points. An interval that contains zero is within noise.

| compared | difference | 95% interval | verdict |
| --- | ---: | ---: | ---: |
| video network against video network, a mirrored throw keeps its label | -1.6 | -3.6 to +0.4 | within noise |
| video network against video network, every frame changed on its own | +11.2 | +7.9 to +14.1 | better |
| hand points against hand points, a mirrored throw keeps its label | +0.7 | -0.2 to +1.6 | within noise |
| hand points against hand points, every frame changed on its own | +0.9 | -0.7 to +2.8 | within noise |
| video network against hand points | -0.5 | -4.1 to +2.5 | within noise |
| mean of the video network and hand points against video network | +2.8 | -0.1 to +6.1 | within noise |
| mean of the video network and hand points against hand points | +2.3 | +0.7 to +4.7 | better |

## Without the recordings with uncertain numbering

In 11 of the 200 recordings the list of gestures was made for a shorter version of the file: it ends
6 to 133 frames before the end. Nothing in the file says where the missing frames were, so the
gestures may be cut too early or too late. 8 of these recordings are in the test. They stay
in the main result, and the two columns on the right show the accuracy without them.

The rule for leaving them out was corrected after the test. The first one, written down before, took only recordings
that had also lost camera frames, 6 in the test. Two recordings with a low accuracy then led to a closer
look at the lists, and 2 more turned out to have the same problem. Both rules use only the numbers of
frames, and both columns come from the saved answers, the networks were not run again.

| method | all recordings | rule before the test, without 6 | rule after the test, without 8 |
| --- | ---: | ---: | ---: |
| video network | 88.3% | 90.7% | 90.8% |
| video network, a mirrored throw keeps its label | 89.9% | 92.3% | 92.6% |
| video network, every frame changed on its own | 77.1% | 79.7% | 80.0% |
| hand points | 88.8% | 90.6% | 90.6% |
| hand points, a mirrored throw keeps its label | 88.1% | 89.8% | 89.8% |
| hand points, every frame changed on its own | 87.9% | 90.2% | 90.2% |
| mean of the video network and hand points | 91.1% | 93.3% | 93.3% |

These are the recordings, with the number of frames after the end of the list:

| recording | frames | video network | hand points |
| --- | ---: | ---: | ---: |
| `1CM1_1_R_#217` | 133 | 52.4% | 42.9% |
| `1CM1_1_R_#218` | 129 | 52.4% | 46.7% |
| `1CM1_2_R_#221` | 28 | 66.7% | 86.7% |
| `1CM1_2_R_#222` | 26 | 76.2% | 86.7% |
| `1CM1_2_R_#223` | 24 | 81.0% | 79.0% |
| `1CM1_2_R_#224` | 21 | 76.2% | 85.7% |
| `1CM1_3_R_#227` | 17 | 95.2% | 100.0% |
| `1CM1_3_R_#228` | 14 | 95.2% | 100.0% |

## People

| person | video network | hand points |
| --- | ---: | ---: |
| 1 | 96.5% | 90.6% |
| 2 | 96.4% | 99.1% |
| 3 | 96.4% | 94.8% |
| 4 | 95.3% | 88.2% |
| 5 | 95.2% | 95.0% |
| 6 | 93.0% | 96.5% |
| 7 | 92.9% | 91.4% |
| 8 | 89.3% | 89.8% |
| 9 | 88.1% | 87.4% |
| 10 | 80.7% | 78.2% |
| 11 | 75.3% | 90.8% |
| 12 | 75.0% | 84.5% |
| 13 | 73.8% | 67.9% |

## Gestures

Share of performed gestures that were recognised.

![Table of performed gestures and answers of the video network](../docs/figures/confusion.png)

| gesture | video network | hand points |
| --- | ---: | ---: |
| point, 1 finger | 90.9% | 97.2% |
| point, 2 fingers | 95.5% | 95.5% |
| click, 1 finger | 86.5% | 61.2% |
| click, 2 fingers | 82.7% | 58.9% |
| throw up | 73.1% | 81.9% |
| throw down | 88.5% | 93.5% |
| throw left | 92.3% | 92.7% |
| throw right | 90.4% | 94.2% |
| open twice | 92.3% | 95.0% |
| double click, 1 finger | 80.8% | 73.5% |
| double click, 2 fingers | 65.4% | 77.7% |
| zoom in | 90.4% | 89.6% |
| zoom out | 78.8% | 81.2% |
