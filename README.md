# Aetheremin

Aetheremin is a webcam-controlled virtual theremin developed as a course project. OpenCV captures video, MediaPipe estimates 21 landmarks per hand, and a real-time synthesizer turns hand movements into melody and accompaniment. A performer can slide between pitches by moving the right hand relative to an on-screen anchor, or record a hand shape or motion and bind it to a note such as `C4` or a chord such as `Am7`.

![Aetheremin performance interface](ui.png)

## Static Gesture Recognition

The static classifier recognizes a held pose from a single set of landmarks. It translates all 21 points so the wrist is at the origin, then divides the three coordinates by a common scale. The scale is the largest of three image-plane distances: palm width, wrist to middle-finger base, and wrist to the farthest landmark. This reduces sensitivity to hand position and apparent size. Left-hand samples are reflected horizontally before feature extraction.

| Geometric feature | Dimensions |
| --- | ---: |
| Wrist-centered, scale-normalized 3D coordinates of 21 landmarks | 63 |
| Distances between six selected pairs of fingertips | 6 |
| Distance from each fingertip to the wrist | 5 |
| Distance from each fingertip to the palm center | 5 |
| Mean distance between adjacent fingertips | 1 |
| Two joint angles per finger, each divided by π | 10 |
| **Total** | **90** |

For each hand, a scikit-learn pipeline standardizes the features across training samples and fits a support vector machine with a radial basis function kernel (RBF-SVM, `C=10`, `gamma="scale"`). At inference, the classifier estimates class probabilities. The controller uses both the highest probability and its lead over the runner-up to decide whether to accept the pose.

[Feature extraction](app/static_gesture_features.py) · [SVM training](app/static_svm.py)

## Dynamic Gesture Recognition

Each frame contributes 15 values: five finger-extension ratios and the horizontal and vertical offsets of each fingertip from the palm center, measured in palm widths. These features describe how the fingers move relative to the palm. During recording, linear interpolation resamples each demonstration to 60 time steps so that performances of different durations can be compared on a common time axis.

- **GRU classification.** A single-layer gated recurrent unit (GRU) reads the sequence in order. Its final 48-dimensional hidden state passes through layer normalization and a linear classifier. A softmax gives a score for each learned gesture. The recognizer can load a trained GRU when it is configured to use templates from both hands together and the model labels match the template library.
- **Template matching.** The Hybrid 1 and Hybrid 2 controllers select templates by hand and use this path. The recognizer compares the live window with each recorded sequence using root-mean-square error (RMSE) across all time steps and features. A template with distance threshold τ receives the score `max(0, 1 − RMSE / τ)`. The highest positive score supplies the candidate binding. This path also works when a compatible GRU is unavailable.

[Sequence recording and matching](app/dynamic_gesture.py) · [GRU training and inference](app/dynamic_gru.py)

## Real-Time Decision Mechanism

A gesture label becomes a musical event only after the controller checks the evidence for that binding. The defaults below distinguish a held pose from a motion that should sound once.

| Decision | Default behavior |
| --- | --- |
| Reject an ambiguous pose | The leading SVM class must have probability ≥ 0.70 and exceed the runner-up by ≥ 0.12. |
| Confirm a static binding | A new single-note binding requires the same gesture, binding name, and MIDI notes on two consecutive frames. A chord requires one frame by default. A missing candidate clears the confirmation state. |
| Accept a motion | A confirmed static binding takes priority. Otherwise, the controller can accept a dynamic match scoring ≥ 0.55. The recognizer evaluates a full 60-frame window every two frames and clears its history when hand features are lost. |
| Suppress repeated attacks | In Hybrid 1, a dynamic trigger clears the motion buffer and starts a 0.55-second cooldown. The piano chord trigger has a separate 2-second cooldown per chord, so small interruptions in a held pose need not produce another attack. |

[Decision logic](app/gesture_classifier.py) · [Configuration](config.py)

## Run locally

Use Python 3.10 or later, a webcam, and an audio output device. From the repository root, create and activate a virtual environment:

```sh
python -m venv .venv
# macOS or Linux
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
```

Then install the dependencies and launch the application:

```sh
python -m pip install -r requirements.txt
python main.py
```

Choose **Basic** or **Professional**, then open the preview menu. Select a mode, follow the setup prompts, and click **Start** or press **Space**. During performance, **Space** pauses or resumes, **Esc** returns to the menu, and **Q** quits.

| Mode | Controls |
| --- | --- |
| Basic · Free play | Explore pitch and volume without a score or recorded gestures. |
| Basic · Hybrid 1 | Follow a score trajectory. The right hand controls melody, while the left controls volume and gesture accompaniment. |
| Professional · Hybrid 1 | Set the pitch range and timbre, play a continuous melody with the right hand, and trigger accompaniment with the left. |
| Professional · Hybrid 2 | Trigger melody with right-hand gestures and accompaniment with left-hand gestures. Record a right-hand binding before playing the melody. |

### Record a gesture

Open **Gesture learning**, select the hand and gesture type, and bind it to a note or chord. For a static pose, preserve the finger shape while varying position and distance slightly across takes. For a dynamic gesture, repeat the same finger motion from start to finish. Recordings are stored in `assets/gesture_templates.json` and `assets/dynamic_gesture_templates.json`. Trained models use `models/static_gesture_svm.joblib` and `assets/dynamic_gesture_gru.pt`.

### Scores and performance recordings

Basic Hybrid 1 includes guided pieces such as *Liangzhu* and *Twinkle Star*. To add a piece, use the [score schema](scores/player_guide_schema.json) and [import tools](tools_mixure/) to convert numbered notation or import score JSON into `scores/`.

Select **Record ON** before starting a performance. Returning to the menu saves the annotated performance video, a camera-only video, and separate WAV files for the full mix, melody, and accompaniment in `recordings/`. The recorder uses system FFmpeg or `imageio-ffmpeg` to combine audio and video when available.

### Troubleshooting

- **Camera or handedness.** Check `CAMERA_INDEX` in [config.py](config.py) if the webcam does not open. Check `FLIP_HORIZONTAL` if the displayed hands appear reversed.
- **Audio.** Check the default output device and confirm that `sounddevice` can access it.
- **Inconsistent recognition.** Check the recorded hand side and binding, then add takes covering the poses or motions used during performance.
