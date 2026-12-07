# FaceGuard: "Is this Zubair?" + "Is this *really* Zubair?"

Biometrics course project (COMP 388, Loyola University Chicago, Fall 2026) by Mohammed Zubair Zaki.

A webcam face-unlock prototype. **Version 2** adds a third check. Access is granted only if all of them pass:

| Check | Question | How |
|---|---|---|
| Identity | Is this Zubair? | OpenCV **YuNet** finds the face and 5 landmarks. OpenCV **SFace** turns the face into a 128-number feature vector. **Cosine similarity** against the enrolled templates must be ≥ 0.363. |
| Liveness | Is this really Zubair, or a photo or screen? | A **random head-turn challenge** (for example LEFT, RIGHT, RIGHT, LEFT). We track the nose position relative to the eyes and mouth. A flat photo or screen can't change that number however it's tilted. A real 3-D head can. |
| Anti-spoofing (v2) | Does this look like real skin, or a screen or print? | Pretrained **MiniFASNetV2** (Silent-Face-Anti-Spoofing, Apache-2.0) looks at a crop 2.7x the face. It spots screen pixels, moiré, glare, phone edges and print texture on still frames, so it also catches a video that follows the turns. |

All models are pretrained, so no training dataset is needed.

**Why v2?** In the first experiment the head-turn challenge stopped 16 of 16 phone photos. But a video that the attacker could pause and skip still got in 9 of 14 times. The anti-spoofing model judges every frontal frame for screen and print texture, so a replay that turns the right way is still a screen.

## Results (Round 2, 23 labelled attempts on one laptop webcam)

| Presentation | Attempts | Access granted |
|---|---|---|
| Genuine (live user) | 9 | **9 (100%)** |
| Photo on a phone screen | 4 | **0 (0%)** |
| Video replay on a phone screen | 10 | **0 (0%)** |

- Identity matching alone would have accepted **14 of 14** attacks (IAPMR 100%). Adding the head turns still let 8 of 14 through; the full system let **none** through.
- The anti-spoofing scores separated live faces from screens completely: AUC 1.00, d-prime 7.42.
- Small single-user experiment; see Limitations.

![Access granted per presentation type](results/acceptance.png)
![Anti-spoofing scores, live vs attack](results/ai_scores.png)

---

## 1. Setup (Windows, about 5 minutes)

Open **PowerShell** in this folder and run:

```powershell
cd FaceGuard
python -m pip install -r requirements.txt
python download_models.py
```

`download_models.py` fetches the three model files (about 40 MB) into `models\`. It checks the anti-spoofing model's SHA-256 checksum.

## 2. Enroll your face (once)

```powershell
python face_guard.py enroll --name Zubair
```

1. Sit about 50 cm from the webcam with your face well lit. Look straight and press **SPACE**.
2. The app captures 10 face images.
3. **Calibration:** when the arrow says LEFT, slowly turn your head left (about 30°) and back. Then do the same for RIGHT. This sets how far a turn must go.

## 3. Run the demo

```powershell
python face_guard.py run
```

- **SPACE** starts an attempt. Follow the on-screen instructions.
- The result shows **ACCESS GRANTED** or **ACCESS DENIED** with the reason.
- Number keys set the label of the next attempt, which is saved to `data\attempts.csv`:

| Key | Label | What to present |
|---|---|---|
| 1 | genuine | You, live, following the instructions |
| 2 | impostor | Another real person who agreed to help |
| 3 | print_attack | A printed photo of you (try tilting or rotating it to fake the turns) |
| 4 | screen_photo_attack | A photo of you on your phone (tilt the phone) |
| 5 | video_replay_attack | A video of you turning left and right, played on your phone |
| 0 | demo | Live demo in class (not counted in the results) |

Options:
- `--camera 1` uses another webcam.
- `--debug` shows the live nose offset and the anti-spoofing "real" score.
- `--threshold 0.40` changes the identity threshold.
- `--pad-threshold 0.6` makes the anti-spoofing check stricter.
- `--no-pad` turns the anti-spoofing check off.

Version 2 logs to `data\attempts_v2.csv`, so the first experiment stays in `data\attempts.csv`.

**During attack trials, keep your real face out of the camera view.** Only the photo or screen should be visible. If two faces are visible, the attempt fails for "more than one face", which would mix up the results.

## 4. Experiment (about 45 minutes)

| Presentation | Attempts |
|---|---|
| 1 Genuine | 15 |
| 2 Impostor (roommate or friend, with permission; optional) | 5–10 |
| 3 Printed photo (skip if you can't print) | 10 |
| 4 Photo on phone | 10 |
| 5 Video replay on phone (record a 20 s selfie video turning L, R, L, R) | 10 |

Then:

```powershell
python evaluate.py                               # v2 results (data\attempts_v2.csv)
python evaluate.py --log data\attempts.csv --out results_v1   # the first experiment
```

This writes `results\results.md` (the table for the slides and report), `results\acceptance.png` and `results\scores.png`.

The main result to show is **identity-only vs FaceGuard**: how many photo and screen attacks would unlock a plain face matcher, and how many still get through once the liveness challenge is added.

### Optional: choose the threshold from data

```powershell
python identity_eval.py --folder path\to\faces
```

File names must start with the person's ID, for example `subject01.happy.png` or `zubair.1.jpg`. This prints AUC, d-prime and the EER threshold, and saves an ROC plot.

## 5. Which other sensors can this laptop read?

```powershell
python probe_cameras.py
```

Plug in the thermal camera first. The script lists every camera OpenCV can open, flags a Windows Hello infrared camera or a thermal camera, and saves a snapshot of each in `probe\`.

### Thermal camera (optional 4th check)

**Thermal Master P1.** It needs the open-source [p3-ir-camera](https://github.com/jvdillon/p3-ir-camera) driver. Put it in a folder next to FaceGuard and install it with `pip install -e .`. You also need the WinUSB driver: install it with Zadig for USB ID 3474:45C2. Close Thermal Studio first, because only one program can use the camera at a time.

```powershell
python thermal.py --p1                                                    # live webcam + heat view, face temperature in C
python face_guard.py run --pad-threshold 0.3 --thermal p1                 # heat view inside FaceGuard (shown and logged)
python face_guard.py run --pad-threshold 0.3 --thermal p1 --thermal-check # warm face (26-40 C) in >= 25% of frontal frames becomes required
```

Add `--rotate 180` (thermal.py) or `--thermal-rotate 180` (face_guard.py) if the heat picture is upside down.

**Other thermal cameras.** If `probe_cameras.py` shows the thermal camera as a second camera (say camera 1):

```powershell
python thermal.py --camera 1                                       # live webcam + heat view, S saves a screenshot
python face_guard.py run --pad-threshold 0.3 --thermal 1           # heat view inside FaceGuard (shown and logged)
python face_guard.py run --pad-threshold 0.3 --thermal 1 --thermal-check   # "warm face in thermal" becomes required
```

The thermal check runs the face detector on the heat image. A live person shows a warm, face-shaped heat pattern. A phone screen or printed photo copies how a face looks, but not its heat, so no face appears in the thermal image.

## 6. Tests (no webcam needed)

```powershell
python tests\simulate.py
python tests\headless_smoke.py
```

`simulate.py` uses a synthetic 3-D face:

- A flat photo held at random angles changes the nose offset by at most about 0.04.
- A real 30° head turn changes it by about 0.18.
- In the simulation, genuine users always get in, while waved photos never do and a looping left-right video gets in about 8% of the time.
- With a stand-in anti-spoofing model (real faces about 0.9, screens about 0.2), that last 8% drops to 0%.

`tests\dummy_pad_model.py` builds a tiny stand-in ONNX model, used to test the anti-spoofing code path on both onnxruntime and OpenCV DNN without the real model.

## Files

| File | Purpose |
|---|---|
| `face_guard.py` | The app (enroll + run + liveness state machine) |
| `biometric_metrics.py` | FMR, FNMR, ROC, AUC, EER, d-prime (as in class) |
| `evaluate.py` | Results tables and charts from `data\attempts.csv` |
| `identity_eval.py` | Optional threshold study on a folder of faces |
| `download_models.py` | Downloads YuNet, SFace and MiniFASNetV2 |
| `probe_cameras.py` | Lists the cameras and sensors this laptop can read |
| `thermal.py` | Thermal camera support: live heat view and the warm-face check |
| `tests\` | Simulation and smoke tests that run without a webcam |
| `results\` | Charts and tables from the experiment |

## Limitations

- A realistic 3-D mask worn by a person has real depth and is warm, so it can pass the head turns and the thermal check; only the anti-spoofing model might catch its texture.
- A deepfake injected directly into the camera software (a virtual webcam) never passes in front of the camera, so no presentation attack check can see it.
- With 4 random turns there are 14 possible sequences, so a looping left-right video has a small chance of matching.
- Small, single-person, single-camera experiment: these are not population-level error rates.
- The anti-spoofing model is a pretrained texture model. A very high-quality screen, unusual lighting or another camera can lower its accuracy, and its scores vary between sessions.
- The thermal check accepts any warm face in the thermal camera's view; it is not yet aligned with the webcam image.
- Next steps: align the thermal image with the webcam image, measure the thermal check in a full test round, run impostor trials, and explore depth, near-infrared or polarization sensing.

## Credits

- YuNet face detector and SFace face recognizer from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo).
- MiniFASNetV2 from [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) (Apache-2.0). ONNX export from [yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing), the file UniFace uses.
- ISO/IEC 30107-3 presentation-attack metrics (APCER, BPCER).
