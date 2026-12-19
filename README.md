# RoArm-M2-S drawing robot

**Industrial Robot Operations · Kazakh-British Technical University**

Our team used Python and OpenCV to turn raster images into pen strokes for a Waveshare RoArm-M2-S. Tracing the centre of thin lines shortened the planned drawing path by **45%** on our test image. Two trials on grid paper revealed a separate challenge: keeping the drawing the same width as the arm moved closer to its base.

[Watch the silent demo (31 s)](media/trial.mp4) · [System diagram](media/system.png) · [Trial 2 drawing](media/paper.jpg)

![The RoArm-M2-S tracing a curve on paper during the first trial](media/drawing.gif)

## From image to motion

1. Decode the image in greyscale, resize it and separate ink from background with Otsu thresholding.
2. Trace the centre lines of thin strokes and the contours of thicker areas. The outline option follows the boundaries instead.
3. Convert pixels to millimetres, sample the paths and check the configured XY limits.
4. For physical trials, the team measured paper height at three points and used the resulting plane to adjust Z. A separate driver sent commands to the arm over USB.

## What we measured

![Original report: input, outline and centre-line modes](media/comparison.png)

On the report's test image, the planned pen-down distance fell from **946 mm to 522 mm** (about 45%). This does not measure drawing time or accuracy. The figure is an illustration from the report, not the raw test input.

In the second paper trial, frame width decreased from **75 mm to about 70 mm** towards the arm. Pen tilt may contribute. A repeat trial with a compliant holder could help isolate this effect.

[See measurements from the report](media/chart.png)

## Reproduce an offline example

The preview runs without a robot. Use a Python 3.12 virtual environment and run these commands from the repository root:
```sh
python -m pip install -r requirements.txt
python run.py media/clock.png --preview
python run.py media/clock.png --preview --outline
python -m unittest -v
```
Each preview command overwrites `preview.png`. The tests compare the two paths and verify that an out-of-bounds point is rejected. The clock is a new example prepared for this repository. It is separate from the team's original benchmark.

| Centre-line mode | Outline mode |
|---|---|
| ![Centre lines](media/center.png) | ![Outlines](media/outline.png) |
| 18 strokes · 623 mm | 13 strokes · 1,197 mm |

The shorter path has more separate strokes. Extra pen lifts can offset some of the time saved. Values are rounded and can vary with library versions.

**Scope:** This release supports offline previews. The original run.py has Russian prompts. Hardware control requires the separate roarm_dobot.py driver, which is not included. Do not run without --preview for offline tests. The --dry option commands real motion. The supplied calibration points are specific to the team's setup.

## Project team

**Arsen Yerzhan · Bekzat Kairbulatov · Alinur Moldagaliyev**

The figures, [setup photo](media/robot.jpg) and video come from our Industrial Robot Operations project at KBTU.
