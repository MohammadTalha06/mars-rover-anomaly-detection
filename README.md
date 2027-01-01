# Mars rover anomaly detection

This is my part of the software challenge for joining CRISS, my robotics club, in summer 2026. You get a simulated Mars yard with a rover in it, and there are things lying around that shouldn't be there. The rover has to find them, and at the end you hand in a PDF about what it found.

![The rover in the simulated Mars yard](images/rover-in-gazebo.jpg)

In the [full task](https://github.com/CRISS-Robotics-Recruitments-2026/probation_challenge) the robot also has to explore the yard by itself, make a map and come back. The report needs one page per object with a photo, a description, where it is on the map, and whether something like that could really be on Mars. I worked on the vision side, so finding the objects and making the report. Others in the team did the driving and mapping and that code isn't here.

It's harder than it sounds because they don't tell you what the objects are, and they warn you that normal detectors won't know all of them. Some are on the ground and some are standing against the sky. There are also marker posts all over the yard which are part of the course, and those shouldn't be reported.

## How it works

Usually you give a detector a list of things to look for. We tried that first and it was bad. It called rocks "person", and a later version called the rover's own body "man" in 79 out of 781 frames. We also didn't know what to put on the list in the first place.

But the ground is in every frame, so that's something the rover can learn by itself. It uses the first 20 frames to learn what the ground looks like, and after that it marks whatever looks different. At that point it has no idea what the thing is, only that it isn't ground.

The code is in two folders. `onboard` runs on the rover while it drives. It compares each frame to the ground it has learned (with DINOv3), and it also looks for anything sticking up into the sky, because objects in front of the sky kept getting missed. Marker posts and empty sky get removed. Whatever is left gets a score, and if the score is high enough it saves a crop and a position.

`offboard` runs on a normal computer after the drive. It removes crops that are obviously just ground, puts the crops of the same object together, asks Gemini what each object is, and then makes the maps and the PDF.

```mermaid
flowchart TB
    subgraph on["onboard: every frame"]
        A[Camera frame] --> B["Unlike the ground?<br>DINOv3"]
        A --> C["Sticking up into the sky?<br>SegFormer"]
        B --> D[Drop marker posts and empty sky]
        C --> D
        D --> E[Score with six checks]
        E --> F[Save crop, score and position]
    end
    subgraph off["offboard: after the drive"]
        G["Drop obvious ground<br>MobileCLIP"] --> H[Merge sightings of the same object]
        H --> I["Name and describe<br>Gemini"]
        I --> J[Maps and PDF]
    end
    F --> G
```

I moved the naming to after the drive because the versions that tried to name things on the rover kept making stuff up. Afterwards you can use a bigger model and take your time, and someone can look through the crops too.

There's more detail in [docs/how-it-works.md](docs/how-it-works.md).

## Results

![Four crops from the July run with the names Gemini gave them](images/found-by-the-rover.jpg)

These are from our last live run on 31 July, with the names Gemini gave them. The PDF from that run is [here](docs/report-31-july.pdf).

Finding things worked well. On a set of 781 saved frames it got the hammer in all 7 frames where we knew it was visible, and it got a wrench that is only in a single frame.

It's bad at counting though. The PDF lists 50 landmarks and there weren't 50 objects in that yard. Going by the names, the dish is in there 11 times, a helmet 7 times, and 3 are marker posts that should have been skipped.

![The same dish as three different landmarks](images/one-dish-three-landmarks.jpg)

The dish is big and looks different from every side, so the code kept thinking it was a new object.

The rest of the numbers are in [docs/results.md](docs/results.md), and the versions that didn't work are in [docs/what-failed.md](docs/what-failed.md).

## Who did what

I came up with the approach and the design, and decided what to change after each test. Most of the code was written by AI. A teammate had a gaming laptop that could run everything, so he ran the tests and sent me the results. We went through 22 versions like that.

## Running it

I fixed quite a few bugs while putting this repo together (they're listed in [docs/results.md](docs/results.md#bugs-fixed-later)). The tests pass, but this version hasn't been run on the rover again, so the results above are from the older code.

You need Python 3.10 or newer, and a GPU unless you're fine with waiting. For DINOv3 you have to accept the licence on [Hugging Face](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) and then run `huggingface-cli login`.

To find objects in a folder of frames from one drive:

```bash
cd onboard
pip install -r requirements.txt
python3 main.py --folder path/to/frames/
```

It needs more than 20 frames, since the first 20 only go into learning the ground.

To run it live, with ROS 2 and the simulator from the challenge already running:

```bash
python3 main.py --live --all-cameras --duration 1800
```

To make the report:

```bash
cd offboard
pip install -r requirements.txt
export OFFBOARD_VLM_API_KEY=your-gemini-key
python3 run_offboard.py --run myrun --onboard-dir ../onboard/criss_output
```

If you don't have a key you can add `--no-vlm`, but then nothing gets a name.

For the tests, run `pytest` inside `onboard` or `offboard`. They don't need a GPU, a key or any model downloads.

## If I continue this

First thing would be using the rover's LiDAR for distance. Right now it's estimated from one camera, and that's a big reason the dish gets split up. I'd also write down what is actually in the yard before a run, because without that someone has to go through the crops by hand every time. And the small marker posts need to be read at a larger image size, since in a real frame with two posts it only reads one.
