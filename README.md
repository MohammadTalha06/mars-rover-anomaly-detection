# Mars rover anomaly detection

A rover drives around a simulated Mars yard and has to report anything that doesn't belong there. Nobody tells it what to look for.

![The rover in the simulated Mars yard](images/rover-in-gazebo.jpg)

This was the software challenge for joining my robotics club, CRISS, in summer 2026. The full task was bigger than this repo. I did the vision part: finding the objects and turning them into the final report.

## The task

The [challenge](https://github.com/CRISS-Robotics-Recruitments-2026/probation_challenge) asks for a robot that explores the yard by itself, maps it, comes back, and hands over a PDF. Each object it found gets its own page with a photo, a description, a spot on a map, and whether such a thing could be on Mars.

What makes the vision part hard is in the rules:

- The objects are not announced, and the organisers say they won't all be things common detectors know.
- They can be lying on the ground or standing against the sky.
- The yard is full of marker posts that are part of the course and must not be reported.

Driving and mapping were done by others in the team and are not in this repo.

## The idea

The normal way is to take a detector and give it a list of things to look for. We tried that and it went badly. It called rocks "person", and a later attempt labelled the rover's own body "man" in 79 of 781 frames. And a list can't contain something you weren't told about.

So I turned it around. **Don't learn the objects. Learn the ground, and flag whatever isn't ground.**

The second decision was to split the work in two:

- **On the rover: find.** Flag it, save a crop, note where the rover was. Never name it.
- **Afterwards, on a normal computer: identify.** Merge repeat sightings, name them, write the report.

Naming unknown things live on a rover was where everything went wrong. Afterwards there is time, a bigger model can look at it, and a person can check.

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

How each step works, and why it is done that way, is in [docs/how-it-works.md](docs/how-it-works.md).

## What it found

![Four crops from the July run with the names Gemini gave them](images/found-by-the-rover.jpg)

These are from the last live run, on 31 July. The complete output is in [docs/report-31-july.pdf](docs/report-31-july.pdf).

The detector itself did well. On a set of 781 saved frames it caught the hammer in all 7 frames where we knew it was visible, and it also found a wrench that appears in only one frame.

**Counting is where it is weak.** That report lists 50 landmarks, but there weren't 50 objects. Going by the names, 11 of them are the dish and 7 are a helmet, and 3 are marker posts that should have been ignored.

![The same dish as three different landmarks](images/one-dish-three-landmarks.jpg)

The dish is big, and from different sides and distances it looks like different things. The system was good at "this is not ground" and not good enough at "I have seen this one before".

All the numbers, including the bad ones, are in [docs/results.md](docs/results.md).

## Who did what

I worked out the approach and the design, decided what to change after each test, and used AI to write most of the code. A teammate had the gaming laptop that could run it all, so he ran the tests and sent me the results.

It went through 22 versions that way. [docs/what-failed.md](docs/what-failed.md) is the part I learned the most from.

## The code here is newer than the results

When I put this repo together I went through everything again and fixed what I found. Two of the bugs were serious: the detector crashed when started on a folder of images, and the merging step could chain different objects into one. The full list is in [docs/results.md](docs/results.md#fixed-afterwards).

The fixed code passes its tests, but **it has not been run on the rover again**. The results above come from the older version.

## Running it

You need Python 3.10 or newer, and a GPU if you don't want to wait. DINOv3 is a gated model, so accept its licence on [Hugging Face](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) and run `huggingface-cli login` first.

**Find objects** in a folder of frames from one drive:

```bash
cd onboard
pip install -r requirements.txt
python3 main.py --folder path/to/frames/
```

The first 20 frames are only used to learn the ground, so give it more than that.

Or live, with ROS 2 and the simulator from the challenge running:

```bash
python3 main.py --live --all-cameras --duration 1800
```

**Make the report:**

```bash
cd offboard
pip install -r requirements.txt
export OFFBOARD_VLM_API_KEY=your-gemini-key
python3 run_offboard.py --run myrun --onboard-dir ../onboard/criss_output
```

Add `--no-vlm` to try it without a key. Nothing will be named then.

**Tests** need no key, no GPU and no model downloads:

```bash
cd onboard && pytest
cd offboard && pytest
```

## What I'd do next

1. Use the rover's LiDAR for distance. Right now it is guessed from one camera, and bad positions are a big reason the dish gets split.
2. Write down what is really in the yard before a run. Without that list, every result needs someone to check crops by hand.
3. Read marker posts at a larger image size too. In a real frame with two posts, one pass reads only one of them.
