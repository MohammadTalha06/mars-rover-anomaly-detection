# What didn't work

Most of the summer was spent on versions that didn't work, so here are the main ones. The counts are for the same 781 saved frames.

| Version | What I tried | Detections | What happened |
|---|---|---|---|
| First one | normal detectors with a list of objects, plus colour | | what the team started with, it called rocks "person" |
| v4 | learn the ground, filter with CLIP | 106 | first one that worked on real frames |
| v5 | better features, no filter | 21 | too strict, missed the hammer |
| v6 | finer grid and a different memory | 1459 | learned the objects as ground and marked everything else |
| v7 | back to a list of words | 1134 | called the rover "man" in 79 frames |
| v8 | v4 again with the better features | 72 | fine again, so v4 was the right idea |
| v11 | several checks that vote | 209 | better, but with new bugs |

Some of these were run a few times with different settings, so don't take the counts as exact. v7 gave 567 in another test.

v6 and v7 were much bigger changes than v4 and both came out worse, so with v8 I just went back.

## Counting detections

For a long time I compared versions by how many detections they gave, since that was the only number I had. It doesn't tell you much. One version went from 209 down to 44 and looked a lot cleaner, but when we opened 6 of the crops, 4 were empty ground and none of them was clearly an object.

After that we checked if the hammer, the wrench and the dish were still found.

## Stuff I took out

- Naming objects on the rover, with GroundingDINO and Florence-2. They made things up and they were heavy to run.
- SAM 2 on the rover for tighter boxes. It kept the same objects with or without it, the boxes were just a bit looser without.
- CLIP on the rover. This did work, it removed 12% of the detections and nothing real. But the offboard part can do that later and it's a big model to have running on the rover.
- Only reporting something after it was seen three times. That would lose the wrench, which is only in one frame.
- A mask over the rover's own body. The parts you can see keep moving, so there was nothing fixed to mask.
- Running the four cameras in parallel. They all wait for the same GPU anyway, and it went from 234 frames in a run down to 115.
- A sharpness check to get rid of blurry ground. It was good on 49 frames and then didn't work on all 781.

## Numbers that were wrong

I had written down that the sky model brought the rear camera's false alarms from 124 to 33. That number was from a version before the sky model was even added, and it stayed in my notes for several versions.

Another time the report step suddenly got more than ten times faster. It turned out the API key wasn't set, so it made no calls and marked everything as unsure without any error. Now it stops if there's no key.

And after one run we couldn't tell which version had made the PDF, so now every run saves its settings.
