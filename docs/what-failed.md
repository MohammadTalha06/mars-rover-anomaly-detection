# What failed

Most of the summer was this. Counts are for the same 781 saved frames where not stated otherwise.

## The early versions

| Version | Idea | Detections | What happened |
|---|---|---|---|
| First one | Ready-made detectors with a list of objects, plus colour | | The team's starting point. It called rocks "person". |
| v4 | Learn the ground, filter with CLIP | 106 | The first thing that worked on real frames |
| v5 | Better features, no filter | 21 | Too strict, missed the hammer |
| v6 | Finer grid, smarter memory | 1459 | Learned objects as ground, then flagged everything else |
| v7 | Back to a list of words | 1134 | Called the rover "man" in 79 frames |
| v8 | v4 again, with the better features | 72 | Confirmed v4 had been right |
| v11 | Several checks that vote | 209 | The right direction, with new bugs |

Some of these were run more than once with different settings, so the counts aren't exact. v7 gave 567 in another test.

v6 and v7 taught me the most. Both were bigger changes than v4, both felt like progress, and both were worse. v8 was me admitting that and going back.

## Fewer detections isn't better

For a while I compared versions by how many detections they made, because that was the number we had. It is a bad number. A version can drop from 209 to 44 and look much cleaner, and when the crops were opened, 4 of the 6 that were checked were empty ground and none was clearly a real object.

After that the question changed from "how many" to "are the hammer, wrench and dish still there?".

## Things I removed

- **Naming objects on the rover** (GroundingDINO, Florence-2). It made things up, and it was heavy.
- **SAM 2 on the rover**, to get tighter boxes. Turning it off changed nothing about which objects were kept. The boxes were just a bit looser.
- **CLIP on the rover.** This one worked. It removed 12% of detections and no real objects. But cleaning up is the offboard half's job, and it was a big model to carry for that.
- **"Only report it if it was seen three times."** Sounds sensible, deletes the wrench.
- **A mask for the rover's own body.** There was no fixed body part to mask. What is visible moves.
- **Four cameras in parallel.** There is one GPU, so they queue for it anyway. It went from 234 frames per run down to 115.
- **A sharpness check**, to remove blurry ground. It worked on 49 frames and failed on 781.

## Believing our own numbers

- We said the sky model had cut the rear camera's false alarms from 124 to 33. That number came from an older version, before the sky model existed. It stayed in my notes for several versions before I took it out.
- The report step once got more than ten times faster, which was exciting until we saw it had made no calls at all. The API key wasn't set, and it marked everything "unsure" without an error. Now it refuses to start.
- After one run nobody could say which version had made the PDF. Since then every run writes down its settings.
