# Results

## On saved frames

We used the same 781 frames from one drive to compare versions.

The latest version found the hammer in all 7 frames where we knew it was visible (v14 only got 5). It also found the wrench, the dish, a wooden board and a dome. In total it kept 205 detections, and a lot of those are false alarms, mostly marker posts and blurry ground.

Only 3 of the 9 official object types are in these frames, so I can't say much about the other 6.

## Full runs

| Run | Landmarks in the report | Real objects |
|---|---|---|
| 26 July, driving by itself | 30 | about 4 |
| 27 July, driven by hand | 132 | about 8 |
| 31 July ([PDF](report-31-july.pdf)) | 50 | we didn't count |

The difference is mostly the same object being reported again and again. On 27 July the dish alone was 73 of the landmarks.

In the 31 July report, going by the names, there are 11 dishes, 7 helmets, 1 hammer, 3 marker posts and 28 containers, panels, boxes and so on. 251 more were dismissed.

## Testing on 28 and 29 July

I wrote a test plan for these two days. The main rule was that a change doesn't go in if it loses the wrench, the drill or the gold cylinder, and none of them got lost.

The camera settings turned out to be wrong. The height was a guess of 0.55 m and it's really 0.4155 m, and the code had the cameras tilted down by 10 degrees when they are level.

Grouping was mixing up objects, which is where the group of 1,300 crops with both the dish and the hammer came from. After a fix the drill, the hammer and the dome each got one clean group, but the dish was still split into 35 to 59.

The optional ground filter was deleting real objects. It removed 35 out of 160 crops we knew were real, including all 8 of the drill. With the margin at 0.20 it removed none of them. It's still off by default, because we never measured if it removes any junk at that setting.

Shorter waits between the Gemini calls made the report step about 6 times faster (78 seconds per object down to 13) and we didn't hit the rate limit.

Two things we didn't get to the bottom of. The same groups of crops gave 132 objects once and 75 another time, with the same prompt and settings. I think Gemini just answers differently each time, but we ran out of calls for the day before checking. The distance estimate also never got a proper test, because the object we measured against was floating in the air.

## Bugs fixed later

I found these while cleaning up the code for this repo, after the runs above.

Onboard:

- It crashed right away when started on a folder of images, and in live mode with the preview windows on. We didn't notice because the real runs used a separate script.
- There were two live modes. I merged them, and the one that's left also writes a log.
- The ground filter still had the old margin in this code. It's 0.20 now.
- Distances to marker posts were calculated with the numbers of a different camera.

Offboard:

- The grouping fix from the test days got lost, so I did it again. This one is only tested on made-up data.
- It crashed if you ran the background removal twice.
- With two objects in one crop, the second one's map replaced the first one's. In the July PDF the dish page has a map that says "marker_post".
- After grouping again, old descriptions could end up on the wrong object.
- If a Gemini call failed, that object was never tried again.
- Gemini sometimes said a marker post was an object and then named it "ArUco marker post". Those get removed now.
- Some landmarks went over onto a second page, and the rules want one page each.
- Some crops were counted twice in the total.

I also took out some code that didn't do anything.
