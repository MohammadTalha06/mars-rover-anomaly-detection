# Results

## Saved frames

781 frames from one drive, used to compare versions.

- The hammer was found in all 7 frames where we knew it was visible. An earlier version (v14) found it in 5.
- The wrench, the dish, a wooden board and a dome were also found.
- It kept 205 detections in total. Many of them are false alarms, mostly marker posts and blurry ground.

Only 3 of the 9 official object types appear in those frames, so this says little about the other 6.

## Full runs

| Run | Landmarks in the report | Real objects |
|---|---|---|
| 26 July, driving by itself | 30 | about 4 |
| 27 July, driven by hand | 132 | about 8 |
| 31 July, [full report](report-31-july.pdf) | 50 | not counted |

The gap is mostly one object reported many times. On 27 July the dish alone became 73 landmarks.

In the 31 July report, by name: 11 dishes, 7 helmets, 1 hammer, 3 marker posts, and 28 containers, panels, boxes and similar. Another 251 candidates were dismissed.

## The test round, 28 and 29 July

I wrote a test plan with one rule above all others: no change ships if it loses the wrench, the drill or the gold cylinder. None was lost. What came out of it:

- **Camera settings were guesses, and wrong.** Height was 0.55 m and is really 0.4155 m. The cameras were assumed to tilt down 10 degrees and are level.
- **Merging could mix objects.** The dish and the hammer ended up in one group of more than 1,300 crops. After a fix, the drill, the hammer and the dome each formed one clean group. The dish was still split into 35 to 59.
- **The optional ground filter was unsafe.** As shipped it deleted 35 of 160 known real crops, including all 8 of the drill. With a margin of 0.20 it deleted none. It is still off, because nobody measured whether it removes any junk at that setting.
- **Waiting less between Gemini calls** made the report step about 6 times faster, from 78 to 13 seconds per object, without hitting the limit.
- **The number of objects changed by itself.** The same groups of crops gave 132 objects one time and 75 another, with the same prompt and settings. Most likely Gemini simply answers differently each time, but the daily limit ran out before that could be confirmed.
- The distance estimate was never properly checked. The test object floated in the air, so the measurement was useless.

## Fixed afterwards

Found while cleaning up for this repo. Each has a test.

**Onboard**
- Starting it on a folder of images crashed at once, and so did the live mode with preview windows. The real runs used a separate script that didn't have the bug.
- There are no longer two live modes. The one that is left also writes a log, which is why older runs couldn't be traced.
- The ground filter margin is 0.20 now. The fix from the test round had never made it into this code.
- Distances to marker posts used the numbers of a different camera.

**Offboard**
- Merging compares whole groups. The fix from the test round was lost, so I wrote it again. It is only tested on made-up data.
- Running the background step twice crashed.
- If a crop showed two objects, the second one's map replaced the first one's. In the July report the dish page has a map titled "marker_post".
- After merging again, old descriptions could be attached to the wrong objects.
- If a call to Gemini failed, that object was never asked about again.
- Gemini sometimes called a marker post an object and then named it "ArUco marker post". Those are caught now.
- Landmarks could spill onto a second page. The rules ask for one page each.
- The total number of sightings counted some crops twice.

I also removed things that never did anything, such as comparing numbers from two models that can't be compared.
