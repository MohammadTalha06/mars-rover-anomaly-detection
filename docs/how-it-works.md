# How it works, and why

## Onboard: finding

### Learning the ground

Each frame is cut into a 38 x 38 grid, and DINOv3 turns every patch into a list of numbers describing how it looks. DINOv3 was trained without labels, so it has no idea what a hammer is. It is just good at telling surfaces apart.

For the first 20 frames the detector only collects patches of ground. After that, each new patch is compared with the collection. Close match: ground. No match: something else.

Two rules keep the collection clean:

- After those 20 frames, a patch is only added if it already looks very normal. Slow changes in light get in, objects don't.
- Patches inside a flagged box are never added. Without this, an object the rover looks at for a while slowly becomes "normal" and disappears. That happened.

Each camera has its own collection. The rear camera sees different ground from the front one, and when they shared one, the rear camera reported plain ground for the whole run.

### The second finder

The hammer, the wrench and the dish kept being missed when they stood against the sky. My best explanation is that a dark shape on a bright sky has almost no texture, and texture is what DINOv3 compares.

So there is a second check that ignores texture completely: find the sky, and flag anything sticking up into it. It makes a lot of false alarms, because hills stick up too. But in testing it was the only reason the hammer was found at all, so it stays.

### Six checks

Both finders flag too much on purpose. Then each box gets six scores.

| Check | Weight | The question |
|---|---|---|
| Appearance | 0.30 | How unlike the ground is it? |
| Context | 0.30 | Is it one separate thing in calm surroundings? |
| Time | 0.15 | Was it there in earlier frames too? |
| Texture | 0.15 | Is its surface different from what's around it? |
| Shape | 0.10 | Does the outline look man-made? |
| Colour | 0.075 | Is the colour unusual for this spot? |

They are averaged, not multiplied. With multiplication a single zero deletes a real object, and "time" is always zero the first time something is seen.

Three details that took a while to get right:

- **"I couldn't measure it" is not "no".** An early bug gave a 0 when no outline was found, so the shape check voted against every real tool. Now it is 0.5.
- **Staying in place proves nothing.** A rock is also still there in the next frame. Time only counts if the shape looks unusual too.
- **Colour uses LAB, not HSV.** The ground is almost grey, and the hue of grey is noise.

### Where is it?

There is no depth camera, so the position comes from geometry. Assume the bottom of the box touches flat ground. The lower it is in the image, the closer it is. Add the rover's own position and you have a point on the map.

The yard isn't flat, so this is rough. When the geometry doesn't work out, for example for anything above the horizon, it gives no position rather than a wrong one.

## Offboard: identifying

### Merging sightings

The rover sees the same object dozens of times. Two crops are treated as the same object if they could be in the same place **and** look alike. Both have to agree. A hammer lying next to a marker post is in the same place but doesn't look like it, and two marker posts look the same but aren't in the same place.

Whole groups are compared, not single crops. The older version linked crops like a chain, so A joined C because both were similar to B. On a real run that pulled the dish and the hammer into one group of more than 1,300 crops.

### Naming

One good crop per object, plus up to two other views, goes to Gemini. It has to choose: object, marker post, terrain or unsure. The prompt tells it that not being sure is better than a confident wrong name, and that one photo can contain several things.

If the answer is "nothing here", it is asked once more. Its answers vary, and the same crop can come back different. A wooden board we had confirmed by eye was dismissed about one time in five.

### The report

The PDF only lays out what the earlier steps worked out. It used to recalculate things by itself, and then the report and the data disagreed.

## The rule behind most of this

**Missing a real object is worse than a false alarm.** A false alarm can be thrown out later. Something the rover never saved is gone.

The wrench is the reason I held on to this. It shows up in exactly one frame. Almost every setting that looked good because it removed false alarms would also have removed the wrench.
