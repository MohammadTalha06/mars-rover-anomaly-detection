# How it works

## On the rover

### Learning the ground

Every frame is split into a 38 x 38 grid. DINOv3 turns each square into a list of numbers that describes how it looks. It was trained without labels so it doesn't know what a hammer is, but it's very good at telling one surface from another.

For the first 20 frames the code just collects squares of ground. After that it compares every new square with the ones it collected, and if nothing in there is similar, it gets marked.

It keeps learning a little after those 20 frames, because the light changes, but only from squares that already look very normal. It also never learns from inside a box it has marked. Before I added that, an object that stayed in view for long enough was slowly learned as ground and then disappeared.

Each camera has its own collection. They used to share one, but the rear camera sees different ground than the front one and it ended up reporting plain ground for a whole run.

### Things in front of the sky

The hammer, the wrench and the dish kept getting missed when they were in front of the sky. I think it's because a dark shape on a bright sky has almost no texture, and texture is mostly what DINOv3 goes by.

So there is a second check, which finds the sky and marks anything that sticks up into it. It gives a lot of false alarms since hills stick up too. I kept it anyway, because in our tests the hammer was never found without it.

### Scoring

Both of these mark too much, so every box then gets scored on six things:

| Check | Weight | What it looks at |
|---|---|---|
| Appearance | 0.30 | how different it is from the ground |
| Context | 0.30 | if it's a single thing with calm ground around it |
| Time | 0.15 | if it was there in earlier frames |
| Texture | 0.15 | if the surface is different from what's around it |
| Shape | 0.10 | if the outline looks man-made |
| Colour | 0.075 | if the colour is unusual for that spot |

The final score is a weighted average. Multiplying them doesn't work, because then one zero removes the object, and the time score is always zero the first time something is seen.

A few things I had to fix in the scoring:

- If the shape check couldn't find an outline it used to give 0, so it was voting against all the real tools. It gives 0.5 now.
- A rock is also still there in the next frame, so the time score only counts when the shape looks unusual as well.
- Colour is compared in LAB instead of HSV, because the ground is nearly grey and the hue of grey is basically random.

### Getting a position

We didn't use a depth sensor, so the position is worked out from the image. It assumes the bottom of the box is on flat ground, and then the lower it is in the image the closer it must be. Together with the rover's own position that gives a point on the map.

The yard isn't flat so this is only rough. If something is above the horizon it can't be worked out at all, and then no position is saved.

## After the drive

### Grouping the crops

The rover takes dozens of crops of the same object. Two crops are put together if they look alike and could also be in the same place. It needs both, because all marker posts look the same, and a hammer can be lying right next to one.

It compares whole groups with each other. The older version went crop by crop, so if A was similar to B and B was similar to C, all three ended up together even if A and C were different things. On one real run that put the dish and the hammer in one group with more than 1,300 crops.

### Naming

One good crop per object goes to Gemini, with up to two other views. It can answer object, marker post, terrain or unsure. The prompt tells it that unsure is fine, and that there can be more than one thing in a photo.

If it says there's nothing there, it gets asked again. It doesn't always give the same answer for the same crop. There was a wooden board that we had checked ourselves, and it dismissed that about one time in five.

### The PDF

The PDF step only does the layout now. It used to calculate some things again by itself and then the report didn't match the data.

## Why there are so many false alarms

Mostly because I left them in. You can remove a false alarm later, but if the rover never saved something there's nothing to go back to. The wrench is in one frame out of 781, and almost every setting that gave a cleaner result would also have removed the wrench.
