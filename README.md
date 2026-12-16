# From a video of an object to a 3D model

Film one object by walking around it with a phone. This code turns that plain video
into a complete, low poly 3D model of the object, ready to open in a 3D viewer or
to 3D print (STL, in millimetres when the size is known).

No LiDAR, no AR app, no special camera: only the video. It runs on a laptop
(tested on an RTX 4060 with 8 GB), in about 7 to 10 minutes per video.

## How it works

The video is processed in 8 steps:

1. **Frames**: the sharpest frames are picked from the whole video (up to 80),
   using the variance of the Laplacian as a sharpness score.
2. **Masks**: U²-Net finds the object in one frame and SAM 2 follows it through
   the video, giving a 0/1 mask per frame. Masks that suddenly change shape are left out.
3. **Cameras**: where the phone was in every frame, with Structure from Motion,
   checked against a second camera finder, VGGT. A jury lets the video decide
   which one to trust.
4. **Shape guesses**: generative networks (TripoSG, Hunyuan3D-2mv) guess the full
   shape, back side included, from a few frames.
5. **Fit**: each guess is turned, scaled, moved and stretched until its outline
   matches the object's mask in every frame. The best match wins.
6. **Table**: the model is stood upright on the table found in the scene.
7. **Finish**: repaired, closed and reduced to 6000 triangles without smoothing,
   so edges and rims stay sharp. Colours are projected from the video onto the model.
8. **Verdict**: good, usable or poor.

The networks only guess; the video measures and decides.

## Real size

The real size of the object can be found from the volume written on the label of a
can or bottle, or with the help of an extra printed sheet with markers, placed under
the object while filming.

## Tested on

About 35 videos: around 20 of my own phone videos (cans, bottles, a lighter, a plant,
mugs, objects on the marker sheet) and 14 from Google's Objectron dataset, where the
real sizes are known.
