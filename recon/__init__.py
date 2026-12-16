"""recon: a low-poly 3D model of an object from a phone video.

Run it with  python -m recon.generate video.mp4  or in the browser with  python -m streamlit run app.py

generate.py runs the files in this order:
    frames.py        sharp frames from the video, and the best ones for the guesses
    segment.py       the object in every frame (U^2-Net finds it, SAM 2 follows it)
    maskcheck.py     leaves out frames whose mask suddenly changes shape
    cli.py           my own SfM, with features.py, tracks.py, geometry.py, sfm.py, bundle_adjust.py, postprocess.py
    cache.py         keeps masks and cameras between runs (--reuse)
    vggt.py          a second camera finder (VGGT)
    jury.py          decides between the two camera finders, closes the loop
    cameras.py       runs the camera step and gives the chosen cameras
    triposg.py       a shape guess from one frame (TripoSG)
    hunyuan.py       a guess from several frames (Hunyuan3D-2mv)
    guesses.py       makes the guesses and quick fits each one
    fit.py           places, sizes and shapes the best guess to the outlines
    refine.py        finds the table and stands the model on it
    meshclean.py     a closed, low-poly mesh
    texture.py       colours from the video
    measure.py       the real size: marker sheet or label volume
    export.py        the model files
    rescale.py       real size afterwards, from a ruler measurement
    preview.py       the preview picture
    quality.py       the verdict and what to film differently
    gpu.py           graphics card memory and warnings
"""
