"""The preview picture: the input frame and the model from three sides, flat shaded so the facets show."""
import numpy as np

from .export import yup_to_zup


def save_preview(mesh, path, image=None, title="", face_colors=None):
    """Save the preview, in the video's colours if face_colors is given, else grey."""
    import matplotlib
    matplotlib.use("Agg")                              # draws to a file, no window needed
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    v = mesh.vertices - mesh.bounds.mean(0)
    tri = yup_to_zup(v)[mesh.faces]                    # y up turned to z up, a turn and not a mirror
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([0.5, -0.5, 0.7]) / np.linalg.norm([0.5, -0.5, 0.7])
    shade = plt.cm.Greys(0.25 + 0.65 * np.clip(np.abs(n @ light), 0.15, 1))
    if face_colors is not None:                 # the colour, a little darker where the light is low
        lit = 0.55 + 0.45 * np.clip(np.abs(n @ light), 0, 1)
        shade = np.column_stack([np.clip(np.asarray(face_colors) / 255.0 * lit[:, None], 0, 1),
                                 np.ones(len(lit))])
    r = np.abs(v).max()

    panels = 4 if image is not None else 3
    fig = plt.figure(figsize=(3.3 * panels, 3.6))
    k = 1
    if image is not None:
        ax = fig.add_subplot(1, panels, k)
        ax.imshow(np.asarray(image))
        ax.set_axis_off()
        ax.set_title("input", fontsize=9)
        k += 1
    for az in (-60, 30, 120):
        ax = fig.add_subplot(1, panels, k, projection="3d")
        ax.add_collection3d(Poly3DCollection(tri, facecolors=shade, edgecolor=(0, 0, 0, 0.08), linewidth=0.2))
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
        ax.set_zlim(-r, r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(15, az)
        ax.set_axis_off()
        k += 1
    if title:
        fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=90)
    plt.close(fig)


