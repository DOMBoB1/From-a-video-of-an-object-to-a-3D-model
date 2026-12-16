"""Join the matches of frame pairs into tracks: one real point and the spot it is in every frame that sees it."""
import numpy as np


class UnionFind:
    """Groups that join when two members match (union find)."""

    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, i: int) -> int:
        """The group's leader."""
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:          # points everyone on the way straight at the leader, so the next find is fast
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a: int, b: int):
        """Join the groups of a and b."""
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class Tracks:
    """All tracks: for each track the spot in each frame, and for each frame which track a spot belongs to."""

    def __init__(self, observations: list[dict[int, int]], num_frames: int):
        self.observations = observations
        self.index = [dict() for _ in range(num_frames)]
        for track_id, obs in enumerate(observations):
            for frame, kp in obs.items():
                self.index[frame][kp] = track_id
        # track ids seen in each frame, for fast counting in sfm.py
        self.frame_track_ids = [np.array(list(d.values()), int) for d in self.index]

    def __len__(self):
        return len(self.observations)

    def track_of(self, frame: int, keypoint: int):
        """The track this spot belongs to, or None."""
        return self.index[frame].get(keypoint)


def build_tracks(num_keypoints: list[int], pair_matches: dict) -> Tracks:
    """Tracks from the matched spots of every frame pair."""
    # every spot of every frame gets one number, so all frames fit in one union find
    offsets = np.concatenate([[0], np.cumsum(num_keypoints)])
    uf = UnionFind(int(offsets[-1]))
    for (i, j), matches in pair_matches.items():
        for a, b in matches:
            uf.union(int(offsets[i] + a), int(offsets[j] + b))     # 12 in frame 0 matches 40 in frame 1: same point

    groups: dict[int, list[int]] = {}
    for node in range(int(offsets[-1])):
        groups.setdefault(uf.find(node), []).append(node)

    observations = []
    for nodes in groups.values():
        if len(nodes) < 2:
            continue
        track = {}
        consistent = True
        for node in nodes:
            frame = int(np.searchsorted(offsets, node, side="right") - 1)
            kp = int(node - offsets[frame])
            if frame in track:              # two spots of one frame in one track cannot be right, so it is dropped
                consistent = False
                break
            track[frame] = kp
        if consistent and len(track) >= 2:
            observations.append(track)
    return Tracks(observations, len(num_keypoints))
