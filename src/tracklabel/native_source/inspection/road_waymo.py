"""Timestamp alignment shared by ROAD native RGB and point readers."""


def aligned_frames(groups, timestamps):
    current = next(groups, None)
    for timestamp in timestamps:
        while current is not None and current[0] < timestamp:
            current = next(groups, None)
        if current is not None and current[0] == timestamp:
            yield current[1]
            current = next(groups, None)
        else:
            yield []
