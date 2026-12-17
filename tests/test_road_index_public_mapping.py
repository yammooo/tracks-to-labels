import json
from pathlib import Path
import tempfile
import unittest

from tracklabel.datasets.road_index import (
    _frame_time_sha256,
    _resolve_public_mapping,
    _text_sha256,
    _timestamp_sequence_sha256,
    _verified_frames,
)


def _entry(clip, segment, timestamps, verified_frames):
    return {
        "road_clip_sha256": _text_sha256(clip),
        "waymo_segment_sha256": _text_sha256(segment),
        "timestamp_sequence_sha256": _timestamp_sequence_sha256(timestamps),
        "verified_frame_sha256": [
            _frame_time_sha256(frame, timestamps[frame - 1]) for frame in verified_frames
        ],
    }


class PublicRoadMappingTests(unittest.TestCase):
    def test_hash_mapping_resolves_local_names_and_verifies_frame_times(self):
        clips = ("private-clip-a", "private-clip-b")
        segments = ("private-segment-a", "private-segment-b")
        timestamps = [1_000_000, 1_100_000, 1_200_000]
        public = {
            "schema_version": 1,
            "hash_algorithm": "sha256",
            "entries": [
                _entry(clips[0], segments[0], timestamps, (1, 3)),
                _entry(clips[1], segments[1], timestamps, (1, 2, 3)),
            ],
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "training" / "camera_image"
            image_dir.mkdir(parents=True)
            for segment in segments:
                (image_dir / f"{segment}.parquet").touch()

            public_text = json.dumps(public)
            self.assertNotIn(clips[0], public_text)
            self.assertNotIn(segments[0], public_text)
            self.assertNotIn(str(timestamps[0]), public_text)
            resolved = _resolve_public_mapping(public, clips, root)

        self.assertEqual(resolved[clips[0]]["segment_context_name"], segments[0])
        self.assertEqual(resolved[clips[0]]["waymo_split"], "training")
        image_rows = [{
            "key.segment_context_name": segments[0],
            "key.frame_timestamp_micros": timestamp,
        } for timestamp in timestamps]
        raw = {"_label_vocabularies": {"agent": ["Ped", "Vehicle"]}}
        entry = {"frames": {
            "1": {"annos": {"a": {"agent_ids": [0]}}},
            "2": {"annos": {"b": {"agent_ids": [1]}}},
            "3": {"annos": {"c": {"agent_ids": [0]}}},
        }}
        verified, count = _verified_frames(clips[0], entry, resolved[clips[0]], image_rows, raw)
        self.assertEqual(verified, {"1": timestamps[0], "3": timestamps[2]})
        self.assertEqual(count, len(timestamps))

        image_rows[0]["key.frame_timestamp_micros"] += 1
        with self.assertRaisesRegex(ValueError, "timestamp sequence"):
            _verified_frames(clips[0], entry, resolved[clips[0]], image_rows, raw)


if __name__ == "__main__":
    unittest.main()
