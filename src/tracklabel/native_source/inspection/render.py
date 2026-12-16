"""Read the released LOKI binary XYZ/intensity PLY files."""

from pathlib import Path
import struct


def read_points(path: Path):
    with path.open("rb") as source:
        header = []
        while True:
            line = source.readline()
            if not line:
                raise ValueError(f"{path}: incomplete PLY header")
            try:
                entry = line.decode("ascii").strip()
            except UnicodeDecodeError as error:
                raise ValueError(f"{path}: unsupported PLY header") from error
            header.append(entry)
            if entry == "end_header":
                break
        try:
            vertex = next(i for i, line in enumerate(header) if line.startswith("element vertex "))
            count = int(header[vertex].split()[2])
        except (StopIteration, ValueError, IndexError) as error:
            raise ValueError(f"{path}: unsupported PLY vertex declaration") from error
        properties = []
        for line in header[vertex + 1:]:
            if line.startswith("element ") or line == "end_header":
                break
            properties.append(line)
        expected = [f"property float {name}" for name in ("x", "y", "z", "intensity")]
        if header[:2] != ["ply", "format binary_little_endian 1.0"] or properties != expected or count < 0:
            raise ValueError(f"{path}: expected little-endian float XYZ/intensity vertices")
        data = source.read(count * 16)
        if len(data) != count * 16:
            raise ValueError(f"{path}: truncated PLY vertices")
    return struct.iter_unpack("<ffff", data)
