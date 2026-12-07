import binascii
import struct
import zlib

from fukugan.cli import main


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = binascii.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def oversized_png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 40000, 40000, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(b"\x00"))
        + png_chunk(b"IEND", b"")
    )


def test_calibrate_rejects_oversized_image_without_traceback(tmp_path, capsys):
    image = tmp_path / "oversized.png"
    image.write_bytes(oversized_png())

    rc = main([
        "calibrate",
        "--left", str(image),
        "--right", str(image),
        "--out", str(tmp_path / "out"),
    ])

    captured = capsys.readouterr()
    assert rc == 2
    assert "could not read images" in captured.err
    assert str(image) in captured.err
    assert "Traceback" not in captured.err
