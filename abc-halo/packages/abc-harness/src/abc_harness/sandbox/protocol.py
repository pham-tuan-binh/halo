"""Pickle-free message codec and pipe channel between parent and child."""

from __future__ import annotations

import json
import os
import select
import struct
from typing import Any

import numpy as np

MAX_HEADER_BYTES = 16 << 20
MAX_TOTAL_BLOB_BYTES = 512 << 20
ALLOWED_DTYPES = frozenset(
    {"|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f2", "<f4", "<f8", "|b1"}
)


class ProtocolError(Exception):
    pass


def _enc(o: Any, blobs: list) -> Any:
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    if isinstance(o, np.ndarray):
        a = np.ascontiguousarray(o)
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        if a.dtype.str not in ALLOWED_DTYPES:
            raise TypeError(f"cannot send array of dtype {a.dtype}")
        blobs.append(a)
        return {"__nd__": len(blobs) - 1, "dtype": a.dtype.str, "shape": list(a.shape)}
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (list, tuple)):
        return [_enc(x, blobs) for x in o]
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if not isinstance(k, str):
                raise TypeError(f"dict keys must be str, got {type(k).__name__}")
            out[k] = _enc(v, blobs)
        return out
    raise TypeError(f"cannot encode object of type {type(o).__name__}")


def _dec(o: Any, blobs: list) -> Any:
    if isinstance(o, list):
        return [_dec(x, blobs) for x in o]
    if isinstance(o, dict):
        if "__nd__" in o and "dtype" in o and "shape" in o and len(o) == 3:
            i, dt, shape = o["__nd__"], o["dtype"], o["shape"]
            if not isinstance(i, int) or not (0 <= i < len(blobs)) or dt not in ALLOWED_DTYPES:
                raise ProtocolError("bad array reference")
            if not isinstance(shape, list) or not all(isinstance(s, int) and s >= 0 for s in shape):
                raise ProtocolError("bad array shape")
            buf = blobs[i]
            dtype = np.dtype(dt)
            n = 1
            for s in shape:
                n *= s
            if n * dtype.itemsize != len(buf):
                raise ProtocolError("array size mismatch")
            return np.frombuffer(buf, dtype=dtype).reshape(shape)
        return {str(k): _dec(v, blobs) for k, v in o.items()}
    return o


def encode(obj: Any) -> list:
    blobs: list = []
    tree = _enc(obj, blobs)
    header = json.dumps(
        {"m": tree, "b": [int(a.nbytes) for a in blobs]}, separators=(",", ":")
    ).encode()
    return [struct.pack("<I", len(header)) + header] + [
        memoryview(a).cast("B") if a.nbytes else b"" for a in blobs
    ]


def roundtrip(obj: Any) -> Any:
    """encode + decode without a pipe (used by the inprocess sandbox so both
    modes see identical types: tuples become lists, arrays are copied)."""
    parts = encode(obj)
    header = json.loads(bytes(parts[0][4:]))
    blobs = [bytearray(p) for p in parts[1:]]
    return _dec(header["m"], blobs)


class Channel:
    """One direction pair of pipes.  Not thread-safe; strictly request/response."""

    def __init__(self, rfd: int, wfd: int):
        self.rfd = rfd
        self.wfd = wfd

    def send(self, obj: Any) -> None:
        for part in encode(obj):
            mv = memoryview(part)
            while len(mv):
                n = os.write(self.wfd, mv)
                mv = mv[n:]

    def _read_exact(self, n: int) -> bytearray:
        buf = bytearray(n)
        mv = memoryview(buf)
        pos = 0
        while pos < n:
            k = os.readv(self.rfd, [mv[pos:]])
            if k == 0:
                raise EOFError("channel closed")
            pos += k
        return buf

    def recv(self) -> Any:
        (hlen,) = struct.unpack("<I", bytes(self._read_exact(4)))
        if hlen > MAX_HEADER_BYTES:
            raise ProtocolError("header too large")
        try:
            header = json.loads(bytes(self._read_exact(hlen)))
            sizes = header["b"]
            tree = header["m"]
        except (ValueError, KeyError, TypeError, RecursionError) as e:
            raise ProtocolError(f"malformed header: {e}") from None
        if not isinstance(sizes, list) or not all(isinstance(s, int) and s >= 0 for s in sizes):
            raise ProtocolError("malformed blob sizes")
        if sum(sizes) > MAX_TOTAL_BLOB_BYTES:
            raise ProtocolError("message too large")
        blobs = [self._read_exact(s) for s in sizes]
        try:
            return _dec(tree, blobs)
        except RecursionError:
            raise ProtocolError("message nested too deeply") from None

    def poll(self, timeout: float | None) -> bool:
        r, _, _ = select.select([self.rfd], [], [], None if timeout is None else max(0.0, timeout))
        return bool(r)

    def close(self) -> None:
        for fd in (self.rfd, self.wfd):
            try:
                os.close(fd)
            except OSError:
                pass
