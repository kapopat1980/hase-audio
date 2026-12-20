"""HASE: authenticated audio payload hiding with a receiver-recoverable embedding map.

Encryption : AES-256-GCM, keys derived per message with HKDF-SHA256.
Embedding  : +/-1 LSB matching on odd-indexed samples, chosen by sequential Poisson
             sampling with weights computed from the (never modified) even-indexed samples.
Nothing but the stego WAV and the 256-bit master key is needed for extraction.
"""
import os, struct, wave
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

W, P = 4, 4                       # half window (even samples) and weight exponent
SALT, TAG = 16, 16                # bytes
HEAD = (SALT + 4) * 8             # header bits: salt + encrypted length


def _hkdf(key, salt, info, n=32):
    return HKDF(algorithm=hashes.SHA256(), length=n, salt=salt, info=info).derive(key)


def _stream(key, n):
    """n key-stream bytes: AES-256-CTR, zero initial counter (each key is used once)."""
    return Cipher(algorithms.AES(key), modes.CTR(bytes(16))).encryptor().update(bytes(n))


def _uniform(key, n):
    r = np.frombuffer(_stream(key, 8 * n), dtype="<u8") >> np.uint64(11)
    return (r.astype(np.float64) + 0.5) * 2.0 ** -53


def activity(x):
    """Integer activity a_j of odd sample 2j+1, from even samples only."""
    e = x[0::2].astype(np.int64)[: len(x) // 2]
    p = np.pad(e, 1, mode="edge")
    d = np.abs(p[:-2] - 2 * e + p[2:])
    c = np.concatenate([[0], np.cumsum(np.pad(d, (W - 1, W), mode="edge"))])
    return c[2 * W:] - c[: -2 * W]


def _weights(x):
    b = (activity(x) + 1).astype(np.float64)
    w = np.ones_like(b)
    for _ in range(P):            # repeated products: identical on every IEEE-754 machine
        w = w * b
    return w


def _smallest(score, n):
    """Indices of the n smallest scores, ties broken by index, in order of score."""
    return np.lexsort((np.arange(len(score)), score))[:n]


def _positions_header(key, w):
    return _smallest(_uniform(_hkdf(key, b"HASE-v2", b"header-position"), len(w)) / w, HEAD)


def _positions_body(w, kpos, head, n):
    s = _uniform(kpos, len(w)) / w
    s[head] = np.inf
    return _smallest(s, n)


def capacity_bytes(n_samples):
    return (n_samples // 2 - HEAD) // 8 - TAG


def _bits(b):
    return np.unpackbits(np.frombuffer(b, np.uint8)).astype(np.int16)


def _match(y, idx, bits, rng_bytes):
    v = y[idx].astype(np.int32)
    s = np.where(np.unpackbits(np.frombuffer(rng_bytes, np.uint8))[: len(idx)] == 1, 1, -1)
    s = np.where(v >= 32767, -1, np.where(v <= -32768, 1, s))
    y[idx] = np.where((v & 1) == bits, v, v + s).astype(np.int16)


def _keys(key, salt):
    return [_hkdf(key, salt, i) for i in (b"encrypt", b"position", b"length")]


def embed(cover, message, key):
    """cover: 1-D int16 array; returns the stego array."""
    x = np.asarray(cover, dtype=np.int16)
    if len(message) > capacity_bytes(len(x)):
        raise ValueError("payload exceeds capacity")
    salt = os.urandom(SALT)
    kenc, kpos, klen = _keys(key, salt)
    body = AESGCM(kenc).encrypt(bytes(12), message, salt)     # fresh key per salt, so fixed nonce
    ln = bytes(a ^ b for a, b in zip(struct.pack(">I", len(body)), _stream(klen, 4)))
    y = x.copy()
    w = _weights(x)
    h = _positions_header(key, w)
    b = _positions_body(w, kpos, h, 8 * len(body))
    _match(y, 2 * h + 1, _bits(salt + ln), os.urandom(len(h) // 8 + 1))
    _match(y, 2 * b + 1, _bits(body), os.urandom(len(b) // 8 + 1))
    return y


def extract(stego, key):
    """Returns the message; raises cryptography.exceptions.InvalidTag if anything was altered."""
    y = np.asarray(stego, dtype=np.int16)
    m = len(y) // 2
    w = _weights(y)
    h = _positions_header(key, w)
    head = np.packbits((y[2 * h + 1] & 1).astype(np.uint8)).tobytes()
    salt, ln = head[:SALT], head[SALT:]
    kenc, kpos, klen = _keys(key, salt)
    n = struct.unpack(">I", bytes(a ^ b for a, b in zip(ln, _stream(klen, 4))))[0]
    if n < TAG or 8 * n > m - HEAD:
        n = TAG                   # wrong key or damaged header: fail in the tag check below
    b = _positions_body(w, kpos, h, 8 * n)
    body = np.packbits((y[2 * b + 1] & 1).astype(np.uint8)).tobytes()
    return AESGCM(kenc).decrypt(bytes(12), body, salt)


def read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("16-bit PCM WAV required")
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).copy(), w.getparams()


def write_wav(path, x, params):
    with wave.open(path, "wb") as w:
        w.setparams(params)
        w.writeframes(np.asarray(x, np.int16).tobytes())


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode", choices=["embed", "extract"])
    a.add_argument("wav"); a.add_argument("message"); a.add_argument("out", nargs="?")
    a.add_argument("--key", required=True, help="file holding 32 random bytes")
    q = a.parse_args()
    k = open(q.key, "rb").read(); assert len(k) == 32
    x, par = read_wav(q.wav)
    if q.mode == "embed":
        write_wav(q.out, embed(x, open(q.message, "rb").read(), k), par)
    else:
        open(q.message, "wb").write(extract(x, k))
