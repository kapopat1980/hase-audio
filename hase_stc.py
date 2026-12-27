"""HASE-STC: authenticated audio payload hiding with syndrome-trellis coding (recommended variant).

Encryption : AES-256-GCM, keys derived per message with HKDF-SHA256 (as in hase.py).
Embedding  : +/-1 LSB matching on all samples. A keyed permutation spreads the samples; the
             sender assigns each sample the cost (a+1)^-4 from its local second-difference
             activity, and a binary syndrome-trellis code (stc.c) embeds the bits at minimum
             total cost. The receiver needs no costs: it reads the syndrome of the permuted LSBs.
A 160-bit header (salt + encrypted length) occupies the first HEAD_SAMPLES permuted samples.
Requires a C compiler (cc) the first time it is imported.
"""
import ctypes, os, struct, subprocess, sys, tempfile
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from hase import _hkdf, _stream, _uniform, _bits, read_wav, write_wav, SALT, TAG, HEAD

W, P, H = 4, 4, 8                 # activity half-window, cost exponent, STC constraint height
HEAD_SAMPLES = 8 * HEAD           # header embedded at 1 bit per 8 samples
MAX_RATE = 0.5                    # body bits per available sample


def _lib():
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stc.c")
    so = os.path.join(tempfile.gettempdir(), "hase_stc_%d.so" % os.path.getmtime(src))
    if not os.path.exists(so):
        subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-o", so, src, "-lm"])
    L = ctypes.CDLL(so); L.stc_embed.restype = ctypes.c_double
    return L
_L = _lib()
_p = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def costs(x):
    """Cost of a +/-1 change at each sample: (a+1)^-P, a = sum of |second differences| over 2W+1 samples."""
    v = x.astype(np.int64); q = np.pad(v, 1, mode="reflect")
    d = np.abs(q[:-2] - 2 * v + q[2:]).astype(np.float64)
    c = np.concatenate([[0], np.cumsum(np.pad(d, W, mode="reflect"))])
    return (c[2 * W + 1:] - c[: -2 * W - 1] + 1.0) ** -P


def capacity_bytes(n_samples):
    return int(MAX_RATE * (n_samples - HEAD_SAMPLES)) // 8 - TAG


def _perm(key, n):
    return np.argsort(_uniform(_hkdf(key, None, b"HASE-STC permutation"), n), kind="stable")


def _seed(key, info):
    return ctypes.c_uint64(int.from_bytes(_hkdf(key, None, info, 8), "little"))


def _code(xb, rho, bits, seed):
    y = np.zeros(len(xb), np.uint8); m = np.ascontiguousarray(bits, np.uint8)
    r = _L.stc_embed(_p(xb), _p(rho), len(xb), _p(m), len(m), H, seed, _p(y))
    if r < 0:
        raise RuntimeError("syndrome coding failed (%d)" % r)
    return y


def _read(yb, m, seed):
    out = np.zeros(m, np.uint8); yb = np.ascontiguousarray(yb, np.uint8)
    _L.stc_extract(_p(yb), len(yb), m, H, seed, _p(out)); return out


def embed(cover, message, key):
    x = np.asarray(cover, dtype=np.int16)
    if len(message) > capacity_bytes(len(x)):
        raise ValueError("payload exceeds capacity")
    salt = os.urandom(SALT)
    kenc, klen = _hkdf(key, salt, b"encrypt"), _hkdf(key, salt, b"length")
    body = AESGCM(kenc).encrypt(bytes(12), message, salt)
    ln = bytes(a ^ b for a, b in zip(struct.pack(">I", len(body)), _stream(klen, 4)))
    pm = _perm(key, len(x)); xs = x[pm]; rho = costs(x)[pm]
    xb = (xs & 1).astype(np.uint8); yb = np.empty_like(xb)
    hs = slice(0, HEAD_SAMPLES); bs = slice(HEAD_SAMPLES, len(x))
    yb[hs] = _code(xb[hs], np.ascontiguousarray(rho[hs]), _bits(salt + ln), _seed(key, b"stc-header"))
    yb[bs] = _code(xb[bs], np.ascontiguousarray(rho[bs]), _bits(body), _seed(key, b"stc-body") )
    v = xs.astype(np.int32); flip = yb != xb
    s = np.where(np.unpackbits(np.frombuffer(os.urandom(len(v) // 8 + 1), np.uint8))[: len(v)] == 1, 1, -1)
    s = np.where(v >= 32767, -1, np.where(v <= -32768, 1, s))
    v = np.where(flip, v + s, v)
    y = x.copy(); y[pm] = v.astype(np.int16)
    return y


def extract(stego, key):
    y = np.asarray(stego, dtype=np.int16); pm = _perm(key, len(y)); yb = (y[pm] & 1).astype(np.uint8)
    head = np.packbits(_read(yb[:HEAD_SAMPLES], HEAD, _seed(key, b"stc-header"))).tobytes()
    salt, ln = head[:SALT], head[SALT:]
    kenc, klen = _hkdf(key, salt, b"encrypt"), _hkdf(key, salt, b"length")
    n = struct.unpack(">I", bytes(a ^ b for a, b in zip(ln, _stream(klen, 4))))[0]
    if n < TAG or 8 * n > MAX_RATE * (len(y) - HEAD_SAMPLES):
        n = TAG
    body = np.packbits(_read(yb[HEAD_SAMPLES:], 8 * n, _seed(key, b"stc-body"))).tobytes()
    return AESGCM(kenc).decrypt(bytes(12), body, salt)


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
