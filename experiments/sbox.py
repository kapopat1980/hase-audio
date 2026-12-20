"""Cryptographic quality of the chaos-permuted S-box considered for an earlier design."""
from scipy.integrate import odeint
import os,json,sys,hashlib,numpy as np
from sbox_metrics import nl,du
AES_SBOX = [99,124,119,123,242,107,111,197,48,1,103,43,254,215,171,118,202,130,201,125,250,89,71,240,173,212,162,175,156,164,114,192,183,253,147,38,54,63,247,204,52,165,229,241,113,216,49,21,4,199,35,195,24,150,5,154,7,18,128,226,235,39,178,117,9,131,44,26,27,110,90,160,82,59,214,179,41,227,47,132,83,209,0,237,32,252,177,91,106,203,190,57,74,76,88,207,208,239,170,251,67,77,51,133,69,249,2,127,80,60,159,168,81,163,64,143,146,157,56,245,188,182,218,33,16,255,243,210,205,12,19,236,95,151,68,23,196,167,126,61,100,93,25,115,96,129,79,220,34,42,144,136,70,238,184,20,222,94,11,219,224,50,58,10,73,6,36,92,194,211,172,98,145,149,228,121,231,200,55,109,141,213,78,169,108,86,244,234,101,122,174,8,186,120,37,46,28,166,180,198,232,221,116,31,75,189,139,138,112,62,181,102,72,3,246,14,97,53,87,185,134,193,29,158,225,248,152,17,105,217,142,148,155,30,135,233,206,85,40,223,140,161,137,13,191,230,66,104,65,153,45,15,176,84,187,22]
def lorenz(state, t, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    return [sigma*(y-x), x*(rho-z)-y, x*y-beta*z]
 
def generate_chaotic_sequence(seed_256bit: bytes, n_samples: int) -> np.ndarray:
    """Generate n_samples values from Lorenz oscillator seeded by 256-bit seed."""
    seed_floats = np.frombuffer(seed_256bit[:24], dtype=np.float64)[:3]
    seed_floats = seed_floats / (np.max(np.abs(seed_floats)) + 1e-9) * 5.0
    t_span = np.linspace(0, (n_samples + 1000) * 0.005, n_samples + 1000)
    sol    = odeint(lorenz, seed_floats, t_span)
    return sol[1000:, 0]   # discard 1000 transient steps
 
rng=np.random.default_rng(7); R={'chaos':[], 'random':[]}
for i in range(int(os.environ.get("SBOX_N",10000))):
    q=generate_chaotic_sequence(hashlib.sha3_256(rng.bytes(48)).digest(),256+0)
    if not np.isfinite(q).all(): continue
    s=np.array(AES_SBOX)[np.argsort(q[:256])]; R['chaos'].append((nl(s),du(s)))
    s=rng.permutation(256); R['random'].append((nl(s),du(s)))
o={k:dict(n=len(v),nl=[int(np.min(v,0)[0]),float(np.mean(v,0)[0]),int(np.max(v,0)[0])],du=[int(np.min(v,0)[1]),float(np.mean(v,0)[1]),int(np.max(v,0)[1])]) for k,v in R.items()}
o['aes']=[int(nl(AES_SBOX)),int(du(AES_SBOX))]; print(o); json.dump(o,open('sbox.json','w'))
