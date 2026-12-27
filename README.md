# HASE and HASE-STC: encrypted adaptive LSB audio steganography

Code and results for "Receiver-Recoverable Maps or Syndrome Coding? An Evaluation of Encrypted Adaptive LSB Audio Steganography against Feature-Based and Deep Steganalysis" (L. K. Patil, K. Popat).

Two implementations share the same AES-256-GCM layer (per-message keys from HKDF-SHA256):

- `hase_stc.py` (recommended): +/-1 LSB matching with a binary syndrome-trellis code (`stc.c`) and activity-based costs. Needs a C compiler (`cc`) on first import.
- `hase.py`: split-lattice design with a receiver-recoverable map (map from even samples, embedding in odd samples). Pure Python. The paper shows that a waveform CNN detects it more easily than `hase_stc.py`.

## Use

    pip install -r requirements.txt
    python -c "import os; open('key.bin','wb').write(os.urandom(32))"
    python hase_stc.py embed cover.wav message.bin stego.wav --key key.bin
    python hase_stc.py extract stego.wav recovered.bin --key key.bin

`hase.py` has the same command-line interface.

## Scope

Mono 16-bit PCM WAV is assumed. The payload does not survive lossy compression or resampling.

Tested with Python 3 on Linux; package versions are in `requirements.txt`.

## Reproduce the paper

1. Data: put the speech files in `data/sp/` and ESC-50 in `data/esc/` (so that `data/esc/audio/*.wav` exists).
   - Speech: `clean_train/` of https://github.com/microsoft/MS-SNSD, files in `data_lists/speech_requested.txt`
   - ESC-50: https://github.com/karolpiczak/ESC-50
   - `data_lists/*_used.txt` lists the recordings left after the exclusion rules.
2. Go to `experiments/`, set `HASE_DATA` to the data folder, and compile:
   `gcc -O3 -shared -fPIC -o stego.so stego.c -lm`
3. Run, in this order:

| Script | Output | Paper |
|---|---|---|
| `feat.py` | `f/*.npz` features (uncoded schemes) | – |
| `evaluate.py` | `res.json` | Tables 2–5 |
| `feat_stc.py`, `evaluate_stc.py` | `res_stc.json` (STC schemes 44, 50) | Tables 2–5 |
| `ablation_coding.py` | `res_abl.json` (coding and cost variants) | Table 7 |
| `inform.py` | `inform.json` (HASE-informed detector) | Tables 3–5 |
| `cnn.py` | `cnnr/*.json` (waveform CNN, needs JAX) | Table 6, Fig. 3 |
| `full.py` | `full.json` | Table 8 |
| `recovery_speed.py`, `recovery_stc.py` | `reli.json`, `recovery_stc.json` | Table 1, Sects. 5.1, 5.8 |
| `quality.py` | `pesq.json` | Sect. 5.2 |
| `sbox.py` | `sbox.json` | Sect. 5.7 |

Scheme numbers in `stego.c`: 0–4 uncoded baselines, 10+p split lattice with exponent p (14 = HASE), 44 HASE-STC, 50 STC with derivative cost, 41/42/48 other exponents, 51/53 ideal binary simulators, 52 detectability-model allocation with STC, 54/55 ideal ternary simulators, 20 ternary detectability-model simulator, 30 random-lattice variant. Scheme 21 is an exploratory allocation that is not used in the paper.

CNN example (one condition, three splits): `K0=0 EP=30 python cnn.py speech -24 44 0.2 3`

The outputs used in the paper are in `results/`. Run `python tests/test_hase.py` (after compiling) and `python tests/test_hase_stc.py` from the repository root.

## Licence and citation

See `LICENSE` for the licence of the code. The recordings are not included; they remain under the licences of MS-SNSD and ESC-50.
If you use this code, please cite the paper and the archived release.
