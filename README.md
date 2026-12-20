# HASE: receiver-recoverable adaptive LSB matching with authenticated encryption

Code and results for "Receiver-Recoverable Adaptive LSB Matching with Authenticated Encryption for Secure Audio Steganography" (L. K. Patil, K. Popat).

## Use

    pip install -r requirements.txt
    python -c "import os; open('key.bin','wb').write(os.urandom(32))"
    python hase.py embed cover.wav message.bin stego.wav --key key.bin
    python hase.py extract stego.wav recovered.bin --key key.bin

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
| `feat.py` | `f/*.npz` features | – |
| `evaluate.py` | `res.json` | Tables 2–5, 8; Figs. 3, 4 |
| `inform.py` | `inform.json` | Tables 3–6 |
| `full.py` | `full.json` | Table 7 |
| `recovery_speed.py` | `reli.json` | Table 1, Sects. 5.1, 5.7 |
| `quality.py` | `pesq.json` | Sect. 5.2 |
| `sbox.py` | `sbox.json` | Sect. 5.6 |
| `figs.py` | `fig/*.png` | Figures |

The outputs used in the paper are in `results/`. Run `python tests/test_hase.py` from the repository root after compiling.

## Licence and citation

See `LICENSE` for the licence of the code. The recordings are not included; they remain under the licences of MS-SNSD and ESC-50.
If you use this code, please cite the paper and the archived release.
