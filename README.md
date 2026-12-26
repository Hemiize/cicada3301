<h1 align="center">
<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/title-light.svg">
  <img alt="cicada3301" src="assets/title-dark.svg" width="279">
</picture>
</h1>

<p align="center">Tools and a full attack log for the unsolved pages of the Liber Primus, the runic book from the Cicada 3301 puzzles.</p>

<p align="center">
  <a href="#quick-start">Quick start</a>
·
  <a href="#where-things-stand">Where things stand</a>
·
  <a href="#leads">Leads</a>
·
  <a href="#ruled-out">Ruled out</a>
·
  <a href="#layout">Layout</a>
·
  <a href="docs/ANALYSIS.md">Full log</a>
</p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: light) and (max-width: 640px)" srcset="assets/output-light-phone.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/output-light.svg">
  <source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="assets/output-dark-phone.svg">
  <img alt="solved.py reads the raw runes and writes the plaintext under them, word by word. Section 0, Atbash, starts with: A WARNNG. BELIEUE NOTHNG FROM THIS BOOC. Sections 1 and 3 follow with the Vigenère key DIVINITY and a shifted Atbash." src="assets/output-dark.svg" width="100%">
</picture>
</p>

The Liber Primus' first pages were solved by the community; sections 7–15 (12,956 runes, 2,896 words) have resisted every attempt since 2014. This repository has a **reproducer** (`src/solved.py` decrypts every publicly solved section straight from the raw runes) and an **attack log**: more than 430 scripts, each with its result file and a planted-plaintext control, and [`docs/ANALYSIS.md`](docs/ANALYSIS.md), every round of tests with what was tried and what came out.

> [!NOTE]
> **No plaintext.** Nothing here decrypts sections 7–15. What it offers is a measured fingerprint of the cipher, a list of leads graded by how well they hold up, and a long list of cipher families excluded with working controls.

## Quick start

```powershell
git clone https://github.com/Hemiize/cicada3301.git
cd cicada3301\src
python -I solved.py
pip install -r ..\requirements.txt
```

`solved.py` needs only the standard library; the attack scripts need numpy, scipy, numba, mpmath and Pillow. Run scripts from `src/` with `python -I <script>.py`; each reads the transcription from `data/` and writes its result next to the repository root. A local **progress dashboard** serves the graded evidence, hypotheses and the analysis log at `http://127.0.0.1:8377`:

```powershell
python -I dashboard\server.py
```

## Where things stand

| | |
| :--- | :--- |
| Solved sections 0–6, 16–17 | Reproduced from the runes by `solved.py` (Atbash, Atbash + shift, Vigenère with F-skips, the prime-totient stream, plaintext) |
| Section 10 number grid | Explained: the 4×4 grid is \|3301 − prime(Fₙ)\| for the Fibonacci numbers, read as a spiral |
| Sections 7–15 | **Unsolved**; flat in every statistic except one |
| The one anomaly | Only **86 doubled runes** (0.66 %) where a random or added-key text gives 3.45 % |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: light) and (max-width: 640px)" srcset="assets/anomaly-light-phone.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/anomaly-light.svg">
  <source media="(prefers-color-scheme: dark) and (max-width: 640px)" srcset="assets/anomaly-dark-phone.svg">
  <img alt="Bar chart against the chance level of 3.45 percent. Doubled runes: 0.66 percent. Runes repeated five places later: 6.93 percent in words with an even rune sum, 2.95 percent in words with an odd one." src="assets/anomaly-dark.svg" width="100%">
</picture>
</p>

The deficit means the encipherer looked at the previous cipher rune and avoided repeating it. No additive or autokey scheme with a text-independent key produces it.

## Leads

Graded in an independent audit that recounted everything on both halves of the text. None gives a decoder.

| Lead | Grade | What it is |
| :--- | :--- | :--- |
| **Five-apart echo + parity split** | probably real | Inside a word, a rune equals the rune five places later more often than chance. Even-sum words carry the echo at the full English rate (6.93 %); odd-sum words carry none (2.95 %). |
| **First-rune avoidance** | probably real | Odd-sum words of equal length, up to five apart, almost never start with the same rune: 2 of 522 pairs against about 18 expected. |
| **Word lengths without order** | firm | The word-length histogram looks like English, but the layout carries no word order. |
| Sharing among nearby even-sum words | weak | About one nearby pair in five to ten seems to share a key; one stretch in section 14 stands out but cannot be read. |

## Ruled out

Each with planted controls the test recovers: periodic keys up to about 500, key restarts at clause/line/paragraph/page/section, block and Hill ciphers, finite-memory autokeys; about 40 number-theoretic streams at every offset, 84,000 formula sequences, all of the OEIS as additive/multiplicative/step keys; PRNG seeds (Python, NumPy, MSVC, glibc, Java), passphrase-hash and RC4 streams, LFSRs and linear recurrences mod 29; running keys from Emerson, the Mabinogion, Blake, *Liber AL* and the King James Bible; per-word shifts, affine maps, Quagmire alphabets, 448,438 keyword-mixed alphabets, the Wheatstone clock cipher and earlier cipher runes as key at any lag. The complete list with the numbers is in [`docs/ANALYSIS.md`](docs/ANALYSIS.md).

## Layout

| Path | What |
| :--- | :--- |
| `src/` | Every script (`lp.py` core library, `solved.py` reproducer, `track.py` dashboard tracker) |
| `*.txt` in the root | Result files, one per script run |
| `data/` | Transcription, key list, OutGuess messages, key texts |
| `dashboard/` | Local progress dashboard |
| `oeis_cache.npz` | 278,885 OEIS sequences, cached for the key sweeps |
| `docs/ANALYSIS.md` | The full analysis log |

`src/fetch_material.py` downloads the larger outside material (OEIS, Gutenberg texts, page images) into `downloads/`, with progress and SHA-256 checks; that folder is not committed.

## Sources and credits

- Rune transcription and key list: the community transcription from [rtkd/iddqd](https://github.com/rtkd/iddqd).
- `oeis_cache.npz` is derived from [OEIS](https://oeis.org), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and stays under that license.
- Emerson's *Essays* and *Liber AL vel Legis* are public-domain texts used as test keys.
- Other public work reporting the same fingerprint: [jens-wedin/liber-primus](https://github.com/jens-wedin/liber-primus), [Leo-Y-Zhang/LiberPrimusAnalysis](https://github.com/Leo-Y-Zhang/LiberPrimusAnalysis), open-liber-primus, susurr.app/cicada.

## License

Code and write-up: [MIT](LICENSE). Data files keep the terms of their sources (see above).
