# Track L: library policies and references (23 Dec 2026)

No timing runs. Source checks are in `paper/SOURCES_CHECK.md` with file, line and commit.

## Findings
- deal.II v9.7.1 has a degree condition: `evaluation_kernels.h` line 116 picks even-odd when
  p + n_q > 4 (lines 46-57), and the transform-to-collocation path used for Gauss quadrature
  with n_q <= 3p/2 + 1 also uses even-odd (lines 1837-1858, 2153-2165). With n_q = p+2: even-odd
  from p = 2, a symmetric non-even-odd kernel at p = 1. The paper's "no degree threshold" was wrong.
- libCEED 6be5a17: even-odd only when both 1D dimensions are >= 10 (`ceed-ref.h` line 18,
  `ceed-ref-basis.c` lines 19-31), or when `CEED_CONTRACT_USE_EVEN_ODD` is set. Every CPU backend
  we compare (ref, blocked, opt, avx, xsmm; serial and blocked) delegates its basis to the ref
  implementation, so all run the direct contraction at p <= 8. The threshold's comment says it was
  set from Apple M4 measurements (even-odd up to 0.63x around order 4, break-even near order 8).
  Shakti runs must not set `CEED_CONTRACT_USE_EVEN_ODD`; record the environment.

## Paper sentences changed (main.tex, Sec. 2)
1. deal.II: "use it with no degree threshold" -> "use it at every degree [K&K]; deal.II 9.7.1
   selects it whenever p + n_q > 4, i.e. from p = 2 for n_q = p+2, and a symmetric non-even-odd
   kernel at p = 1".
2. libCEED: added that the blocked, opt, avx and xsmm backends delegate their basis to the ref
   implementation, and the `CEED_CONTRACT_USE_EVEN_ODD` exception.
3. "opposite fixed policies (even-odd at every degree, ...)" -> "different fixed policies
   (even-odd from p = 2, ...)".

## References added to refs.bib (16 new, 32 total, keys unique)
All DOIs resolved on Crossref (title, first author, year compared; none retracted or corrected);
arXiv entries checked on export.arxiv.org:
ren2026 (published: IEEE Access 14, 2026, DOI 10.1109/ACCESS.2026.3675604), panigrahi2024
(published: JPDC 192, 2024), panigrahi2025 (arXiv 2512.08571 v3), moxey2016, cantwell2011mmnp,
cantwell2011cf, low2016, yotov2005, hammer2015, abel2022, thonnes2023, still2025 (arXiv 2509.10226),
heinecke2016, swirydowicz2019 (published: IJHPCA 33(4), 2019), waypoint2026 (arXiv 2610.34914 v2),
wang2026 (arXiv 2608.09175).
Not verified: none. Not cited in the text yet (Mohit writes the prose).
