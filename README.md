# WT-EXAFS Studio

A serverless, scientifically rigorous **Wavelet Transform EXAFS (WT-EXAFS)** analysis studio powered by **Rust → WebAssembly** and **React**.  
All computations, file parsing, OriginPro exports, and publication-grade figure generation run **100% locally in your browser** — no backend server, no data upload, and no installation required.

🌐 **Live Web App:** https://sm-woo.github.io/WT-EXAFS/

---

## Key Features

### 1. Scientifically Rigorous Wavelet Engine (`wtexafs-core`)
- **4 Wavelet Modes**
  - **Complex Morlet** (Funke et al., 2005) — exact admissibility-corrected mother with closed-form energy moments
  - **Continuous Cauchy** (Muñoz et al., 2003) — `gammaln`-stabilized for high orders ($n$ up to 500+), exact asymmetric half-height widths
  - **FEFF Local Phase/Amplitude Filter** (`feff_local_filter`) — separable 1D convolution with $\Delta E_0$ shift, Debye–Waller damping ($\sigma^2$), and zero-DC subtraction
  - **FEFF Funke (2007) Mother** (`feff_funke2007`) — dimensionless scale $s$-axis path-matching diagnostics
- **Unified Fourier, Scale & Normalization Contract**
  - Independent scale normalization ($L^2$, $L^1$, $C_\psi$ admissibility) and mother normalization (`native` / `unit_l2`)
  - Explicit $R'$ axis basis selection (`kernel_frequency` vs. `single_tone_ridge` ridge-shift correction)
  - Fast linear FFT convolution (`uniform_fft`), `uniform_direct`, and true trapezoidal `nonuniform_direct` quadrature (preserves native non-uniform $\Delta k$)
  - EXAFS Fourier transform with $k_0 > 0$ physical phase factor $e^{-2ik_0R'}$
- **Cone of Influence (COI) & Resolution Overlays**
  - Exact data-support COI $\eta(b, q)$ with peak-detection guard (excludes COI-invalid regions)
  - $1\sigma$ (energy centroid) and FWHM (spectral mode) resolution ellipses & $R'_{\mathrm{Nyq}}$, $\Delta R_{\mathrm{range}}$ indicators
- **Rigorous Inverse Wavelet Transform (iWT) & ROI Filtering**
  - Exact $dq$ Jacobian reconstruction with $R_{\mathrm{sq}}$ and $\mathrm{NRMSE}$ diagnostics
  - Interactive rectangular/elliptical ROI filtering with raised-cosine soft edge taper

### 2. Broad EXAFS Input Support & Data Integrity (`wtexafs-io`)
- **Larix (`.larix`)** — pure-Rust gzip/JSON parser supporting sectioned `##LARIX:` (`b64ndarray` + `_xasgroups`) and legacy JSON sessions
- **Athena (`.prj`, `.chi`, `.chik*`)** — group selection and automatic `w_in` tracking
- **XDI (`.xdi`) & ASCII (`.txt`, `.csv`, `.dat`)** — interactive column preview, delimiter auto-detection, and automatic **double $k$-weighting protection** ($k^{w_{\mathrm{target}} - w_{\mathrm{in}}}$)
- **FEFF (`feffNNNN.dat`)** — FEFF 6/8/9/10 scattering path parser
- **Non-destructive Axis Quality Guard** — detects non-uniform $\Delta k$, gaps, duplicates, and non-monotonic multi-scans without silently sorting or merging

> **Note:** `WT-EXAFS Studio` does not perform background subtraction (AUTOBK). For $\mu(E)$-only files, extract $\chi(k)$ in Larix or Athena first.

### 3. OriginPro-First Exports & Publication Figures
- **OriginPro Multi-Sheet `.xlsx`** (`WT_Mag`, `WT_XYZ`, `k_space`, `R_space`, `Metadata_Resolution`) with fixed $Z[i, j] = W(R'_i, b_j)$ convention and blank cells for masked/COI-invalid regions
- **17-Digit Matrix CSV & XYZ Long-Format** (bundled with `.meta.json` provenance)
- **Lossless Complex `.npz`** (raw `complex128` arrays readable by `numpy.load`)
- **Batch Export `.zip`** (per-sample `.xlsx` + COI-filtered `summary_peaks.csv`)
- **3-Panel Publication Figure**: **Vector PDF** (pure-Rust vector axes/contours/ellipses + lossless raster heatmap) and **600 DPI PNG**
- Optional direct local folder saving via the browser File System Access API (Chrome/Edge)

---

## Architecture

```text
WT-EXAFS/
├── rust/
│   ├── wtexafs-core/   # Wavelets, CWT/iWT, FT, COI, resolution, synthetic EXAFS
│   ├── wtexafs-io/     # ASCII/Larix/Athena/FEFF parsers, OriginPro & Vector PDF/SVG exports
│   ├── wtexafs-wasm/   # wasm-bindgen bindings & in-browser LRU session store
│   └── fixtures/       # Numerical parity oracle & HAMA demo spectrum
├── app/
│   └── frontend/       # Vite + React + TypeScript 3-panel interactive canvas UI
└── .github/workflows/
    └── deploy.yml      # Automated Rust WASM + Vite build to GitHub Pages
```

- Total deployed static bundle: **~2.3 MB** raw (**~0.95 MB** gzipped over HTTP).

---

## Local Development & Building

### Prerequisites
- [Rust](https://rustup.rs/) with `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- [`wasm-pack`](https://rustwasm.github.io/wasm-pack/)
- [Node.js](https://nodejs.org/) (v20+)

### Run Rust Test Suite
```bash
cd rust
cargo test --workspace
```

### Build WASM + Frontend
```bash
cd app/frontend
npm install
npm run build:all
```

### Local Preview / Dev Server
```bash
cd app/frontend
npm run preview   # Serve production dist/ at http://localhost:4173
# or
npm run dev       # Vite dev server (HMR) at http://localhost:5173
```

---

## References

- H. Funke, A. C. Scheinost, M. Chukalina, *"Wavelet analysis of extended x-ray absorption fine structure data"*, **Phys. Rev. B** 71, 094110 (2005).
- H. Funke, M. Chukalina, A. C. Scheinost, *"A new FEFF-based wavelet for EXAFS data analysis"*, **J. Synchrotron Rad.** 14, 426–432 (2007).
- M. Muñoz, P. Argoul, F. Farges, *"Continuous Cauchy wavelet transform analyses of EXAFS spectra: A qualitative approach"*, **Am. Mineral.** 88, 694–700 (2003).

---

## License

See [LICENSE](LICENSE).
