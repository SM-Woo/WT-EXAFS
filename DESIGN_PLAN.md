# WT-EXAFS Redesign & Implementation Plan (v2 — Scientifically Verified)

> **목표**: `HAMA_WT-EXAFS` (2003, Fortran/Tkinter)와 `wtEXAFS-020` (2023, Python/Tkinter)의 역공학·소스 분석 및 사전 과학 검토(`astra_plan_review.md`) 결과를 반영하여, **수학적으로 엄밀하고, 실시간 연산이 가능하며, OriginPro 메인 워크플로우와 자체 논문급 3-Panel 시각화를 모두 지원하는 차세대 WT-EXAFS 코어 라이브러리 + 로컬 웹 앱**을 구축한다.

---

## 1. 핵심 설계 목표 및 스코프

| 항목 | 목표 및 기준 |
|---|---|
| **아키텍처** | **2-Tier 구조**: 순수 Python 코어 라이브러리(`wtexafs`) 먼저 구축 → FastAPI + React/Plotly 로컬 웹 앱으로 래핑 |
| **주 워크플로우** | **OriginPro 내보내기 (Main)** — $Z[i,j]=W(R'_i, b_j)$ 규약 고정 Matrix/Virtual Matrix/XYZ `.xlsx`/`.csv`/`.txt` + 완전한 출처 메타데이터 + 17자리 텍스트/원시 백업 |
| **보조 워크플로우** | **자체 논문급 시각화 (Secondary)** — 3-Panel 동기화 뷰(상단 $k^w\chi(k)$ + 윈도우, 좌측 $|\text{FT}|$, 중앙 2D WT) + 600 DPI PNG / SVG / PDF |
| **성능 / 인터랙션** | 선형 FFT 기반 CWT 및 분리 컨볼루션으로 고속 계산 → 슬라이더 조작 시 디바운스 실시간 프리뷰 + 최종 해시 일치 정밀 결과 잠금 |
| **수학적 엄밀성** | 단일 푸리에/스케일/부호 계약, $L^1$/$L^2$ 정규화 분리, 정확한 Morlet/Cauchy/FEFF 수식, 지지율 $\eta(b,q)$ 기반 COI, 야코비안 $dq$ 기반 iWT |
| **입력 포맷** | **Larix (`.larix`)**, Athena (`.prj`, `.chi`, `.chik*`), `.xdi`, `.txt`/`.csv`/`.dat`, `feffNNNN.dat` *(단, $\mu(E)$만 있고 $\chi(k)$가 없는 파일의 배경 제거(AUTOBK)는 미지원 — 명확한 추출 안내 제공)* |
| **해상도 오버레이** | 2D WT 지도 위에 커널 에너지 폭 $\sigma_k(R'), \sigma_R(R')$ (보정 Morlet 닫힌 형식, Cauchy 비대칭 반높이 폭, FEFF 수치 모멘트) + COI 음영 + $R'_{\rm Nyq}, \Delta R_{\rm range}$ 표시 |
| **FEFF 웨이블릿** | **Phase 2에서 2개 알고리즘 분리 구현**: ① Funke et al. (2007) 원문 재현 모드(무차원 $s$ 축) + ② 국소 FEFF 위상/진폭 정합 필터 모드($R$ 축) |

---

## 2. 수학 및 수치 계약 (`wtexafs` 코어 라이브러리)

### 2.1 단일 푸리에·스케일·부호·거리 축 계약 (F1)
- **푸리에 관례**: $\widehat{f}(\omega) = \int_{-\infty}^{\infty} f(k)\,e^{-i\omega k}\,dk$, 역변환 계수 $\frac{1}{2\pi}$.
- **전처리된 분석 신호**: $f(k) = v(k)\,k^{w_{\rm target}}\chi(k) = v(k)\,k^{w_{\rm target}-w_{\rm in}} y_{\rm in}(k)$ ($v(k)$는 실제 적용된 apodization 창).
- **기호 분리**: 통상 dilation $s > 0$와 역스케일 $q = 1/s = \dfrac{2R'}{\omega_c} > 0$를 엄격히 구별한다.
  - $R'$: 위상 미보정 유사거리(Å), $R_{\rm true}$: 실제 결합 거리(Å), $b$: $k$-축 좌표(Å⁻¹).
  - $q, R' > 0$만 유효하며 $R'=0$ 행은 제외하거나 `NaN` 처리한다 (HAMA의 $R=0$ 클램프는 `hama_compat` 모드에만 격리).
- **연속 웨이블릿 변환 정의**:
  $$W_p(b, q) = q^p \int f(k)\,\overline{\psi\!\left(q(k - b)\right)}\,dk, \qquad p = \frac{1}{2}\;(L^2),\quad p = 1\;(L^1)$$
- **선형 FFT 컨볼루션 커널**: $h_q(t) = q^p\,\overline{\psi(-qt)}$를 사용하여 $N_{\rm FFT} \ge N_x + N_h - 1$ 선형 컨볼루션으로 계산한다. **복소 출력에는 `irfft` 사용을 금지**하고 전체 복소 IFFT(또는 등가의 두 실수 채널)를 사용한다.
- **EXAFS FT 계약**: WT와 동일한 전처리 신호 $f(k)$ 및 부호를 사용하며, $k_0 > 0$ 시작 배열에 대한 FFT에서는 위상 인자 $e^{-2ik_0R'}$를 반드시 반영한다.

### 2.2 모함수 정규화 vs 스케일 정규화 (F2)
- 모함수의 **단위에너지 정규화**($\psi \leftarrow \psi / \|\psi\|_2$)와 **스케일 지수**($p=1/2$ vs $p=1$)를 독립 옵션으로 분리한다.
- **능선 이동(Ridge Shift) 명시**:
  - 무한 복소 단일톤 $e^{i\omega_t k}$에 대해 $W_p$의 응답은 $q^{p-1}|\widehat{\psi}(\omega_t/q)|$이며, 능선 위치는 $z_* = \arg\max_{z>0} z^{1-p}|\widehat{\psi}(z)|$에서 $R'_{\rm ridge} = \frac{\omega_t}{2}\frac{\omega_c}{z_*}$로 나타난다.
  - $L^1$ ($p=1$)은 단일톤 피크 위치가 무편향($z_* = \kappa$ 또는 $n$)이나, $L^2$ ($p=1/2$)에서는 Morlet $z_* \approx (\kappa + \sqrt{\kappa^2 + 2/\sigma^2})/2$, Cauchy $z_* = n + 1/2$로 이동한다(예: Morlet $\kappa=5, \sigma=1$에서 $-1.92\%$; Cauchy $n=4$에서 $-11.1\%$).
  - UI와 출력 메타데이터에 **정규화 모드($L^1$/$L^2$/$C_\psi$)**와 **$R'$ 축 기준(커널 주파수 기준 vs 단일톤 능선 보정 기준)**을 명시한다.
  - $1/\sqrt{C_\psi}$는 에너지 적분 배율이며, 서로 다른 설정·색상 범위 간 껍질 높이 비를 배위수 비로 오해하지 않도록 비교 뷰에서는 공통 설정 및 공통 절대 색상축을 제공한다.

### 2.3 지원 모웨이블릿 (3계열, 4모드)

#### (1) Complex Morlet Wavelet (Funke et al. 2005)
$$\psi_M(x) = \frac{1}{\sigma\sqrt{2\pi}}\,e^{-\frac{x^2}{2\sigma^2}}\left(e^{i\kappa x} - c\right), \quad u=\kappa\sigma,\quad c=e^{-u^2/2},\quad x = q(k-b),\quad q = \frac{2R'}{\kappa}$$
- 단위에너지 노름: $D = 1 + c^2 - 2c\,e^{-u^2/4}$, $\|\psi_M\|_2^2 = \dfrac{D}{2\sqrt{\pi}\sigma}$, $\widehat{\psi}_M(z) = e^{-\sigma^2(z-\kappa)^2/2} - c\,e^{-\sigma^2 z^2/2}$.
- 계산 엔진과 모웨이블릿 미리보기가 단일 함수를 공유한다.

#### (2) Continuous Cauchy Wavelet (Muñoz et al. 2003, F3)
$$\psi_C(x) = \left(1 - ix\right)^{-(n+1)} \equiv \left(\frac{i}{x + i}\right)^{n+1}, \quad q = \frac{2R'}{n}\;(n > 1/2,\;\text{문헌 프리셋 } n > 1)$$
- `complex128` 배정밀도 연산.
- 푸리에 변환 및 $L^2$ 노름:
  $$\widehat{\psi}_C(z) = \frac{2\pi}{\Gamma(n+1)} z^n e^{-z}\mathbf{1}_{z>0}, \qquad \|\psi_C\|_2^2 = \frac{\sqrt{\pi}\,\Gamma(n+1/2)}{\Gamma(n+1)}$$
- 큰 $n$에서는 `scipy.special.gammaln` 기반 로그비로 오버플로를 방지한다. (Muñoz 원문은 $\psi_C$에 $L^1$ 스케일링 $q=1/s$ 사용.)

#### (3) FEFF-Based Wavelet — 2개 독립 알고리즘으로 분리 (F5)
1. **Mode 3A — Funke et al. (2007) 원문 재현 모드 (`feff_funke2007`)**:
   - 특정 경로의 FEFF 이론 $k^3\chi^{\rm theor}(k)$에서 증가 구간의 극대값을 스플라인으로 이어 포락선 $E(k)$를 만들고, 최대점 이후에 반쪽 가우스를 결합한다.
   - 모델과 $E(k)\cos(2kr + \varphi)$의 상관을 최대화하는 $(r, \varphi)$를 구해 고정된 모함수 $\psi_{\rm FEFF}(k) = E(k + k_{\rm grav})\,e^{i[2(k+k_{\rm grav})r + \varphi]}$를 구성한다.
   - **무차원 스케일 $s$ 축**으로 이동·스케일링하여 **$s = 1$에서의 경로 정합 여부**를 진단한다 (Å 단위 $R$ 축과 엄격히 분리; 스케일별 FFT 가능; 영평균 잔차 기록).
2. **Mode 3B — 국소 FEFF 위상/진폭 정합 필터 모드 (`feff_local_filter`)**:
   - `feffNNNN.dat`에서 총 위상 $\phi_{\rm FEFF}(k) = \text{real}[2\text{phc}] + \text{phase}[\text{feff}]$ (위상 언랩 또는 복소 산란인자 보간, 외삽 금지)와 유효 진폭 $F_{\rm eff}(k)$를 추출한다.
   - $\psi_{\rm loc}(k; b, R) = G_q(k-b)\left[A(k)\,e^{i(2Rk + \phi_{\rm FEFF}(k))} - c_0(b, R)\right]$:
     - `phase_only`: $A(k) = 1$ (위상 정합 전용)
     - `full_amplitude`: $A(k)$에 진폭 포락선 포함 (중복 감쇠 방지 계약 적용)
     - 각 행에서 $c_0(b, R) = \frac{\int G_q A e^{i(2Rk+\phi)}dk}{\int G_q dk}$로 DC 응답 0 보장.
   - **고속 분리 컨볼루션 최적화 (A4)**: $G_b(k)=G_q(k-b)$이고 $A,\phi$가 $k$에만 의존하므로 3D 텐서(144 MB)를 만들지 않고, 각 $R$에서 $(f \cdot A e^{-i(2Rk+\phi)}) * G_q$와 $f * G_q$ 두 번의 1D 컨볼루션으로 분리 계산한다.
   - **해석 신뢰성 가드레일**: $\Delta E_0$ 보정식 $k' = \sqrt{k^2 - \Delta E_0/(3.81\,\text{eV}\,\text{Å}^2)}$ 슬라이더/기록 제공, 경로 메타데이터(`R_eff`, 흡수/산란 원자, FEFF 버전, 해시) 저장, "사전 경로 선택에 의한 확증 편향 주의" 안내 및 무모델 지도/대안 경로 대조 권장.

### 2.4 자동 해상도 계산 및 지도 오버레이 (F4, A1)
- **보정 Morlet 정확한 에너지 중심모멘트** ($t = e^{-u^2/4}$, $D = 1 + c^2 - 2ct$):
  $$V_x = \frac{\sigma^2}{2} + \frac{ct\,\kappa^2\sigma^4}{2D}, \quad \mu_z = \frac{\kappa(1 - ct)}{D}, \quad V_z = \frac{1}{2\sigma^2} + \frac{\kappa^2(1 - ct/2)}{D} - \mu_z^2$$
  $$\sigma_k(R') = \frac{\sqrt{V_x}}{q}, \qquad \sigma_R(R') = \frac{q\sqrt{V_z}}{2}$$
  - 작은 $u$에서는 상쇄 오차를 검사하고 수치 적분과 교차 검증한다. FWHM 토글 시 **반축**은 전폭의 절반($\sqrt{2\ln 2}\,\sigma$)으로 표시한다.
- **Cauchy 비대칭 해상도**:
  $$\sigma_k = \frac{1}{q\sqrt{2n-1}}, \quad \bar{R}_{\rm kernel} = \frac{q}{2}(n+1/2), \quad \sigma_R = \frac{q}{4}\sqrt{2n+1}, \quad \sigma_k\sigma_R = \frac{1}{4}\sqrt{\frac{2n+1}{2n-1}}$$
  - 가우스 FWHM 배율을 적용하지 않고, 에너지 밀도의 실제 **반높이 좌·우 교점**을 구해 비대칭 폭과 모드($qn/2$) 대비 중심 오프셋을 표시한다.
- **FEFF 해상도**:
  - Mode 3B는 커널별 $(\mu_k, \mu_\omega, \sigma_k, \sigma_R)$을 수치 2차 모멘트 및 반높이 교점으로 계산한다. Mode 3A의 무차원 $s$ 축에는 Å 단위 주파수 폭을 올리지 않는다.
- **COI(Cone of Influence) & 한계선 (A1)**:
  - 일괄 상수 대신 **실제 데이터 지지율** $\eta(b, q) = \dfrac{\int_{\rm measured}|\psi_{q,b}|^2 dk}{\int_{\mathbb{R}}|\psi_{q,b}|^2 dk}$ (및 taper 가중 $v^2$ 유효 지지율)를 계산한다.
  - COI 임계값(기본 예: $\eta < 0.85$ 또는 $1 - e^{-1}$) 미만 영역은 **2D 맵 음영 처리 + 피크 탐지 및 요약표에서 기본 제외**하며, 내보내기 마스크에도 동일 기록한다.
  - 균일 격자의 $R'_{\rm Nyq} = \dfrac{\pi}{2\delta k}$와 실측폭 기반 EXAFS 거리 분리 척도 $\Delta R_{\rm range} \simeq \dfrac{\pi}{2L}$를 함께 표시한다 (비균일 입력은 원본 최대 간격·국소 공백을 별도 표기하며 재보간으로 상한을 상향하지 않음).

### 2.5 엄밀한 역웨이블릿 변환 (iWT) 및 ROI 필터링 (F6)
- $p=1/2$ 계수 기준으로 합성 연산자는
  $$Tf(k) = \int_0^\infty \!\int_{\mathbb{R}} W_{1/2}(b, q)\,\psi_{q,b}(k)\,db\,dq, \qquad dq = \frac{|ds|}{s^2} = \frac{2}{\omega_c}\,dR'$$
  - 실수 입력에 대해 $f_{\rm rec}(k) = \dfrac{2\,\mathrm{Re}(Tf)}{C_+ + C_-}$ ($C_\pm = \int_0^\infty |\widehat{\psi}(\pm\omega)|^2 \frac{d\omega}{\omega}$; Cauchy는 $C_- = 0$, 보정 Morlet은 $C_- > 0$).
  - $L^1$ 계수는 먼저 $W_{1/2} = W_1 / \sqrt{q}$로 환원하며, $1/\sqrt{C_\psi}$ 이중 보정을 방지한다.
  - 내부 합성은 크롭 전 유효 $b$ 영역과 원본 복소 계수를 사용하고, $b$와 $R'$ 모두 실제 셀 폭 사다리꼴 가중치를 적용한다.
- **오차 지표**: 비교 대상은 전처리 신호 $f = v k^w \chi$로 고정하고, $R_{\rm sq} = \frac{\sum d_j |f_j - \tilde{f}_j|^2}{\sum d_j |f_j|^2}$와 $\mathrm{NRMSE} = \sqrt{R_{\rm sq}}$를 **항상 병기**하며(예: $R_{\rm sq}=1\% \iff \mathrm{NRMSE}=10\%$), 대역 외/DC 결손 잔차를 분리 보고한다.
- **ROI 마스크**: $0 \le M(b, R') \le 1$ (부드러운 경계 taper 지원)을 복소 계수에 곱해 재구성하며, $M$과 $1-M$ 합성의 합이 전체 합성과 일치하는지 검증한다.
- $b, R$-종속 FEFF 필터(Mode 3B)는 이산 쌍대 프레임 조건수 검증 전까지 iWT 대상에서 명시적으로 제외한다.

---

## 3. 입력 파서 & 데이터 무결성 계약 (A2)

| 입력 포맷 | 파싱 및 무결성 검증 규칙 |
|---|---|
| **이중 $k$-가중 방지** | 모든 입력 열에 대해 입력 가중치 $w_{\rm in}$과 목표 가중치 $w_{\rm target}$을 명시적으로 추적하여 $y_{\rm out} = k^{w_{\rm target}-w_{\rm in}} y_{\rm in}$만 적용한다. 헤더·사용자 선택을 우선하고 확장자(`.chik2`, `.chik3`)는 초기 힌트로만 사용한다. $k=0$에서 음수 지수가 발생하면 해당 점을 명시적으로 제외하거나 원시 $\chi$를 사용한다. |
| **Larix (`.larix`)** | 순수 Python `gzip` + `json` 기반 방어적 파서(단일 JSON 스키마 고정 금지 — 버전별 섹션/중첩 Group/배열 인코딩 검사). 저장된 FT `kweight` 설정값을 `chi` 열에 이미 곱해진 증거로 간주하지 않는다. 세션 내 그룹 목록과 `k`, `chi` 배열을 추출한다. |
| **Athena (`.prj`, `.chi`, `.chik*`, `.xdi`)** | `.prj`는 그룹 목록 추출; $\chi(k)$가 없고 $\mu(E)$만 있는 경우 배경 제거(AUTOBK)를 수행하지 않고 Larix/Athena에서 $\chi(k)$ 추출 후 입력하도록 명확히 안내한다. `.xdi`는 헤더 물리량·단위로 `energy/eV`와 `k/Å⁻¹`을 구분한다. |
| **일반 ASCII (`.txt`, `.csv`, `.dat`)** | 구분자·주석·시작 행 자동 감지 + 열 선택 미리보기. |
| **축 품질 검증** | 유한값(NaN/Inf), 단조 증가, 중복점, 최소 점수, 최대 공백을 검사한다. 비단조 다중 스캔은 무조건 정렬·병합하지 않고 경고/분리한다. 비균일 입력의 $\delta_j = k_{j+1}-k_j$ 중앙값·최대 공백을 기록하고, $k_0 > 0$인 원좌표를 임의로 0부터 재부여하지 않는다. 비균일 직접 사다리꼴 가중치 $d_0 = \delta_0/2$, $d_{N-1} = \delta_{N-2}/2$, $d_j = (\delta_{j-1}+\delta_j)/2$ 적용. |
| **FEFF (`feffNNNN.dat`)** | 일반 `.dat`와 헤더로 자동 구분. FEFF 버전, 열 이름, $R_{\rm eff}$, 흡수/산란 원자, 축퇴도, 유효 $k$ 범위를 파싱한다. |

---

## 4. OriginPro 메인 워크플로우 & 자체 3-Panel 시각화 (A3)

### 4.1 OriginPro 내보내기 계약 (Main Workflow)
- **내부 행렬 규약 고정**: $Z[i, j] = W(R'_i, b_j)$.
  - **Origin Matrix 워크시트**: 좌상단 `(0,0)` 공백, 1행 = 증가하는 $X = b$ (Å⁻¹), 1열 = 증가하는 $Y = R'$ (Å, 또는 Mode 3A 무차원 $s$). 전치·회전 금지.
  - **비균일 격자**: 원좌표 **XYZ** (R행 우선, 행 내 $b$ 증가) 또는 Origin **Virtual Matrix** 포맷 사용 (정규 Matrix 변환 시 보간 이력 명시).
  - **정밀도 계약**: Excel 숫자 셀의 15자리 유효숫자 한계를 명시하고, 비트 수준 무손실이 필요할 때를 위해 **17자리 유효숫자 텍스트(`.csv`/`.txt`) 또는 `.npz` 원시 복소 배열** 백업을 함께 제공한다.
  - **결측/COI 구분**: COI 미충족·원자료 미측정 영역은 숫자 `0`과 구별하여 빈 셀/`NaN` + 별도 마스크로 기록한다.
- **Origin Multi-Sheet `.xlsx` 번들**:
  - `WT_Mag` (2D Matrix), `WT_XYZ` (`k, R, Mag, Real, Imag, COI_valid`), `k_space` (`k, chi_raw, kw_chi, window, iwt_recon`), `R_space` (`R, FT_mag, FT_real, FT_imag`), `Metadata_Resolution` (원본 해시, $w_{\rm in}/w_{\rm target}$, 창/패딩, 커널/축 기준, 피크 좌표, $\sigma_k/\sigma_R$, COI 임계값, 소프트웨어 버전, 계산 ID).
- **배치 내보내기 (`.zip`)**: 다중 그룹/열 일괄 처리 시 샘플별 파일 + `summary_peaks.csv` (COI 적용 피크만 포함) 일괄 생성.
- **좌표 검증 Fixture**: 비대칭 격자 `X=(2,4,9)`, `Y=(1,3)`, $Z_{ij}=100i+j$로 XLSX·XYZ·그림에서 `(9,3)=102`, `(4,1)=1` 좌표 보존을 자동 테스트한다.

### 4.2 자체 3-Panel 논문급 시각화 (Secondary Workflow)
- **3-Panel 축 동기화**: 상단 $k^w\chi(k)$ + 윈도우(및 iWT 재구성) / 좌측 $|\text{FT}|$ / 중앙 2D WT (위상 미보정 $R'$끼리만 좌측 FT와 동기화; FEFF Mode 3A의 $s$ 축은 독립 레이아웃).
- **오버레이**: $\sigma_k(R'), \sigma_R(R')$ 해상도 타원/십자선(다중 마커, $1\sigma$ / FWHM 토글), COI 반투명 음영, $R'_{\rm Nyq}$ 및 $\Delta R_{\rm range}$ 표시, 자동 피크 마커(COI 내부 제외, 경계/동률 경고), `|W|`가 작은 영역의 위상 마스킹.
- **고해상도 내보내기**: `matplotlib` 기반 **PNG (300/600 DPI)**, **SVG**, **PDF**.

---

## 5. 시스템 아키텍처 & 실시간 성능 계약 (A4)

```text
D:\Sync folder\Project\WT-EXAFS\
├── DESIGN_PLAN.md                 # 본 설계 문서 (v2)
├── pyproject.toml                 # Python >= 3.10 패키지 설정
├── src/wtexafs/                   # [Phase 1-2] 순수 Python 코어 라이브러리
│   ├── __init__.py
│   ├── models.py                  # Spectrum, WTParams, WTResult, ResolutionInfo, Provenance
│   ├── wavelets.py                # Morlet, Cauchy, FeffFunke2007, FeffLocalFilter + resolution
│   ├── cwt.py                     # Linear FFT-CWT (복소 IFFT), Direct-Quadrature, FEFF 분리 컨볼루션, iWT
│   ├── fourier.py                 # EXAFS FT (k0>0 위상 보정, 창 선택)
│   ├── synthetic.py               # 2-shell 합성 EXAFS 시뮬레이터
│   ├── compat_hama.py             # HAMA 호환 모드 (회귀 검증 전용, 정규 코어와 격리)
│   ├── io/
│   │   ├── larix.py               # .larix (gzip+JSON) & .prj 방어적 파서
│   │   ├── ascii.py               # Athena .chi/.chik*, .xdi, .txt/.csv + w_in/w_target 추적
│   │   ├── feff.py                # feffNNNN.dat 파서
│   │   └── export_origin.py       # Origin Matrix/XYZ/.xlsx/.zip + 메타데이터
│   └── plotting.py                # 3-Panel matplotlib 고해상도 렌더러
├── tests/                         # [Phase 1-2] 검증 테스트 스위트 (A5)
│   ├── test_wavelets_analytic.py  # 양/음 복소 톤, Cauchy 소거, 보정 Morlet 해상도, L1/L2 능선
│   ├── test_fft_vs_direct.py      # 동일 균일 격자 FFT vs Direct 복소값 일치 (< 1e-12)
│   ├── test_cwt_iwt.py            # iWT 야코비안 dq 수렴, 상보 ROI 마스크(M + (1-M)), R_sq/NRMSE
│   ├── test_hama_compat.py        # hama_reference.py 대비 5.5e-7 (F10.6) 및 내부 고정밀 일치
│   ├── test_feff_wavelets.py      # Funke 2007 s=1 정합 + Local Filter 분리 컨볼루션 + ΔE0 테스트
│   ├── test_io_and_origin.py      # 이중 k-가중 차단, .larix/.chi 파싱, 비대칭 Origin 좌표 fixture
│   └── test_performance.py        # p50/p95 계산 시간 및 메모리 벤치마크
├── app/                           # [Phase 3] 로컬 웹 앱
│   ├── backend/                   # FastAPI (인메모리 세션 캐시, 계산/업로드/내보내기 API)
│   └── frontend/                  # Vite + React + TypeScript + Plotly.js
└── scripts/
    └── launch_app.py              # 원클릭 로컬 서버 실행 + 브라우저 자동 오픈
```

- **실시간 인터랙션 계약**:
  - 50 ms 디바운스(최대 ~20 req/s) + `AbortController`로 이전 요청 취소.
  - 프리뷰 중 다운샘플/자동 컬러 스케일 변경으로 피크 점프가 오해되지 않도록 프리뷰 배지 표시 및 **최종 파라미터 해시·요청 ID가 일치한 정밀 결과만 피크·ROI·내보내기에 잠금**.

---

## 6. 단계별 구현 로드맵

1. **Phase 1 — 코어 엔진 & 입출력 (`src/wtexafs` + `tests/`)**:
   - F1–F4, F6 및 A1–A4의 수학·I/O·Origin 내보내기 계약 구현 및 단위/복소 회귀/HAMA 호환 테스트 전체 통과.
2. **Phase 2 — FEFF 웨이블릿 2종 & 3-Panel 렌더러**:
   - F5의 `feff_funke2007`(무차원 $s$ 축)과 `feff_local_filter`(분리 컨볼루션 $R$ 축) 구현 및 검증 + `synthetic.py` + `plotting.py`.
3. **Phase 3 — 로컬 웹 앱 (FastAPI + React/Plotly)**:
   - 실시간 슬라이더, 3-Panel 동기화 뷰, $\sigma_k/\sigma_R$ 해상도 타원·COI 음영 오버레이, Larix 그룹 선택기, FEFF 패널, OriginPro/Figure 원클릭 내보내기.
4. **향후 확장 (Nice-to-Have / Post-v1)**:
   - ROI 적분 단면($\int |W|^2 db$, $\int |W|^2 dR'$), 후보 FEFF 경로 간 정규화 복소 상관행렬/혼동행렬, 반복 스캔/블록 재표집 기반 피크 위치 신뢰구간 추정.
