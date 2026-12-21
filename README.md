# Hotel Booking Cancellation Prediction & Research Platform

An academic research platform, interactive **Angular 22 dashboard**, and **Flask REST API** evaluating machine learning models on the Antonio et al. (*Hotel Booking Demand*) dataset (119,390 records).

---

## 🔬 Research Context & Integrity

### 1. Dataset Overview
* **Source**: Antonio, de Almeida, and Nunes (2019) Hotel Booking Demand dataset.
* **Volume**: 119,390 total bookings spanning July 2015 to August 2017:
  * **City Hotel (H2)**: 79,330 bookings (41.7% raw cancellation rate)
  * **Resort Hotel (H1)**: 40,060 bookings (27.8% raw cancellation rate)
* **Target Variable**: `is_canceled` (0 = Check-Out / Stayed, 1 = Canceled). Overall baseline cancellation rate: **37.0%**.

### 2. Critical Findings & Data Leakage Remediation
* **Target Leakage**: Columns `reservation_status` (Check-Out, Canceled, No-Show) and `reservation_status_date` directly reveal the target outcome with 100% certainty. These are strictly excluded (`ALWAYS_DROP`).
* **The 26.8% Duplicate Contamination Finding**:
  * **31,994 exact duplicate rows** exist in the raw dataset (25,902 in City Hotel, 6,092 in Resort Hotel).
  * In naive random splits, duplicates appear across both train and test partitions, resulting in row memorization and inflated performance scores.
* **Operational Feature Ablation**:
  * Post-booking variables (`assigned_room_type`, `booking_changes`, `days_in_waiting_list`) were isolated as `RISKY` and tested via an ablation study to verify whether their removal degrades generalization.

### 3. The Three Evaluation Protocols
* **Protocol 1 (P1 - Random Split, Raw Data)**: Standard 80/20 random stratified split on raw data with duplicates present. Matches literature conventions but yields overly optimistic metrics ($\text{AUC-ROC} \approx 0.959$–$0.962$) due to duplicate leakage.
* **Protocol 2 (P2 - Random Split, Deduplicated Data)**: All 31,994 exact duplicates removed before an 80/20 stratified split. AUC-ROC adjusts to $\approx 0.942$ (Resort) and $\approx 0.830$ (City).
* **Protocol 3 (P3 - Time-Based Split, Deduplicated Data)**: Strict chronological split on deduplicated data. Models train on past bookings (up to Feb 2017) and are evaluated strictly on future unseen arrivals. Represents genuine real-world production performance ($\text{AUC-ROC} \approx 0.888$ for Resort, $\approx 0.837$ for City; F1 drops to $0.55$–$0.62$).

### 4. Gate 1 Academic Check: TabNet vs. GBDTs
* TabNet (tabular deep learning) was reproduced to verify literature claims (published AUC-ROC $\approx 0.862$ on Resort, $\approx 0.846$ on City).
* Our reproduced TabNet under P1 reached $0.9428$ (Resort) and $0.9299$ (City), showing that published differences stem from differing preprocessing or hyperparameters.
* Gradient-boosted decision trees (**CatBoost**, **XGBoost**, **LightGBM**, **Random Forest**) consistently outperform TabNet while training in seconds rather than requiring GPU training loops.

### 5. Project Scope
* **Stage 1**: Binary classification: will this booking cancel (`is_canceled`)?
* **Stage 2**: Time-to-cancellation with competing risks: *when* will it cancel or no-show? See the next section.
* **Deployed Stage 1 model**: `HistGradientBoostingClassifier` trained on an 80/20 random split of the raw data for fast interactive demonstration. For genuine production generalization, refer to Protocol 3 benchmarks.

---

## ⏳ Stage 2: Time-to-Cancellation (DC-CRH)

### Model: Dual-Clock Competing-Risk Hazard boosting (DC-CRH)
A discrete-time survival model. Every booking's life, from booking day to arrival day, is cut into intervals. One multiclass
gradient-boosted classifier (scikit-learn `HistGradientBoostingClassifier`) predicts for each interval the probability
of **survive / cancel / no-show**. Multiplying these hazards gives a full survival curve and two cumulative incidence curves per booking.

### What is new compared with the target paper
The target paper (Duong & Phan 2026, *Information Technology & Tourism* 28:54) used TabNet for classification and **DeepHit**
for survival analysis (C-index **0.812**): a single event type, predicted once at booking time. DC-CRH adds:

| # | Contribution | Why it matters |
|---|---|---|
| 1 | **Competing risks**: cancellation and no-show are separate outcomes | They need different actions (re-confirmation vs. overbooking buffer) |
| 2 | **Dual clock**: intervals cut on days-since-booking *and* days-before-arrival, with the arrival day isolated | Cancellations spike on fixed countdown days (arrival day: 762, 3 days before: 528); a single elapsed clock blurs this for long-lead bookings |
| 3 | **On-the-books demand features**: rooms already held for the same night, hotel cancellation rate and booking volume over the previous 30 days | Known by a hotel's booking system at booking time; computed only from events strictly before the booking date (no leakage) |
| 4 | **Dynamic landmark prediction**: remaining risk for a booking still active *N* days before arrival | Revenue managers re-score bookings as arrival approaches |
| 5 | **Recency recalibration**: cloglog correction `log H' = a + b·log H` learned on the newest 15% of training arrivals | Corrects drift in the overall cancellation level; roughly halves calibration error |
| 6 | **Honest evaluation**: deduplicated data, out-of-time split, Antolini Ctd, IPCW Brier vs. a Kaplan-Meier baseline (IPA), calibration, bootstrap CIs, seed stability | Earlier IBS numbers in this repo divided by the wrong count and had no baseline |

### Results (time-dependent C-index, Antolini Ctd; paper DeepHit = 0.812)

| Hotel | P1 random, raw (paper-like) | P2 random, dedup (3 seeds) | **P3 out-of-time, dedup** (95% CI) |
|---|---|---|---|
| H1 Resort | 0.904 | 0.881 ± 0.002 | **0.819** (0.809–0.826) |
| H2 City | 0.920 | 0.843 ± 0.001 | **0.749** (0.741–0.756) |

P3 detail (lower IBS is better; IPA = share of the no-skill Kaplan-Meier error removed):

| Hotel | IBS (KM) | IPA | Arrival AUC | AUC 7d / 30d / 90d | Calibration ECE |
|---|---|---|---|---|---|
| H1 Resort | 0.161 (0.220) | 27.0% | 0.905 | 0.828 / 0.843 / 0.859 | 0.041 |
| H2 City | 0.186 (0.222) | 15.9% | 0.825 | 0.756 / 0.775 / 0.796 | 0.033 |

**Ablation (P3, Ctd / IBS / ECE):**

| Variant | H1 Resort | H2 City |
|---|---|---|
| A. Elapsed clock only (conventional discrete-time) | 0.813 / 0.188 / 0.135 | 0.745 / 0.196 / 0.084 |
| B. + Dual clock | 0.816 / 0.187 / 0.136 | 0.744 / 0.198 / 0.084 |
| C. + On-the-books features | 0.819 / 0.175 / 0.080 | 0.749 / 0.196 / 0.081 |
| D. + Recency recalibration (DC-CRH) | 0.819 / 0.161 / 0.041 | 0.749 / 0.186 / 0.033 |

**Dynamic landmark AUC (P3)**: remaining-risk ranking for bookings still active N days before arrival:

| Days before arrival | H1 static at booking → DC-CRH | H2 static at booking → DC-CRH |
|---|---|---|
| 30 | 0.874 → 0.892 | 0.783 → 0.801 |
| 7 | 0.815 → 0.886 | 0.705 → 0.783 |
| 3 | 0.811 → 0.861 | 0.671 → 0.764 |

**Honest limitations**
* The P1 numbers are inflated by duplicate rows, as in Stage 1; P3 is the number to quote. The paper's split for DeepHit is not confirmed, so the P1 vs. 0.812 comparison is indicative only.
* The dual clock alone adds little to whole-curve metrics. Its benefit shows mainly close to arrival (landmarks at 7 and 3 days); at 14 days in the City hotel the elapsed-only model is slightly better (0.797 vs 0.791).
* No-show ranking is weak (no-shows are 1.2% of bookings; P3 no-show AUC 0.60 Resort, 0.65 City), and recalibration lowers it for the Resort hotel.
* Check-outs are censored exactly at arrival, so censoring depends on lead time. The IPCW weights use a marginal Kaplan-Meier, which assumes independent censoring.
* The deployed model is one unified model for both hotels (P3 test: Ctd 0.780, IBS 0.180, IPA 19.3%, arrival AUC 0.857, ECE 0.042).

### Training Stage 2
```bash
python -m backend.train_survival              # full benchmark + deployed model (~16 min on a laptop CPU)
python -m backend.train_survival --quick      # 15% sample smoke run (~3 min)
pip install -r backend/requirements-research.txt
python -m backend.train_survival --with-legacy  # also re-runs CoxPH / XGBoost-Cox / XGBoost-AFT with the same metrics
```
Run from the project root. It writes `backend/survival_pipeline.joblib`, `backend/survival_metadata.json` and the `stage2`
section of both `metrics.json` files. If the API warns about a scikit-learn version mismatch when loading the model, retrain with the command above.

---

## 🏛️ System Architecture

```
hotel-model/
├── .github/workflows/
│   ├── ci.yml                 # Automated CI: runs backend tests and builds frontend
│   └── pages.yml              # GitHub Pages deployment workflow for Angular frontend
├── backend/
│   ├── app.py                 # Hardened Flask REST API (CORS, validation, batch inference)
│   ├── requirements.txt       # Pinned backend dependencies
│   ├── train_model.py         # Pipeline training script
│   ├── model_pipeline.joblib  # Serialized scikit-learn pipeline
│   ├── model_metadata.json    # Pipeline metadata and training parameters
│   ├── survival_utils.py      # Stage 2 DC-CRH model, dual-clock expansion, booking profiles
│   ├── survival_metrics.py    # Ctd, IPCW Brier/IBS, IPA, td-AUC, calibration, landmarks
│   ├── train_survival.py      # Stage 2 benchmark + deployed model export
│   ├── survival_pipeline.joblib  # Deployed DC-CRH model
│   ├── survival_metadata.json    # DC-CRH metrics, novelties, dataset summary
│   ├── requirements-research.txt # Optional legacy survival baselines
│   ├── data/
│   │   └── metrics.json       # Extracted benchmark, TabNet, and ablation metrics
│   └── tests/
│       ├── __init__.py
│       ├── test_api.py        # Stage 1 API tests
│       ├── test_stage2_api.py # Stage 2 API tests
│       └── test_survival_utils.py # DC-CRH model + metric unit tests
├── frontend/
│   ├── src/
│   │   ├── app/               # Angular 22 standalone components
│   │   │   ├── app.ts         # Logic, signals, and API integration
│   │   │   ├── app.html       # 5 views incl. Stage 2 time-to-cancellation
│   │   │   ├── app.css        # Component stylesheet
│   │   │   └── app.spec.ts    # Frontend unit test suite (9 test cases)
│   │   ├── environments/      # Environment configurations (dev vs prod)
│   │   └── styles.css         # Global design system
│   ├── public/data/
│   │   └── metrics.json       # Bundled static research data for offline/Pages usage
│   ├── angular.json           # Angular CLI workspace configuration
│   └── package.json           # Frontend dependencies & npm scripts
├── start_servers.bat          # One-click Windows development startup script
├── .gitignore                 # Excludes caches, node_modules, and raw datasets
└── README.md                  # Project documentation
```

---

## 💻 Local Development Setup

### Prerequisites
* **Python**: 3.10, 3.11, 3.12, 3.13, or 3.14
* **Node.js**: 20 LTS or 22 LTS
* **npm**: 10 or 11

### 1. One-Click Startup (Windows)
Double-click `start_servers.bat` in the root folder. It starts the Flask backend on port 5000 and the Angular dev server on port 4200.

### 2. Manual Startup

#### Step A: Flask Backend
```bash
# 1. Install dependencies
pip install -r backend/requirements.txt

# 2. Run backend tests
python -m pytest backend/tests -v

# 3. Start Flask API
python backend/app.py
```
*API runs at `http://127.0.0.1:5000`*

#### Step B: Angular Frontend
```bash
# 1. Navigate to frontend directory
cd frontend

# 2. Install dependencies reproducibly
npm ci

# 3. Run unit tests
npx ng test --watch=false

# 4. Start Angular development server
npm start
```
*Frontend runs at `http://localhost:4200`*

---

## 🧪 Testing Commands

### Backend Tests
```bash
python -m pytest backend/tests -v
```
Runs 45 test cases (Stage 1 + Stage 2) covering:
* Health check schema and Stage 1 labeling
* Dataset overview and model listing
* Protocol and hotel benchmark filtering
* Valid single and batch predictions
* Validation for negative lead times, invalid ADR, and unsupported categories
* 503 error handling when the model pipeline is missing (preventing fake predictions)
* Stage 2: dual-clock intervals, person-period targets, curve validity (S + CIFs = 1), recalibration, conditional (landmark) risk, metric correctness (KM, Ctd, IPCW Brier, calibration), and every `/api/stage2/*` endpoint including validation and 503 handling

### Frontend Tests
```bash
cd frontend
npx ng test --watch=false
```
Runs 9 unit tests covering component initialization, title rendering, tab navigation (incl. Stage 2), benchmark filtering, Stage 2 result filtering and chart geometry, preset switching, and offline API error states.

### Frontend Production Build
```bash
cd frontend
npm run build
```
Generates the optimized static distribution inside `frontend/dist/frontend/browser`.

---

## 🐳 Run with Docker Compose

Requires Docker Desktop (running). From the project root:

```bash
docker compose up --build        # build both images and start them
docker compose up -d             # or start in the background
docker compose ps                # backend should show Up (healthy), frontend Up
docker compose down              # stop and remove the containers
```

Open http://localhost:4200. Nginx serves the built dashboard and forwards `/api/*` to the pure PHP 8.4 container, so the live simulator (Stage 1 and Stage 2) works with zero Python runtime. The API is also published at http://localhost:5000/api/health.

| File | Purpose |
|---|---|
| `backend/Dockerfile` | Lightweight `php:8.4-cli-alpine` image serving `index.php`, `src/`, metadata, and exported JSON models (no Python needed at runtime) |
| `frontend/Dockerfile` | Multi-stage: Node 22 builds the Angular dashboard, Nginx serves it |
| `frontend/nginx.conf` | Serves the dashboard and proxies `/api/` to the PHP backend container |
| `frontend/public/app-config.js` | Runtime API address. Empty on GitHub Pages (static mode); the Docker image sets it to the page's own address |
| `compose.yaml` | Runs both services; the frontend starts once the PHP backend health check passes |
| `*/.dockerignore` | Keeps `node_modules`, virtual environments, `*.joblib`, caches, tests, and Git metadata out of the images |

---

## ⚙️ Ansible Container Automation

After starting the containers with `docker compose up -d --build`:

```bash
ansible-galaxy collection install -r ansible/requirements.yml
cd ansible
ansible-playbook -i inventory.ini install_monitoring.yml
# Run again to verify idempotency (expect changed=0, failed=0)
ansible-playbook -i inventory.ini install_monitoring.yml
```

See [ansible/README.md](ansible/README.md) for full details.

---

## 🌐 GitHub Pages Deployment & Actions

### 1. Workflows Included
* **`.github/workflows/ci.yml`**:
  * Triggered on pushes and pull requests to `main`.
  * Runs backend test suite via pytest.
  * Runs Angular unit tests and validates production compilation.
  * Builds both Docker images, starts them with Docker Compose and smoke-tests the dashboard and both prediction APIs.
* **`.github/workflows/pages.yml`**:
  * Triggered on pushes to `main` impacting frontend or manual dispatch.
  * Builds Angular with `--base-href "/${{ github.event.repository.name }}/"`.
  * Deploys static build artifact (`frontend/dist/frontend/browser`) directly to GitHub Pages.

### 2. Setting Up GitHub Pages
1. Push the repository to GitHub:
   ```bash
   git add .
   git commit -m "feat: complete research dashboard with CI and GitHub Pages deployment"
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPOSITORY>.git
   git push -u origin main
   ```
2. Navigate to your repository on GitHub: **Settings** → **Pages**.
3. Under **Build and deployment** → **Source**, select **GitHub Actions**.
4. The deployment workflow will trigger automatically. Inspect progress under the **Actions** tab.
5. Your dashboard will be live at `https://<YOUR_USERNAME>.github.io/<YOUR_REPOSITORY>/`.

### 3. API Separation & Public Site Behavior
* **GitHub Pages hosts static files only** and cannot execute Python or Flask servers.
* **What works out-of-the-box on GitHub Pages**:
  * All research dashboards (Executive Overview, Leakage Analysis, Benchmark Matrix, Gate 1 Check, Ablation Study) function **100%** using the bundled research data (`data/metrics.json`).
* **Live Prediction Simulator on GitHub Pages**:
  * If the Flask backend is not deployed publicly, the simulator displays a clear message stating that live inference requires an active backend. It does **not** generate fake or simulated predictions.
  * To enable live predictions on the public site:
    1. Deploy `backend/` to a cloud service (e.g., Render, Railway, AWS, Fly.io).
    2. Configure the production API URL in `frontend/src/environments/environment.prod.ts` or via `window.__APP_CONFIG__ = { apiUrl: 'https://your-api.onrender.com' };`.
    3. Ensure CORS is configured in `backend/app.py` to allow requests from your GitHub Pages domain.

---

## 📋 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health status, loaded model name, validation metrics, and stage notices |
| `GET` | `/api/overview` | Total bookings, cancellation baseline, duplicate count, protocols |
| `GET` | `/api/models` | Metadata for deployed model and evaluated benchmark algorithms |
| `GET` | `/api/benchmarks` | Full evaluation matrix (filters: `?hotel=H1` and `?protocol=P3`) |
| `GET` | `/api/metrics` | Alias for `/api/benchmarks` |
| `GET` | `/api/tabnet-comparison`| Published TabNet results vs. reproduced tree baselines |
| `GET` | `/api/ablation` | Impact of removing risky post-booking columns under Protocol 3 |
| `GET` | `/api/feature-defaults` | Default baseline values and valid categorical options |
| `POST` | `/api/predict` | Single reservation inference returning probability, risk tier, and heuristic indicators |
| `POST` | `/api/predict/batch` | Vectorized batch inference for up to 100 reservations |
| `GET` | `/api/stage2/summary` | DC-CRH metrics, novelties, paper comparison |
| `GET` | `/api/stage2/benchmarks` | Survival benchmark (filters: `?hotel=H1&protocol=P3`), seed stability, bootstrap CIs |
| `GET` | `/api/stage2/ablation` | Ablation, landmark (dynamic) results, calibration tables |
| `GET` | `/api/stage2/cohorts` | Kaplan-Meier / Aalen-Johansen curves (`?by=hotel\|deposit\|segment\|competing\|timing`) |
| `POST` | `/api/stage2/predict` | Booking + optional `days_elapsed` → survival curve, cancel vs no-show risk, likely cancel window, act-by day, risk drivers |
| `POST` | `/api/stage2/predict/batch` | Up to 100 bookings → tier, risk, median cancel day, act-by day |

---

## ⚖️ License & Citations
* **Dataset**: Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41-49.
* **Paper Comparison**: Evaluated against published TabNet implementations on hotel booking cancellation benchmarks.
