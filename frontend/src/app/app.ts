import { Component, signal, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpClient } from '@angular/common/http';
import { environment } from '../environments/environment';

export interface BenchmarkRow {
  hotel: string;
  protocol: string;
  model: string;
  auc_roc: number;
  auc_roc_std: number;
  auc_pr: number;
  auc_pr_std: number;
  f1: number;
  f1_std: number;
  accuracy: number;
  accuracy_std: number;
  precision: number;
  precision_std: number;
  recall: number;
  recall_std: number;
  brier: number;
  brier_std: number;
}

export interface TabNetComp {
  hotel: string;
  published_auc_roc: number;
  our_tabnet_auc_roc: number;
  diff_auc_roc: number;
  published_auc_pr: number;
  our_tabnet_auc_pr: number;
  diff_auc_pr: number;
  best_p1_model: string;
  best_p1_auc_roc: number;
}

export interface AblationRow {
  hotel: string;
  features: string;
  auc_roc: number;
  auc_pr: number;
  f1: number;
  accuracy: number;
  precision: number;
  recall: number;
  brier: number;
}

export type TabId = 'overview' | 'benchmarks' | 'gate1' | 'simulator' | 'stage2';

export interface CurvePoint {
  day_from_booking: number;
  days_before_arrival: number;
  conditional_survival: number;
  conditional_cancel_cif: number;
  conditional_noshow_cif: number;
  unconditional_survival: number;
}

/** Chart geometry shared by the Stage 2 SVG charts (viewBox units). */
export const CHART = { w: 560, h: 240, padL: 44, padR: 16, padT: 14, padB: 34 };

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css'
})
export class App implements OnInit {
  // Navigation
  activeTab = signal<TabId>('overview');
  
  // API URL: dynamically resolved from window.__APP_CONFIG__ or Angular environment
  apiUrl: string = '';
  apiOnline = signal<boolean>(false);
  apiStatusText = signal<string>('Checking PHP API connection...');
  modelAccuracy = signal<number>(0.8757);
  modelAucRoc = signal<number>(0.9484);

  // Authentic Research Data Signals
  benchmarks = signal<BenchmarkRow[]>([]);
  tabnetData = signal<TabNetComp[]>([]);
  ablationData = signal<AblationRow[]>([]);
  overviewData = signal<any>(null);
  dataLoaded = signal<boolean>(false);

  // Filters
  selectedHotel = signal<string>('ALL');
  selectedProtocol = signal<string>('ALL');
  selectedMetric = signal<string>('auc_roc');

  // Simulator Form State
  simForm = {
    hotel: 'City Hotel',
    lead_time: 145,
    deposit_type: 'No Deposit',
    customer_type: 'Transient',
    market_segment: 'Online TA',
    distribution_channel: 'TA/TO',
    reserved_room_type: 'A',
    meal: 'BB',
    adr: 110,
    total_of_special_requests: 1,
    required_car_parking_spaces: 0,
    previous_cancellations: 0,
    is_repeated_guest: 0,
    stays_in_week_nights: 3,
    stays_in_weekend_nights: 2,
    adults: 2,
    children: 0,
    arrival_date_month: 'July'
  };

  // ===== Stage 2: Time-to-Cancellation (DC-CRH) =====
  stage2 = signal<any>(null);
  s2Hotel = signal<string>('H1');
  s2CohortMode = signal<'by_hotel' | 'by_deposit' | 'by_segment'>('by_hotel');
  s2DaysElapsed = 0;
  s2Otb = { otb_same_night: 22, recent_cancel_rate_30d: 0.27, recent_bookings_30d: 1800 };
  s2Loading = signal<boolean>(false);
  s2Result = signal<any>(null);
  s2Error = signal<string | null>(null);
  readonly chart = CHART;
  readonly seriesColors = ['#3b82f6', '#f43f5e', '#10b981', '#f59e0b', '#8b5cf6', '#06b6d4'];

  // Prediction State (No fake fallback outputs permitted)
  isPredicting = signal<boolean>(false);
  predictionResult = signal<any>(null);
  predictionError = signal<string | null>(null);

  constructor(private http: HttpClient) {
    // Resolve API URL
    if (typeof window !== 'undefined' && (window as any).__APP_CONFIG__?.apiUrl) {
      this.apiUrl = (window as any).__APP_CONFIG__.apiUrl;
    } else {
      this.apiUrl = environment.apiUrl || '';
    }
  }

  ngOnInit() {
    this.initDataAndHealth();
  }

  initDataAndHealth() {
    if (this.apiUrl) {
      // Check PHP API health
      this.http.get<any>(`${this.apiUrl}/api/health`).subscribe({
        next: (res) => {
          this.apiOnline.set(true);
          const aucPct = res.model_auc_roc ? (res.model_auc_roc * 100).toFixed(1) : '94.8';
          const s2Tag = res.stage_2_loaded ? ' + DC-CRH' : '';
          this.apiStatusText.set(`PHP API Online · HGB (${aucPct}% AUC)${s2Tag}`);
          if (res.model_accuracy) this.modelAccuracy.set(res.model_accuracy);
          if (res.model_auc_roc) this.modelAucRoc.set(res.model_auc_roc);
          this.loadDataFromApi();
        },
        error: () => {
          this.apiOnline.set(false);
          this.apiStatusText.set('PHP API Offline · Static Research Active');
          this.loadStaticResearchData();
        }
      });
    } else {
      // Production without configured API URL
      this.apiOnline.set(false);
      this.apiStatusText.set('Static Mode · PHP API Not Configured');
      this.loadStaticResearchData();
    }
  }

  checkApiHealth() {
    this.initDataAndHealth();
  }

  loadDataFromApi() {
    this.http.get<any>(`${this.apiUrl}/api/benchmarks`).subscribe({
      next: (res) => {
        if (res.benchmarks) {
          this.benchmarks.set(res.benchmarks);
        }
      },
      error: () => this.loadStaticResearchData()
    });

    this.http.get<any>(`${this.apiUrl}/api/tabnet-comparison`).subscribe({
      next: (res) => {
        if (res.comparisons) {
          this.tabnetData.set(res.comparisons);
        }
      }
    });

    this.http.get<any>(`${this.apiUrl}/api/ablation`).subscribe({
      next: (res) => {
        if (res.ablation) {
          this.ablationData.set(res.ablation);
        }
      }
    });

    // Stage 2 research results are bundled with the frontend (same file the API serves)
    this.http.get<any>('data/metrics.json').subscribe({
      next: (data) => { if (data.stage2) this.stage2.set(data.stage2); },
      error: () => this.stage2.set(null)
    });

    this.http.get<any>(`${this.apiUrl}/api/overview`).subscribe({
      next: (res) => {
        this.overviewData.set(res);
        this.dataLoaded.set(true);
      }
    });
  }

  loadStaticResearchData() {
    // Load authentic research metrics extracted from the notebook artifact bundled in public/data/metrics.json
    this.http.get<any>('data/metrics.json').subscribe({
      next: (data) => {
        if (data.benchmarks) this.benchmarks.set(data.benchmarks);
        if (data.comparison) this.tabnetData.set(data.comparison);
        if (data.ablation) this.ablationData.set(data.ablation);
        if (data.overview) this.overviewData.set(data.overview);
        if (data.stage2) this.stage2.set(data.stage2);
        this.dataLoaded.set(true);
      },
      error: (err) => {
        console.warn('Could not load static research data:', err);
      }
    });
  }

  setTab(tab: TabId) {
    this.activeTab.set(tab);
  }

  setHotel(hotel: string) {
    this.selectedHotel.set(hotel);
  }

  setProtocol(protocol: string) {
    this.selectedProtocol.set(protocol);
  }

  setMetric(metric: string) {
    this.selectedMetric.set(metric);
  }

  isLowerBetter(metricKey: string): boolean {
    return metricKey === 'brier';
  }

  getFilteredBenchmarks(): BenchmarkRow[] {
    const key = this.selectedMetric() as keyof BenchmarkRow;
    const asc = this.isLowerBetter(this.selectedMetric());
    return this.benchmarks().filter(b => {
      const matchHotel = this.selectedHotel() === 'ALL' || b.hotel.includes(this.selectedHotel());
      const matchProto = this.selectedProtocol() === 'ALL' || b.protocol.includes(this.selectedProtocol());
      return matchHotel && matchProto;
    }).sort((a, b) => {
      const diff = (a[key] as number) - (b[key] as number);
      return asc ? diff : -diff;
    });
  }

  protocolClass(protocol: string): string {
    if (protocol.includes('P1')) return 'p1';
    if (protocol.includes('P2')) return 'p2';
    if (protocol.includes('P3')) return 'p3';
    return '';
  }

  gaugeDashOffset(pct: number): number {
    const clamped = Math.max(0, Math.min(100, pct || 0));
    const circumference = 2 * Math.PI * 66;
    return circumference * (1 - clamped / 100);
  }

  timingBarWidth(share: number): number {
    const rows = this.s2Timing();
    const maxShare = rows.reduce((m: number, r: any) => Math.max(m, r.share || 0), 0);
    if (maxShare <= 0) return 0;
    return Math.min(100, (share / maxShare) * 100);
  }

  sendToStage2() {
    this.s2DaysElapsed = Math.min(this.s2DaysElapsed, Number(this.simForm.lead_time));
    this.setTab('stage2');
    if (this.apiOnline()) {
      this.runStage2Prediction();
    }
  }

  getMetricValue(row: BenchmarkRow): number {
    const key = this.selectedMetric() as keyof BenchmarkRow;
    return row[key] as number;
  }

  getMetricLabel(metricKey: string): string {
    switch (metricKey) {
      case 'auc_roc': return 'AUC-ROC Score';
      case 'auc_pr': return 'AUC-PR (Avg Precision)';
      case 'f1': return 'F1 Score';
      case 'accuracy': return 'Accuracy Rate';
      case 'precision': return 'Precision';
      case 'recall': return 'Recall Rate';
      case 'brier': return 'Brier Score Loss (Lower is better)';
      default: return metricKey;
    }
  }

  applyPreset(preset: string) {
    this.setPresetForm(preset);
    if (this.apiOnline()) {
      this.runPrediction();
    } else {
      this.predictionResult.set(null);
      this.predictionError.set('PHP API is offline or not configured. Start the PHP backend (php -S 127.0.0.1:5000 backend/index.php) to enable live inference.');
    }
  }

  setPresetForm(preset: string) {
    if (preset === 'high-risk') {
      this.simForm = {
        hotel: 'City Hotel',
        lead_time: 260,
        deposit_type: 'Non Refund',
        customer_type: 'Transient',
        market_segment: 'Online TA',
        distribution_channel: 'TA/TO',
        reserved_room_type: 'A',
        meal: 'BB',
        adr: 130,
        total_of_special_requests: 0,
        required_car_parking_spaces: 0,
        previous_cancellations: 2,
        is_repeated_guest: 0,
        stays_in_week_nights: 4,
        stays_in_weekend_nights: 2,
        adults: 2,
        children: 0,
        arrival_date_month: 'August'
      };
    } else if (preset === 'safe-resort') {
      this.simForm = {
        hotel: 'Resort Hotel',
        lead_time: 14,
        deposit_type: 'No Deposit',
        customer_type: 'Transient',
        market_segment: 'Direct',
        distribution_channel: 'Direct',
        reserved_room_type: 'C',
        meal: 'HB',
        adr: 180,
        total_of_special_requests: 2,
        required_car_parking_spaces: 1,
        previous_cancellations: 0,
        is_repeated_guest: 1,
        stays_in_week_nights: 5,
        stays_in_weekend_nights: 2,
        adults: 2,
        children: 1,
        arrival_date_month: 'June'
      };
    } else if (preset === 'corporate') {
      this.simForm = {
        hotel: 'City Hotel',
        lead_time: 6,
        deposit_type: 'No Deposit',
        customer_type: 'Transient',
        market_segment: 'Corporate',
        distribution_channel: 'Corporate',
        reserved_room_type: 'A',
        meal: 'BB',
        adr: 95,
        total_of_special_requests: 1,
        required_car_parking_spaces: 1,
        previous_cancellations: 0,
        is_repeated_guest: 1,
        stays_in_week_nights: 2,
        stays_in_weekend_nights: 0,
        adults: 1,
        children: 0,
        arrival_date_month: 'October'
      };
    }
  }

  runPrediction() {
    if (!this.apiUrl || !this.apiOnline()) {
      this.predictionResult.set(null);
      this.predictionError.set(
        'PHP API is offline or unconfigured. Live machine learning predictions require an active PHP backend service. ' +
        'Start it locally with: php -S 127.0.0.1:5000 backend/index.php'
      );
      return;
    }

    this.isPredicting.set(true);
    this.predictionError.set(null);

    this.http.post<any>(`${this.apiUrl}/api/predict`, this.simForm).subscribe({
      next: (res) => {
        if (res.success) {
          this.predictionResult.set(res);
          this.predictionError.set(null);
        } else {
          this.predictionError.set(res.error || 'Prediction calculation failed.');
          this.predictionResult.set(null);
        }
        this.isPredicting.set(false);
      },
      error: (err) => {
        this.isPredicting.set(false);
        this.predictionResult.set(null);
        const msg = err.error?.error || err.message || 'Failed to connect to PHP prediction service.';
        this.predictionError.set(`Prediction Error: ${msg}`);
      }
    });
  }

  // ===================== Stage 2 helpers =====================
  s2Benchmarks(): any[] {
    const rows = this.stage2()?.benchmarks ?? [];
    return rows.filter((r: any) => r.hotel.includes(this.s2Hotel()));
  }

  s2Ablation(): any[] {
    return (this.stage2()?.ablation ?? []).filter((r: any) => r.hotel.includes(this.s2Hotel()));
  }

  s2Landmarks(): any[] {
    return (this.stage2()?.landmarks ?? []).filter((r: any) => r.hotel.includes(this.s2Hotel()));
  }

  s2Seeds(): any | null {
    return (this.stage2()?.seed_stability ?? []).find((r: any) => r.hotel.includes(this.s2Hotel())) ?? null;
  }

  s2Ci(): any | null {
    const cis = this.stage2()?.bootstrap_ci_p3 ?? {};
    const key = Object.keys(cis).find(k => k.includes(this.s2Hotel()));
    return key ? cis[key] : null;
  }

  s2Best(protocolPrefix: string): any | null {
    return this.s2Benchmarks().find((r: any) => r.protocol.startsWith(protocolPrefix) && r.model.includes('DC-CRH')) ?? null;
  }

  s2Cohorts(): any[] {
    return this.stage2()?.cohorts?.[this.s2CohortMode()] ?? [];
  }

  s2Competing(): any | null {
    return (this.stage2()?.cohorts?.competing_risks ?? []).find((r: any) => r.hotel.includes(this.s2Hotel())) ?? null;
  }

  s2Timing(): any[] {
    return this.stage2()?.cohorts?.cancel_timing_before_arrival ?? [];
  }

  /** Map data coordinates to SVG viewBox coordinates. */
  sx(x: number, xMax: number): number {
    const c = this.chart;
    return c.padL + (Math.max(0, Math.min(x, xMax)) / Math.max(xMax, 1)) * (c.w - c.padL - c.padR);
  }

  sy(y: number): number {
    const c = this.chart;
    return c.padT + (1 - Math.max(0, Math.min(1, y))) * (c.h - c.padT - c.padB);
  }

  /** Step-free polyline path from {x, y} points. */
  linePath(points: { x: number; y: number }[], xMax: number): string {
    return points.map((p, i) => `${i === 0 ? 'M' : 'L'}${this.sx(p.x, xMax).toFixed(1)},${this.sy(p.y).toFixed(1)}`).join(' ');
  }

  cohortPath(curve: any): string {
    return this.linePath(curve.points.map((p: any) => ({ x: p.day, y: p.survival })), 365);
  }

  competingPath(key: 'cancel_cif' | 'noshow_cif' | 'survival'): string {
    const c = this.s2Competing();
    return c ? this.linePath(c.points.map((p: any) => ({ x: p.day, y: p[key] })), 365) : '';
  }

  resultXMax(): number {
    return Math.max(this.s2Result()?.lead_time ?? 1, 1);
  }

  resultPath(key: keyof CurvePoint): string {
    const r = this.s2Result();
    if (!r?.curve) return '';
    return this.linePath(r.curve.map((p: CurvePoint) => ({ x: p.day_from_booking, y: p[key] as number })), this.resultXMax());
  }

  yTicks(): number[] {
    return [0, 0.25, 0.5, 0.75, 1];
  }

  xTicks(xMax: number): number[] {
    const step = xMax <= 30 ? 5 : xMax <= 120 ? 30 : xMax <= 400 ? 90 : 180;
    const ticks: number[] = [];
    for (let t = 0; t <= xMax; t += step) ticks.push(t);
    return ticks;
  }

  applyStage2Preset(preset: string) {
    this.setPresetForm(preset);
    this.s2DaysElapsed = 0;
    this.runStage2Prediction();
  }

  runStage2Prediction() {
    if (!this.apiUrl || !this.apiOnline()) {
      this.s2Result.set(null);
      this.s2Error.set('PHP API is offline or unconfigured. Time-to-cancellation predictions need the backend: ' +
        'start it with `php -S 127.0.0.1:5000 backend/index.php`. The research results on this page work without it.');
      return;
    }
    const lead = Number(this.simForm.lead_time);
    if (this.s2DaysElapsed > lead) this.s2DaysElapsed = lead;
    const payload = { ...this.simForm, ...this.s2Otb, days_elapsed: Number(this.s2DaysElapsed) };
    this.s2Loading.set(true);
    this.s2Error.set(null);
    this.http.post<any>(`${this.apiUrl}/api/stage2/predict`, payload).subscribe({
      next: (res) => {
        this.s2Loading.set(false);
        if (res.success) {
          this.s2Result.set(res);
        } else {
          this.s2Result.set(null);
          this.s2Error.set(res.error || 'Stage 2 prediction failed.');
        }
      },
      error: (err) => {
        this.s2Loading.set(false);
        this.s2Result.set(null);
        this.s2Error.set(`Stage 2 Error: ${err.error?.error || err.message || 'request failed'}`);
      }
    });
  }

  tierClass(tier: string | undefined): string {
    return tier === 'HIGH' ? 'pill-rose' : tier === 'MEDIUM' ? 'pill-amber' : 'pill-emerald';
  }
}
