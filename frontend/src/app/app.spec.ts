import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { App } from './app';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [
        provideHttpClient(),
        provideHttpClientTesting()
      ]
    }).compileComponents();
  });

  it('should create the app component', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    expect(app).toBeTruthy();
  });

  it('should render the brand title', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('h1')?.textContent).toContain('Hotel Cancellation Intelligence');
  });

  it('should switch tabs properly', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    expect(app.activeTab()).toBe('overview');

    app.setTab('benchmarks');
    expect(app.activeTab()).toBe('benchmarks');

    app.setTab('gate1');
    expect(app.activeTab()).toBe('gate1');

    app.setTab('simulator');
    expect(app.activeTab()).toBe('simulator');

    app.setTab('stage2');
    expect(app.activeTab()).toBe('stage2');
  });

  it('should filter benchmarks by hotel and protocol', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;

    app.benchmarks.set([
      { hotel: 'H1 (Resort)', protocol: 'P1 random, raw', model: 'XGBoost', auc_roc: 0.9626, auc_roc_std: 0, auc_pr: 0.91, auc_pr_std: 0, f1: 0.82, f1_std: 0, accuracy: 0.90, accuracy_std: 0, precision: 0.84, precision_std: 0, recall: 0.81, recall_std: 0, brier: 0.06, brier_std: 0 },
      { hotel: 'H2 (City)', protocol: 'P3 time-based, dedup', model: 'CatBoost', auc_roc: 0.8372, auc_roc_std: 0, auc_pr: 0.71, auc_pr_std: 0, f1: 0.61, f1_std: 0, accuracy: 0.76, accuracy_std: 0, precision: 0.69, precision_std: 0, recall: 0.55, recall_std: 0, brier: 0.16, brier_std: 0 }
    ]);

    app.setHotel('H1');
    expect(app.getFilteredBenchmarks().length).toBe(1);
    expect(app.getFilteredBenchmarks()[0].hotel).toContain('H1');

    app.setHotel('ALL');
    app.setProtocol('P3');
    expect(app.getFilteredBenchmarks().length).toBe(1);
    expect(app.getFilteredBenchmarks()[0].protocol).toContain('P3');
  });

  it('should update form values when applying presets', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;

    app.applyPreset('high-risk');
    expect(app.simForm.deposit_type).toBe('Non Refund');
    expect(app.simForm.lead_time).toBe(260);

    app.applyPreset('safe-resort');
    expect(app.simForm.deposit_type).toBe('No Deposit');
    expect(app.simForm.hotel).toBe('Resort Hotel');
    expect(app.simForm.required_car_parking_spaces).toBe(1);
  });

  it('should set an honest error message when predicting while API is offline', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    app.apiOnline.set(false);

    app.runPrediction();

    expect(app.predictionResult()).toBeNull();
    expect(app.predictionError()).toContain('PHP API is offline or unconfigured');
  });

  it('should sort Brier loss ascending so lower loss ranks first', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;

    app.benchmarks.set([
      { hotel: 'H1 (Resort)', protocol: 'P3 time-based, dedup', model: 'HighLoss', auc_roc: 0.70, auc_roc_std: 0, auc_pr: 0.5, auc_pr_std: 0, f1: 0.5, f1_std: 0, accuracy: 0.7, accuracy_std: 0, precision: 0.5, precision_std: 0, recall: 0.5, recall_std: 0, brier: 0.22, brier_std: 0 },
      { hotel: 'H1 (Resort)', protocol: 'P3 time-based, dedup', model: 'LowLoss', auc_roc: 0.88, auc_roc_std: 0, auc_pr: 0.7, auc_pr_std: 0, f1: 0.6, f1_std: 0, accuracy: 0.8, accuracy_std: 0, precision: 0.7, precision_std: 0, recall: 0.6, recall_std: 0, brier: 0.11, brier_std: 0 }
    ]);

    app.setMetric('brier');
    expect(app.getFilteredBenchmarks()[0].model).toBe('LowLoss');
  });

  it('should compute radial gauge dash offset within circumference', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    expect(app.gaugeDashOffset(100)).toBeCloseTo(0, 3);
    expect(app.gaugeDashOffset(0)).toBeCloseTo(2 * Math.PI * 66, 3);
  });

  it('should filter Stage 2 results by hotel and pick the DC-CRH row', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    app.stage2.set({
      benchmarks: [
        { hotel: 'H1 (Resort)', protocol: 'P3 time-based, dedup', model: 'Kaplan-Meier (no-skill baseline)', c_index_td: 0.5 },
        { hotel: 'H1 (Resort)', protocol: 'P3 time-based, dedup', model: 'DC-CRH (Dual-Clock Competing-Risk Hazard Boosting)', c_index_td: 0.82 },
        { hotel: 'H2 (City)', protocol: 'P3 time-based, dedup', model: 'DC-CRH (Dual-Clock Competing-Risk Hazard Boosting)', c_index_td: 0.74 }
      ]
    });
    app.s2Hotel.set('H1');
    expect(app.s2Benchmarks().length).toBe(2);
    expect(app.s2Best('P3')?.c_index_td).toBe(0.82);
    app.s2Hotel.set('H2');
    expect(app.s2Best('P3')?.c_index_td).toBe(0.74);
  });

  it('should map chart coordinates into the viewBox', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    expect(app.sx(0, 100)).toBe(app.chart.padL);
    expect(app.sx(100, 100)).toBe(app.chart.w - app.chart.padR);
    expect(app.sy(1)).toBe(app.chart.padT);
    expect(app.sy(0)).toBe(app.chart.h - app.chart.padB);
    expect(app.linePath([{ x: 0, y: 1 }, { x: 100, y: 0 }], 100).startsWith('M')).toBe(true);
  });

  it('should show an honest offline message for Stage 2 predictions without a backend', () => {
    const fixture = TestBed.createComponent(App);
    const app = fixture.componentInstance;
    app.apiOnline.set(false);
    app.runStage2Prediction();
    expect(app.s2Result()).toBeNull();
    expect(app.s2Error()).toContain('offline');
  });
});
