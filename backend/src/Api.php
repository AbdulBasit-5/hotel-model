<?php

declare(strict_types=1);

namespace HotelApi;

/**
 * HTTP endpoint handlers mirroring backend/app.py 1:1.
 */
class Api
{
    /** @var array<string, mixed> */
    private $metricsData;

    /** @var array<string, mixed> */
    private $stage1Metadata;

    /** @var array<string, mixed> */
    private $stage2Metadata;

    /** @var array<string, mixed>|null */
    private $stage1Model;

    /** @var array<string, mixed>|null */
    private $stage2Model;

    /** @var array<string, mixed> */
    private $stage2Research;

    public function __construct(string $backendDir)
    {
        $dataDir = $backendDir . DIRECTORY_SEPARATOR . 'data';
        $this->metricsData = Models::loadJson($dataDir . DIRECTORY_SEPARATOR . 'metrics.json') ?? [];
        $this->stage1Metadata = Models::loadJson($backendDir . DIRECTORY_SEPARATOR . 'model_metadata.json') ?? [];
        $this->stage2Metadata = Models::loadJson($backendDir . DIRECTORY_SEPARATOR . 'survival_metadata.json') ?? [];
        $this->stage1Model = Models::loadJson($dataDir . DIRECTORY_SEPARATOR . 'stage1_model.json');
        $this->stage2Model = Models::loadJson($dataDir . DIRECTORY_SEPARATOR . 'stage2_model.json');
        $this->stage2Research = is_array($this->metricsData['stage2'] ?? null)
            ? $this->metricsData['stage2']
            : [];
    }

    /**
     * Dispatch an HTTP request and return [statusCode, payloadArray].
     *
     * @param array<string, string> $query
     * @return array{0: int, 1: array<string, mixed>}
     */
    public function handle(string $method, string $path, array $query, string $rawBody): array
    {
        $method = strtoupper($method);
        $path = '/' . trim($path, '/');

        if ($method === 'GET') {
            switch ($path) {
                case '/api/health':
                    return $this->health();
                case '/api/overview':
                    return $this->overview();
                case '/api/models':
                    return $this->models();
                case '/api/benchmarks':
                case '/api/metrics':
                    return $this->benchmarks($query);
                case '/api/tabnet-comparison':
                    return $this->tabnetComparison();
                case '/api/ablation':
                    return $this->ablation();
                case '/api/feature-defaults':
                    return $this->featureDefaults();
                case '/api/stage2/summary':
                    return $this->stage2Summary();
                case '/api/stage2/benchmarks':
                    return $this->stage2Benchmarks($query);
                case '/api/stage2/ablation':
                    return $this->stage2Ablation($query);
                case '/api/stage2/cohorts':
                    return $this->stage2Cohorts($query);
            }
        }

        if ($method === 'POST') {
            switch ($path) {
                case '/api/predict':
                    return $this->predict($rawBody);
                case '/api/predict/batch':
                    return $this->predictBatch($rawBody);
                case '/api/stage2/predict':
                    return $this->stage2Predict($rawBody);
                case '/api/stage2/predict/batch':
                    return $this->stage2PredictBatch($rawBody);
            }
        }

        return [404, ['error' => 'Not found']];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function health(): array
    {
        $s1Loaded = $this->stage1Model !== null;
        $s2Loaded = $this->stage2Model !== null;
        $s1Metrics = is_array($this->stage1Metadata['metrics'] ?? null) ? $this->stage1Metadata['metrics'] : [];
        $s2Metrics = ($s2Loaded && is_array($this->stage2Metadata['metrics'] ?? null))
            ? $this->stage2Metadata['metrics']
            : new \stdClass();
        $s2Name = (string)($this->stage2Metadata['model_name'] ?? 'DC-CRH');

        return [200, [
            'status' => 'healthy',
            'model_loaded' => $s1Loaded,
            'model_name' => 'HistGradientBoostingClassifier',
            'stage' => 'Stage 1: Binary Cancellation Prediction + Stage 2: Time-to-Cancellation',
            'stage_2_status' => $s2Loaded
                ? "Active: {$s2Name}"
                : 'Not loaded (run: python backend/export_models.py)',
            'stage_2_loaded' => $s2Loaded,
            'stage_2_metrics' => $s2Metrics,
            'model_accuracy' => $s1Metrics['accuracy'] ?? ($s1Loaded ? 0.8757 : null),
            'model_auc_roc' => $s1Metrics['auc_roc'] ?? ($s1Loaded ? 0.9484 : null),
            'evaluation_protocol' => 'P1-style 80/20 random stratified split on raw data (for live interactive demonstration)',
            'research_protocol_note' => 'For authentic real-world generalization without duplicate leakage, refer to Protocol 3 benchmarks.',
        ]];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function overview(): array
    {
        if (!isset($this->metricsData['overview'])) {
            return [404, ['error' => 'Research overview data unavailable']];
        }
        return [200, $this->metricsData['overview']];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function models(): array
    {
        $metrics = is_array($this->stage1Metadata['metrics'] ?? null)
            ? $this->stage1Metadata['metrics']
            : ['auc_roc' => 0.9484, 'accuracy' => 0.8757, 'f1' => 0.8249];

        return [200, [
            'deployed_model' => [
                'name' => 'HistGradientBoostingClassifier (Scikit-Learn, served via pure PHP)',
                'preprocessing' => 'ColumnTransformer(OrdinalEncoder for categories + Median Imputer for numericals)',
                'evaluation_protocol' => 'P1-style Random Stratified Split (Raw Data)',
                'metrics' => $metrics,
                'active' => $this->stage1Model !== null,
            ],
            'benchmark_models_evaluated' => [
                'LogisticRegression', 'RandomForest', 'XGBoost', 'LightGBM', 'CatBoost', 'TabNet',
            ],
            'protocols_evaluated' => ['P1 random, raw', 'P2 random, dedup', 'P3 time-based, dedup'],
        ]];
    }

    /**
     * @param array<string, string> $query
     * @return array{0: int, 1: array<string, mixed>}
     */
    private function benchmarks(array $query): array
    {
        if (!isset($this->metricsData['benchmarks']) || !is_array($this->metricsData['benchmarks'])) {
            return [404, ['error' => 'Benchmark research data unavailable']];
        }

        $rows = $this->filterRows($this->metricsData['benchmarks'], $query);
        return [200, [
            'count' => count($rows),
            'benchmarks' => $rows,
        ]];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function tabnetComparison(): array
    {
        if (!isset($this->metricsData['comparison'])) {
            return [404, ['error' => 'TabNet comparison data unavailable']];
        }
        return [200, [
            'description' => 'Gate 1 Check: Reproduction of Published TabNet Results vs Our Best Tree Baselines',
            'note' => 'Published paper metrics reported from literature. Our TabNet reproduced under P1 protocol.',
            'comparisons' => $this->metricsData['comparison'],
        ]];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function ablation(): array
    {
        if (!isset($this->metricsData['ablation'])) {
            return [404, ['error' => 'Ablation study data unavailable']];
        }
        return [200, [
            'description' => 'Ablation Study: Protocol 3 (Time-based, dedup) with and without risky columns (assigned_room_type, booking_changes, days_in_waiting_list)',
            'ablation' => $this->metricsData['ablation'],
        ]];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function featureDefaults(): array
    {
        return [200, [
            'defaults' => Validation::DEFAULT_INPUTS,
            'options' => Validation::VALID_OPTIONS,
        ]];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function predict(string $rawBody): array
    {
        if ($this->stage1Model === null) {
            return [503, [
                'success' => false,
                'error' => 'Model pipeline artifact is not loaded. Run backend/export_models.py to generate backend/data/stage1_model.json.',
            ]];
        }

        [$decoded, $ok] = $this->decodeJsonObject($rawBody);
        if (!$ok) {
            return [400, [
                'success' => false,
                'error' => 'Invalid JSON body or missing Content-Type: application/json',
            ]];
        }
        if ($decoded === null) {
            return [400, [
                'success' => false,
                'error' => 'Input payload must be a JSON object',
            ]];
        }

        [$features, $err] = Validation::validateBookingInput($decoded);
        if ($err !== null || $features === null) {
            return [400, ['success' => false, 'error' => $err]];
        }

        try {
            $proba = Models::predictStage1Probability($this->stage1Model, $features);
            $isCanceled = ($proba >= 0.5) ? 1 : 0;

            if ($proba >= 0.65) {
                $riskLevel = 'HIGH';
                $badgeColor = 'danger';
                $recommendation = 'High cancellation risk. Send an automated re-confirmation prompt or consider strategic room category overbooking.';
            } elseif ($proba >= 0.35) {
                $riskLevel = 'MEDIUM';
                $badgeColor = 'warning';
                $recommendation = 'Moderate cancellation risk. Send a pre-arrival welcome email 48 hours prior to check-in to confirm arrival time.';
            } else {
                $riskLevel = 'LOW';
                $badgeColor = 'success';
                $recommendation = 'Low cancellation risk. Reservation is highly secure and expected to proceed smoothly.';
            }

            return [200, [
                'success' => true,
                'stage' => 'Stage 1: Binary Cancellation Prediction',
                'stage_2_note' => 'For when a booking is likely to cancel, use POST /api/stage2/predict (DC-CRH survival model).',
                'prediction' => $isCanceled,
                'prediction_label' => ($isCanceled === 1) ? 'Will Cancel' : 'Will Not Cancel',
                'probability' => round($proba, 4, PHP_ROUND_HALF_EVEN),
                'probability_percentage' => round($proba * 100.0, 1, PHP_ROUND_HALF_EVEN),
                'risk_level' => $riskLevel,
                'badge_color' => $badgeColor,
                'probability_type' => 'raw_ensemble_probability',
                'calibration_note' => 'Raw tree ensemble probability; uncalibrated. Risk tiers derived via fixed decision thresholds.',
                'explanation_type' => 'heuristic_risk_indicator',
                'explanation_note' => 'Heuristic indicators derived from dataset distributions. Not causal SHAP values.',
                'contributing_factors' => Validation::computeHeuristicFactors($features),
                'recommendation' => $recommendation,
            ]];
        } catch (\Throwable $e) {
            return [500, ['success' => false, 'error' => 'Inference execution failed: ' . $e->getMessage()]];
        }
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function predictBatch(string $rawBody): array
    {
        if ($this->stage1Model === null) {
            return [503, [
                'success' => false,
                'error' => 'Model pipeline artifact is not loaded. Run backend/export_models.py to generate backend/data/stage1_model.json.',
            ]];
        }

        $bookings = $this->extractBatchBookings($rawBody);
        if (is_string($bookings)) {
            return [400, ['success' => false, 'error' => $bookings]];
        }

        $validatedList = [];
        foreach ($bookings as $idx => $item) {
            if (!is_object($item)) {
                return [400, ['success' => false, 'error' => "Error in booking index {$idx}: Input payload must be a JSON object"]];
            }
            $arr = json_decode(json_encode($item), true);
            [$clean, $err] = Validation::validateBookingInput($arr);
            if ($err !== null || $clean === null) {
                return [400, ['success' => false, 'error' => "Error in booking index {$idx}: {$err}"]];
            }
            $validatedList[] = $clean;
        }

        try {
            $results = [];
            foreach ($validatedList as $idx => $features) {
                $proba = Models::predictStage1Probability($this->stage1Model, $features);
                $isCanceled = ($proba >= 0.5) ? 1 : 0;
                $risk = $proba >= 0.65 ? 'HIGH' : ($proba >= 0.35 ? 'MEDIUM' : 'LOW');
                $results[] = [
                    'index' => $idx,
                    'prediction' => $isCanceled,
                    'prediction_label' => ($isCanceled === 1) ? 'Will Cancel' : 'Will Not Cancel',
                    'probability' => round($proba, 4, PHP_ROUND_HALF_EVEN),
                    'probability_percentage' => round($proba * 100.0, 1, PHP_ROUND_HALF_EVEN),
                    'risk_level' => $risk,
                ];
            }

            return [200, [
                'success' => true,
                'count' => count($results),
                'predictions' => $results,
            ]];
        } catch (\Throwable $e) {
            return [500, ['success' => false, 'error' => 'Batch inference failed: ' . $e->getMessage()]];
        }
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function stage2Summary(): array
    {
        if (empty($this->stage2Research)) {
            return [404, ['error' => 'Stage 2 research data unavailable']];
        }
        return [200, [
            'summary' => $this->stage2Research['summary'] ?? new \stdClass(),
            'paper_comparison' => $this->stage2Research['paper_comparison'] ?? new \stdClass(),
            'metric_notes' => $this->stage2Research['metric_notes'] ?? new \stdClass(),
            'model_loaded' => $this->stage2Model !== null,
        ]];
    }

    /**
     * @param array<string, string> $query
     * @return array{0: int, 1: array<string, mixed>}
     */
    private function stage2Benchmarks(array $query): array
    {
        if (!isset($this->stage2Research['benchmarks']) || !is_array($this->stage2Research['benchmarks'])) {
            return [404, ['error' => 'Stage 2 benchmark data unavailable']];
        }
        $rows = $this->filterRows($this->stage2Research['benchmarks'], $query);
        return [200, [
            'count' => count($rows),
            'benchmarks' => $rows,
            'seed_stability' => $this->stage2Research['seed_stability'] ?? [],
            'bootstrap_ci_p3' => $this->stage2Research['bootstrap_ci_p3'] ?? new \stdClass(),
            'legacy_baselines' => $this->stage2Research['legacy_baselines'] ?? [],
        ]];
    }

    /**
     * @param array<string, string> $query
     * @return array{0: int, 1: array<string, mixed>}
     */
    private function stage2Ablation(array $query): array
    {
        if (!isset($this->stage2Research['ablation']) || !is_array($this->stage2Research['ablation'])) {
            return [404, ['error' => 'Stage 2 ablation data unavailable']];
        }
        $landmarks = is_array($this->stage2Research['landmarks'] ?? null)
            ? $this->stage2Research['landmarks']
            : [];
        return [200, [
            'description' => 'P3 ablation: each row adds one DC-CRH component on top of the previous one.',
            'ablation' => $this->filterRows($this->stage2Research['ablation'], $query),
            'landmarks' => $this->filterRows($landmarks, $query),
            'calibration_p3' => $this->stage2Research['calibration_p3'] ?? new \stdClass(),
        ]];
    }

    /**
     * @param array<string, string> $query
     * @return array{0: int, 1: array<string, mixed>}
     */
    private function stage2Cohorts(array $query): array
    {
        $cohorts = $this->stage2Research['cohorts'] ?? null;
        if (!is_array($cohorts) || empty($cohorts)) {
            return [404, ['error' => 'Stage 2 cohort data unavailable']];
        }

        if (isset($query['by']) && $query['by'] !== '') {
            $by = (string)$query['by'];
            $keyMap = [
                'hotel' => 'by_hotel',
                'deposit' => 'by_deposit',
                'segment' => 'by_segment',
                'competing' => 'competing_risks',
                'timing' => 'cancel_timing_before_arrival',
            ];
            if (!array_key_exists($by, $keyMap)) {
                $allowed = array_keys($keyMap);
                sort($allowed);
                $allowedStr = "['" . implode("', '", $allowed) . "']";
                return [400, ['error' => "Unknown 'by' value '{$by}'. Allowed: {$allowedStr}"]];
            }
            return [200, [
                'by' => $by,
                'curves' => $cohorts[$keyMap[$by]] ?? [],
            ]];
        }

        return [200, $cohorts];
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function stage2Predict(string $rawBody): array
    {
        if ($this->stage2Model === null) {
            return [503, [
                'success' => false,
                'error' => 'Stage 2 survival model is not loaded. Run: python backend/export_models.py',
            ]];
        }

        [$decoded, $ok] = $this->decodeJsonObject($rawBody);
        if (!$ok) {
            return [400, [
                'success' => false,
                'error' => 'Invalid JSON body or missing Content-Type: application/json',
            ]];
        }
        if ($decoded === null) {
            return [400, [
                'success' => false,
                'error' => 'Input payload must be a JSON object',
            ]];
        }

        [$booking, $daysElapsed, $err] = Validation::validateStage2Input($decoded, $this->stage2Model);
        if ($err !== null || $booking === null || $daysElapsed === null) {
            return [400, ['success' => false, 'error' => $err]];
        }

        try {
            $profile = Models::computeBookingProfile($this->stage2Model, $booking, $daysElapsed);
            $factors = Models::counterfactualAttributions(
                $this->stage2Model,
                $booking,
                $daysElapsed,
                (float)$profile['total_attrition_probability']
            );
            $inputsUsed = [];
            foreach ($this->stage2Model['otb_cols'] as $c) {
                $inputsUsed[$c] = $booking[$c];
            }

            $response = array_merge([
                'success' => true,
                'stage' => 'Stage 2: Time-to-Cancellation (competing risks)',
                'model' => (string)($this->stage2Model['model_name'] ?? 'DC-CRH'),
                'inputs_used' => $inputsUsed,
            ], $profile, [
                'contributing_factors' => $factors,
                'explanation_type' => 'counterfactual_occlusion',
                'explanation_note' => 'Each factor shows how remaining attrition risk changes when that field is reset to a typical value. Model-based, not causal, not SHAP.',
            ]);

            return [200, $response];
        } catch (\Throwable $e) {
            return [500, ['success' => false, 'error' => 'Stage 2 inference failed: ' . $e->getMessage()]];
        }
    }

    /** @return array{0: int, 1: array<string, mixed>} */
    private function stage2PredictBatch(string $rawBody): array
    {
        if ($this->stage2Model === null) {
            return [503, [
                'success' => false,
                'error' => 'Stage 2 survival model is not loaded. Run: python backend/export_models.py',
            ]];
        }

        $bookings = $this->extractBatchBookings($rawBody);
        if (is_string($bookings)) {
            return [400, ['success' => false, 'error' => $bookings]];
        }

        try {
            $results = [];
            foreach ($bookings as $idx => $item) {
                if (!is_object($item)) {
                    return [400, ['success' => false, 'error' => "Error in booking index {$idx}: Input payload must be a JSON object"]];
                }
                $arr = json_decode(json_encode($item), true);
                [$booking, $daysElapsed, $err] = Validation::validateStage2Input($arr, $this->stage2Model);
                if ($err !== null || $booking === null || $daysElapsed === null) {
                    return [400, ['success' => false, 'error' => "Error in booking index {$idx}: {$err}"]];
                }
                $prof = Models::computeBookingProfile($this->stage2Model, $booking, $daysElapsed);
                $results[] = [
                    'index' => $idx,
                    'risk_tier' => $prof['risk_tier'],
                    'total_attrition_probability' => $prof['total_attrition_probability'],
                    'early_cancel_probability' => $prof['early_cancel_probability'],
                    'noshow_probability' => $prof['noshow_probability'],
                    'median_cancel_day_from_booking' => $prof['median_cancel_day_from_booking'],
                    'median_days_before_arrival' => $prof['median_days_before_arrival'],
                    'optimal_intervention_days_before_arrival' => $prof['optimal_intervention_days_before_arrival'],
                ];
            }

            return [200, [
                'success' => true,
                'count' => count($results),
                'predictions' => $results,
            ]];
        } catch (\Throwable $e) {
            return [500, ['success' => false, 'error' => 'Stage 2 batch inference failed: ' . $e->getMessage()]];
        }
    }

    /**
     * Filter row arrays by case-insensitive substring match on ?hotel and ?protocol.
     *
     * @param array<int, array<string, mixed>> $rows
     * @param array<string, string> $query
     * @return array<int, array<string, mixed>>
     */
    private function filterRows(array $rows, array $query): array
    {
        $hotel = isset($query['hotel']) && $query['hotel'] !== '' ? strtolower((string)$query['hotel']) : null;
        $protocol = isset($query['protocol']) && $query['protocol'] !== '' ? strtolower((string)$query['protocol']) : null;

        if ($hotel === null && $protocol === null) {
            return array_values($rows);
        }

        $filtered = [];
        foreach ($rows as $row) {
            if ($hotel !== null && strpos(strtolower((string)($row['hotel'] ?? '')), $hotel) === false) {
                continue;
            }
            if ($protocol !== null && strpos(strtolower((string)($row['protocol'] ?? '')), $protocol) === false) {
                continue;
            }
            $filtered[] = $row;
        }
        return $filtered;
    }

    /**
     * Decode a JSON body, distinguishing invalid JSON from non-object JSON (e.g. arrays/primitives).
     *
     * Returns:
     *  - [array, true]  when valid JSON object
     *  - [null, true]   when valid JSON but not an object
     *  - [null, false]  when malformed or empty JSON
     *
     * @return array{0: array<string, mixed>|null, 1: bool}
     */
    private function decodeJsonObject(string $rawBody): array
    {
        if (trim($rawBody) === '') {
            return [null, false];
        }
        $obj = json_decode($rawBody, false);
        if (json_last_error() !== JSON_ERROR_NONE) {
            return [null, false];
        }
        if (!is_object($obj)) {
            return [null, true];
        }
        $assoc = json_decode($rawBody, true);
        return [is_array($assoc) ? $assoc : [], true];
    }

    /**
     * Parse and validate the outer batch envelope { "bookings": [...] }.
     *
     * @return array<int, mixed>|string Array of raw decoded booking items, or error message string
     */
    private function extractBatchBookings(string $rawBody)
    {
        if (trim($rawBody) === '') {
            return "Batch request must contain a 'bookings' array.";
        }
        $obj = json_decode($rawBody, false);
        if (json_last_error() !== JSON_ERROR_NONE || !is_object($obj) || !property_exists($obj, 'bookings') || !is_array($obj->bookings)) {
            return "Batch request must contain a 'bookings' array.";
        }
        $bookings = $obj->bookings;
        if (count($bookings) === 0) {
            return "'bookings' array cannot be empty.";
        }
        if (count($bookings) > 100) {
            return 'Batch size exceeds maximum limit of 100 bookings.';
        }
        return $bookings;
    }
}
