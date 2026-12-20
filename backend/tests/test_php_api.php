<?php

declare(strict_types=1);

/**
 * Dependency-free PHP unit & contract test suite for the Hotel Cancellation API.
 *
 * Run locally or in CI:
 *   php backend/tests/test_php_api.php
 */

$backendDir = dirname(__DIR__);
require_once $backendDir . '/src/Validation.php';
require_once $backendDir . '/src/Models.php';
require_once $backendDir . '/src/Api.php';

$api = new \HotelApi\Api($backendDir);
$passed = 0;
$failed = 0;

function check(bool $condition, string $label): void
{
    global $passed, $failed;
    if ($condition) {
        $passed++;
        echo "[PASS] {$label}\n";
    } else {
        $failed++;
        echo "[FAIL] {$label}\n";
    }
}

function approx(float $a, float $b, float $tol = 1e-4): bool
{
    return abs($a - $b) <= $tol;
}

$cityBooking = json_encode([
    'hotel' => 'City Hotel',
    'lead_time' => 90,
    'arrival_date_month' => 'July',
    'arrival_date_week_number' => 27,
    'arrival_date_day_of_month' => 5,
    'stays_in_weekend_nights' => 2,
    'stays_in_week_nights' => 3,
    'adults' => 2,
    'children' => 0,
    'babies' => 0,
    'meal' => 'BB',
    'country' => 'PRT',
    'market_segment' => 'Online TA',
    'distribution_channel' => 'TA/TO',
    'is_repeated_guest' => 0,
    'previous_cancellations' => 0,
    'previous_bookings_not_canceled' => 0,
    'reserved_room_type' => 'A',
    'assigned_room_type' => 'A',
    'booking_changes' => 0,
    'deposit_type' => 'No Deposit',
    'agent' => '9',
    'company' => '-1',
    'days_in_waiting_list' => 0,
    'customer_type' => 'Transient',
    'adr' => 105.0,
    'required_car_parking_spaces' => 0,
    'total_of_special_requests' => 1,
]);

$resortBooking = json_encode([
    'hotel' => 'Resort Hotel',
    'lead_time' => 0,
    'country' => 'ZZZ_UNKNOWN',
    'is_repeated_guest' => 1,
    'required_car_parking_spaces' => 1,
    'total_of_special_requests' => 2,
    'agent' => '99999',
    'company' => '10',
    'adr' => 180.5,
    'arrival_date_month' => 'December',
    'arrival_date_week_number' => 50,
    'arrival_date_day_of_month' => 15,
    'stays_in_weekend_nights' => 0,
    'stays_in_week_nights' => 1,
    'adults' => 1,
    'meal' => 'HB',
    'market_segment' => 'Direct',
    'distribution_channel' => 'Direct',
    'previous_bookings_not_canceled' => 2,
    'reserved_room_type' => 'D',
    'assigned_room_type' => 'D',
    'booking_changes' => 1,
]);

// --- 1. Health & Research Endpoints ---
[$s, $r] = $api->handle('GET', '/api/health', [], '');
check($s === 200, 'GET /api/health returns 200');
check(($r['status'] ?? '') === 'healthy', 'health status is healthy');
check(($r['model_loaded'] ?? false) === true, 'Stage 1 model loaded');
check(($r['stage_2_loaded'] ?? false) === true, 'Stage 2 model loaded');

[$s, $r] = $api->handle('GET', '/api/overview', [], '');
check($s === 200 && ($r['total_rows'] ?? 0) === 119390, 'GET /api/overview returns dataset stats');
check(($r['duplicate_rows'] ?? 0) === 31994, 'overview reports 31,994 duplicates');

[$s, $r] = $api->handle('GET', '/api/models', [], '');
check($s === 200 && isset($r['deployed_model'], $r['benchmark_models_evaluated']), 'GET /api/models schema');

[$s, $allBench] = $api->handle('GET', '/api/benchmarks', [], '');
check($s === 200 && ($allBench['count'] ?? 0) >= 30, 'GET /api/benchmarks returns >= 30 rows');

[$s, $metricsAlias] = $api->handle('GET', '/api/metrics', [], '');
check($s === 200 && ($metricsAlias['count'] ?? -1) === ($allBench['count'] ?? -2), 'GET /api/metrics alias matches /api/benchmarks');

[$s, $filteredBench] = $api->handle('GET', '/api/benchmarks', ['hotel' => 'H1', 'protocol' => 'P3'], '');
check($s === 200 && ($filteredBench['count'] ?? 0) > 0, 'GET /api/benchmarks filters by hotel and protocol');
$allMatch = true;
foreach ($filteredBench['benchmarks'] ?? [] as $row) {
    if (strpos($row['hotel'], 'H1') === false || strpos($row['protocol'], 'P3') === false) {
        $allMatch = false;
    }
}
check($allMatch, 'filtered benchmark rows all match H1 + P3');

[$s, $r] = $api->handle('GET', '/api/tabnet-comparison', [], '');
check($s === 200 && count($r['comparisons'] ?? []) === 2, 'GET /api/tabnet-comparison returns 2 hotels');

[$s, $r] = $api->handle('GET', '/api/ablation', [], '');
check($s === 200 && count($r['ablation'] ?? []) === 4, 'GET /api/ablation returns 4 rows');

[$s, $r] = $api->handle('GET', '/api/feature-defaults', [], '');
check($s === 200 && isset($r['defaults']['hotel'], $r['options']['deposit_type']), 'GET /api/feature-defaults schema');

// --- 2. Stage 1 Prediction & Parity ---
[$s, $r] = $api->handle('POST', '/api/predict', [], (string)$cityBooking);
check($s === 200 && ($r['success'] ?? false) === true, 'POST /api/predict City Hotel succeeds');
check(approx((float)($r['probability'] ?? -1), 0.5662, 0.0002), 'Stage 1 City Hotel probability parity (0.5662)');
check(($r['risk_level'] ?? '') === 'MEDIUM', 'Stage 1 City Hotel risk tier is MEDIUM');

[$s, $r] = $api->handle('POST', '/api/predict', [], (string)$resortBooking);
check($s === 200 && ($r['success'] ?? false) === true, 'POST /api/predict Resort unknown categories succeeds');
check(approx((float)($r['probability'] ?? -1), 0.0005, 0.0002), 'Stage 1 Resort probability parity (0.0005)');
check(($r['risk_level'] ?? '') === 'LOW', 'Stage 1 Resort risk tier is LOW');

// --- 3. Stage 1 Batch & Validation Errors ---
[$s, $r] = $api->handle('POST', '/api/predict/batch', [], (string)json_encode([
    'bookings' => [
        ['hotel' => 'City Hotel', 'lead_time' => 200, 'deposit_type' => 'Non Refund'],
        ['hotel' => 'Resort Hotel', 'lead_time' => 10, 'deposit_type' => 'No Deposit', 'required_car_parking_spaces' => 1],
    ],
]));
check($s === 200 && ($r['count'] ?? 0) === 2, 'POST /api/predict/batch returns 2 predictions');
check(($r['predictions'][0]['probability'] ?? 0) > ($r['predictions'][1]['probability'] ?? 1), 'high-risk batch item scores higher than safe item');

[$s, $r] = $api->handle('POST', '/api/predict', [], (string)json_encode(['lead_time' => -15]));
check($s === 400 && strpos($r['error'] ?? '', 'out of bounds') !== false, 'negative lead_time rejected with 400');

[$s, $r] = $api->handle('POST', '/api/predict', [], (string)json_encode(['hotel' => 'Space Hotel']));
check($s === 400 && strpos($r['error'] ?? '', 'Invalid value') !== false, 'invalid category rejected with 400');

[$s, $r] = $api->handle('POST', '/api/predict', [], '[]');
check($s === 400, 'JSON array instead of object rejected with 400');

[$s, $r] = $api->handle('POST', '/api/predict', [], 'not json');
check($s === 400, 'malformed JSON rejected with 400');

[$s, $r] = $api->handle('POST', '/api/predict/batch', [], (string)json_encode(['bookings' => []]));
check($s === 400, 'empty batch rejected with 400');

// --- 4. Stage 2 Research & Prediction Endpoints ---
[$s, $r] = $api->handle('GET', '/api/stage2/summary', [], '');
check($s === 200 && count($r['summary']['novelties'] ?? []) >= 5, 'GET /api/stage2/summary returns novelties');

[$s, $r] = $api->handle('GET', '/api/stage2/benchmarks', ['hotel' => 'H1', 'protocol' => 'P3'], '');
check($s === 200 && ($r['count'] ?? 0) === 2, 'GET /api/stage2/benchmarks filters H1 + P3');

[$s, $r] = $api->handle('GET', '/api/stage2/ablation', [], '');
check($s === 200 && count($r['ablation'] ?? []) === 8, 'GET /api/stage2/ablation returns 8 rows');

[$s, $r] = $api->handle('GET', '/api/stage2/cohorts', ['by' => 'competing'], '');
check($s === 200 && count($r['curves'] ?? []) === 2, 'GET /api/stage2/cohorts?by=competing returns 2 curves');

[$s, $r] = $api->handle('GET', '/api/stage2/cohorts', ['by' => 'invalid'], '');
check($s === 400, 'GET /api/stage2/cohorts?by=invalid returns 400');

[$s, $r] = $api->handle('POST', '/api/stage2/predict', [], (string)$cityBooking);
check($s === 200 && ($r['success'] ?? false) === true, 'POST /api/stage2/predict succeeds');
check(approx((float)($r['total_attrition_probability'] ?? -1), 0.2763, 0.0005), 'Stage 2 City Hotel attrition parity (0.2763)');
check(isset($r['curve'], $r['bins'], $r['contributing_factors']) && count($r['curve']) >= 2, 'Stage 2 profile includes curve, bins, factors');

[$s, $r] = $api->handle('POST', '/api/stage2/predict', [], (string)json_encode(['hotel' => 'City Hotel', 'lead_time' => 120, 'days_elapsed' => 500]));
check($s === 400 && strpos($r['error'] ?? '', 'cannot exceed') !== false, 'Stage 2 days_elapsed > lead_time rejected with 400');

[$s, $r] = $api->handle('POST', '/api/stage2/predict/batch', [], (string)json_encode([
    'bookings' => [
        ['hotel' => 'City Hotel', 'lead_time' => 120, 'deposit_type' => 'No Deposit'],
        ['hotel' => 'City Hotel', 'lead_time' => 120, 'deposit_type' => 'Non Refund'],
    ],
]));
check($s === 200 && ($r['count'] ?? 0) === 2, 'POST /api/stage2/predict/batch returns 2 predictions');
check(($r['predictions'][1]['total_attrition_probability'] ?? 0) > ($r['predictions'][0]['total_attrition_probability'] ?? 1), 'Non Refund is riskier than No Deposit in Stage 2');

// --- 5. Unknown Route ---
[$s, $r] = $api->handle('GET', '/api/does-not-exist', [], '');
check($s === 404, 'unknown endpoint returns 404');

echo "\nResults: {$passed} passed, {$failed} failed.\n";
exit($failed === 0 ? 0 : 1);
