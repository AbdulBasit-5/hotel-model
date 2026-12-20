<?php

declare(strict_types=1);

namespace HotelApi;

/**
 * Input validation, default booking values, categorical options,
 * and heuristic Stage 1 risk indicators (ported 1:1 from backend/app.py).
 */
class Validation
{
    public const VALID_OPTIONS = [
        'hotel' => ['City Hotel', 'Resort Hotel'],
        'arrival_date_month' => [
            'January', 'February', 'March', 'April', 'May', 'June',
            'July', 'August', 'September', 'October', 'November', 'December',
        ],
        'meal' => ['BB', 'HB', 'FB', 'SC', 'Undefined'],
        'market_segment' => [
            'Online TA', 'Offline TA/TO', 'Direct', 'Corporate',
            'Groups', 'Complementary', 'Aviation',
        ],
        'distribution_channel' => ['TA/TO', 'Direct', 'Corporate', 'GDS', 'Undefined'],
        'deposit_type' => ['No Deposit', 'Non Refund', 'Refundable'],
        'customer_type' => ['Transient', 'Transient-Party', 'Contract', 'Group'],
        'reserved_room_type' => ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'L', 'P'],
        'assigned_room_type' => ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'P'],
    ];

    public const DEFAULT_INPUTS = [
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
    ];

    private const NUMERIC_CONSTRAINTS = [
        'lead_time' => [0, 1000, 'int'],
        'adr' => [0.0, 10000.0, 'float'],
        'adults' => [0, 50, 'int'],
        'children' => [0, 20, 'int'],
        'babies' => [0, 20, 'int'],
        'stays_in_weekend_nights' => [0, 50, 'int'],
        'stays_in_week_nights' => [0, 100, 'int'],
        'is_repeated_guest' => [0, 1, 'int'],
        'previous_cancellations' => [0, 50, 'int'],
        'previous_bookings_not_canceled' => [0, 100, 'int'],
        'booking_changes' => [0, 50, 'int'],
        'days_in_waiting_list' => [0, 500, 'int'],
        'required_car_parking_spaces' => [0, 20, 'int'],
        'total_of_special_requests' => [0, 10, 'int'],
    ];

    public const STAGE2_NUMERIC_EXTRA = [
        'days_elapsed' => [0, 1000, 'int'],
        'otb_same_night' => [0, 1000, 'float'],
        'recent_cancel_rate_30d' => [0.0, 5.0, 'float'],
        'recent_bookings_30d' => [0, 100000, 'float'],
    ];

    /**
     * Validate a single booking payload for Stage 1.
     *
     * @param mixed $data Decoded JSON value (expects array representing a JSON object)
     * @return array{0: array<string, mixed>|null, 1: string|null}
     */
    public static function validateBookingInput($data): array
    {
        if (!is_array($data)) {
            return [null, 'Input payload must be a JSON object'];
        }

        $merged = array_merge(self::DEFAULT_INPUTS, $data);

        // Categorical validations
        foreach (self::VALID_OPTIONS as $catField => $allowed) {
            if (array_key_exists($catField, $merged)) {
                $val = $merged[$catField];
                if (!is_string($val) || !in_array($val, $allowed, true)) {
                    $valStr = is_scalar($val) ? (string)$val : gettype($val);
                    $allowedStr = "['" . implode("', '", $allowed) . "']";
                    return [null, "Invalid value '{$valStr}' for field '{$catField}'. Allowed: {$allowedStr}"];
                }
            }
        }

        // Numeric validations
        foreach (self::NUMERIC_CONSTRAINTS as $numField => $rule) {
            if (array_key_exists($numField, $merged)) {
                [$minV, $maxV, $castType] = $rule;
                [$val, $err] = self::parseNumericField($numField, $merged[$numField], $minV, $maxV, $castType);
                if ($err !== null) {
                    return [null, $err];
                }
                $merged[$numField] = $val;
            }
        }

        // IDs as strings
        $merged['agent'] = array_key_exists('agent', $merged) && $merged['agent'] !== null
            ? (string)$merged['agent']
            : '-1';
        $merged['company'] = array_key_exists('company', $merged) && $merged['company'] !== null
            ? (string)$merged['company']
            : '-1';
        $merged['country'] = array_key_exists('country', $merged) && $merged['country'] !== null
            ? (string)$merged['country']
            : 'PRT';

        return [$merged, null];
    }

    /**
     * Validate a single booking payload for Stage 2 (DC-CRH survival model).
     *
     * @param mixed $data
     * @param array<string, mixed>|null $stage2Model
     * @return array{0: array<string, mixed>|null, 1: int|null, 2: string|null}
     */
    public static function validateStage2Input($data, ?array $stage2Model): array
    {
        if (!is_array($data)) {
            return [null, null, 'Input payload must be a JSON object'];
        }

        $baseData = [];
        foreach ($data as $k => $v) {
            if (!array_key_exists($k, self::STAGE2_NUMERIC_EXTRA)) {
                $baseData[$k] = $v;
            }
        }

        [$clean, $err] = self::validateBookingInput($baseData);
        if ($err !== null || $clean === null) {
            return [null, null, $err];
        }

        $hotel = (string)$clean['hotel'];
        $otbDefaults = [];
        if (
            $stage2Model !== null
            && isset($stage2Model['otb_defaults'][$hotel])
            && is_array($stage2Model['otb_defaults'][$hotel])
        ) {
            $otbDefaults = $stage2Model['otb_defaults'][$hotel];
        }

        $extras = [];
        foreach (self::STAGE2_NUMERIC_EXTRA as $field => $rule) {
            [$lo, $hi, $castType] = $rule;
            $default = ($field === 'days_elapsed') ? 0 : ($otbDefaults[$field] ?? 0);
            $raw = array_key_exists($field, $data) ? $data[$field] : $default;
            [$val, $numErr] = self::parseNumericField($field, $raw, $lo, $hi, $castType);
            if ($numErr !== null) {
                return [null, null, $numErr];
            }
            $extras[$field] = $val;
        }

        $daysElapsed = (int)$extras['days_elapsed'];
        $leadTime = (int)$clean['lead_time'];
        if ($daysElapsed > $leadTime) {
            return [
                null,
                null,
                "Field 'days_elapsed' ({$daysElapsed}) cannot exceed 'lead_time' ({$leadTime}): the guest would already have arrived.",
            ];
        }

        $row = [];
        $catCols = $stage2Model['cat_cols'] ?? [];
        $numCols = $stage2Model['num_cols'] ?? [];
        $otbCols = $stage2Model['otb_cols'] ?? [];

        foreach ($catCols as $c) {
            $row[$c] = array_key_exists($c, $clean) ? (string)$clean[$c] : '';
        }
        foreach ($numCols as $c) {
            if (in_array($c, $otbCols, true)) {
                $row[$c] = $extras[$c];
            } else {
                $row[$c] = $clean[$c] ?? null;
            }
        }

        return [$row, $daysElapsed, null];
    }

    /**
     * Parse and bounds-check an int or float field to mirror Python validation.
     *
     * @param string $field
     * @param mixed $raw
     * @param int|float $minV
     * @param int|float $maxV
     * @param string $castType 'int' or 'float'
     * @return array{0: int|float|null, 1: string|null}
     */
    private static function parseNumericField(string $field, $raw, $minV, $maxV, string $castType): array
    {
        if (is_bool($raw) || $raw === null || is_array($raw) || is_object($raw)) {
            return [null, "Field '{$field}' must be a valid {$castType}"];
        }

        if ($castType === 'int') {
            if (is_string($raw)) {
                $trimmed = trim($raw);
                if ($trimmed === '' || !preg_match('/^[+-]?\d+$/', $trimmed)) {
                    return [null, "Field '{$field}' must be a valid int"];
                }
                $val = (int)$trimmed;
            } elseif (is_int($raw) || is_float($raw)) {
                if (is_float($raw) && (is_nan($raw) || is_infinite($raw))) {
                    return [null, "Field '{$field}' must be a valid int"];
                }
                $val = (int)$raw;
            } else {
                return [null, "Field '{$field}' must be a valid int"];
            }
        } else {
            if (!is_numeric($raw)) {
                return [null, "Field '{$field}' must be a valid float"];
            }
            $val = (float)$raw;
            if (is_nan($val) || is_infinite($val)) {
                return [null, "Field '{$field}' must be a valid float"];
            }
        }

        if ($val < $minV || $val > $maxV) {
            return [null, "Field '{$field}' value {$val} out of bounds [{$minV}, {$maxV}]"];
        }

        return [$val, null];
    }

    /**
     * Heuristic risk indicators for Stage 1 (qualitative indicators, not SHAP values).
     *
     * @param array<string, mixed> $features
     * @return array<int, array<string, string>>
     */
    public static function computeHeuristicFactors(array $features): array
    {
        $factors = [];

        if (($features['deposit_type'] ?? null) === 'Non Refund') {
            $factors[] = [
                'factor' => 'Non-Refundable Deposit',
                'impact' => 'High Risk (+35%)',
                'direction' => 'risk',
                'detail' => 'Non-refundable agency bookings carry high historical cancellation and default rates in this dataset.',
            ];
        }

        $leadTime = (int)($features['lead_time'] ?? 0);
        if ($leadTime > 150) {
            $factors[] = [
                'factor' => "High Lead Time ({$leadTime} days)",
                'impact' => 'Elevated Risk (+20%)',
                'direction' => 'risk',
                'detail' => 'Reservations made months in advance have high attrition due to evolving guest plans.',
            ];
        } elseif ($leadTime < 14) {
            $factors[] = [
                'factor' => "Short Lead Time ({$leadTime} days)",
                'impact' => 'Low Risk (-15%)',
                'direction' => 'safe',
                'detail' => 'Last-minute bookings materialize at a significantly higher rate.',
            ];
        }

        $prevCancel = (int)($features['previous_cancellations'] ?? 0);
        if ($prevCancel > 0) {
            $factors[] = [
                'factor' => "Prior Cancellations ({$prevCancel})",
                'impact' => 'Elevated Risk (+25%)',
                'direction' => 'risk',
                'detail' => 'Guest profile shows a history of previous booking cancellations.',
            ];
        }

        if ((int)($features['required_car_parking_spaces'] ?? 0) > 0) {
            $factors[] = [
                'factor' => 'Parking Space Requested',
                'impact' => 'Strong Retention (-25%)',
                'direction' => 'safe',
                'detail' => 'Drive-in travelers requesting parking rarely cancel their reservations.',
            ];
        }

        $specialReq = (int)($features['total_of_special_requests'] ?? 0);
        if ($specialReq > 0) {
            $factors[] = [
                'factor' => "{$specialReq} Special Request(s)",
                'impact' => 'Low Risk (-15%)',
                'direction' => 'safe',
                'detail' => 'Engaged guests who communicate requests exhibit high intent to complete their stay.',
            ];
        }

        if ((int)($features['is_repeated_guest'] ?? 0) === 1) {
            $factors[] = [
                'factor' => 'Repeated Guest',
                'impact' => 'Loyal Guest (-18%)',
                'direction' => 'safe',
                'detail' => 'Returning guests exhibit substantially higher commitment.',
            ];
        }

        if (empty($factors)) {
            $factors[] = [
                'factor' => 'Standard Booking Profile',
                'impact' => 'Neutral',
                'direction' => 'neutral',
                'detail' => 'Reservation attributes align with median dataset averages.',
            ];
        }

        return $factors;
    }
}
