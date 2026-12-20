<?php

declare(strict_types=1);

/**
 * Pure-PHP Hotel Cancellation Prediction API front controller.
 *
 * Local development server (matches frontend apiUrl http://127.0.0.1:5000):
 *   php -S 127.0.0.1:5000 backend/index.php
 */

header('Content-Type: application/json; charset=utf-8');
header('Access-Control-Allow-Origin: *');
header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
header('Access-Control-Allow-Headers: Content-Type, Authorization');

$method = strtoupper($_SERVER['REQUEST_METHOD'] ?? 'GET');
if ($method === 'OPTIONS') {
    http_response_code(204);
    exit;
}

require_once __DIR__ . '/src/Validation.php';
require_once __DIR__ . '/src/Models.php';
require_once __DIR__ . '/src/Api.php';

$requestUri = $_SERVER['REQUEST_URI'] ?? '/';
$parsedPath = parse_url($requestUri, PHP_URL_PATH);
$path = is_string($parsedPath) ? $parsedPath : '/';

// Support running inside a subdirectory under Apache (e.g. /hotel/backend/api/health)
$apiPos = strpos($path, '/api/');
if ($apiPos !== false) {
    $path = substr($path, $apiPos);
}

$rawBody = file_get_contents('php://input');
if ($rawBody === false) {
    $rawBody = '';
}

$query = [];
foreach ($_GET as $k => $v) {
    if (is_string($k) && is_scalar($v)) {
        $query[$k] = (string)$v;
    }
}

$api = new \HotelApi\Api(__DIR__);
[$status, $payload] = $api->handle($method, $path, $query, $rawBody);

http_response_code($status);
echo json_encode($payload, JSON_UNESCAPED_SLASHES | JSON_UNESCAPED_UNICODE);
