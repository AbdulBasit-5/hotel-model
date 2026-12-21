# Lightweight pure-PHP 8.4 runtime (no Python or ML libraries needed at runtime)
FROM php:8.4-cli-alpine

WORKDIR /app

ENV PHP_CLI_SERVER_WORKERS=4 \
    PORT=5000

COPY index.php /app/index.php
COPY src/ /app/src/
COPY data/ /app/data/
COPY model_metadata.json survival_metadata.json /app/

EXPOSE 5000

CMD ["php", "-d", "memory_limit=256M", "-S", "0.0.0.0:5000", "/app/index.php"]
