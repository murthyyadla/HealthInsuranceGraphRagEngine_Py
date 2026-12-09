FROM python:3.12-slim
RUN useradd --system --uid 10001 app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir . && rm -rf src
USER app
EXPOSE 8000
# No args: REST API. Maintenance: docker compose run --rm api seed-graph | ingest-handbook | draw-graph
ENTRYPOINT ["myhealthinsure"]
