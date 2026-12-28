# ezForge MCP Server — Python template Dockerfile

FROM python:3.15-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# Install dependencies from pyproject.toml (single source of truth)
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# Copy server source
COPY server.py auth.py fly_replay.py ./

# Drop to non-root user for least-privilege execution
RUN useradd --system --uid 1001 --no-create-home appuser
USER appuser

EXPOSE 8080

CMD ["python", "server.py"]
