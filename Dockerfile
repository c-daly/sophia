# Use the published Foundry release matching the locked source revision.
ARG FOUNDRY_BASE=ghcr.io/c-daly/logos-foundry:0.7.08@sha256:c91569086948bf276f91ad0b67c370bbae68c6059ca00dd47269d376c2332a0c
FROM ${FOUNDRY_BASE}

# Set working directory
WORKDIR /app/sophia

# Clear PYTHONPATH from base image — the base image sets PYTHONPATH=/app which
# causes Python to import logos_hcg from the base image's source tree (/app/logos_hcg/)
# instead of the git-pinned version installed by poetry to site-packages.
ENV PYTHONPATH=

# Select the locked CPU runtime or the separately locked ML image dependencies.
ARG SOPHIA_INSTALL_ML=0
COPY pyproject.toml poetry.lock ./
COPY README.md ./
COPY deployment/ml/pyproject.toml deployment/ml/poetry.lock ./deployment/ml/
RUN --mount=type=cache,target=/root/.cache/pypoetry,sharing=locked \
    if [ "$SOPHIA_INSTALL_ML" = "1" ]; then \
      poetry --directory deployment/ml install --only main --no-root --no-directory --no-interaction --no-ansi; \
    else \
      poetry install --only main --no-root --no-interaction --no-ansi; \
    fi

COPY src/ ./src/
RUN poetry install --only-root --no-interaction --no-ansi

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "sophia.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
