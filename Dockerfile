# Use the published Foundry release matching the locked source revision.
ARG FOUNDRY_BASE=ghcr.io/c-daly/logos-foundry:0.7.5@sha256:058141eab48f4af0239381f6950c0909f2b6af0eeb149fba741d84abcd77858e
FROM ${FOUNDRY_BASE}

# Set working directory
WORKDIR /app/sophia

# Clear PYTHONPATH from base image — the base image sets PYTHONPATH=/app which
# causes Python to import logos_hcg from the base image's source tree (/app/logos_hcg/)
# instead of the git-pinned version installed by poetry to site-packages.
ENV PYTHONPATH=

# Share the CUDA-capable runtime across both images and source-only rebuilds.
COPY pyproject.toml poetry.lock ./
RUN --mount=type=cache,target=/root/.cache/pypoetry,sharing=locked \
    poetry install --only main --no-root --no-interaction --no-ansi

# Only the ML image needs Torchvision.
ARG SOPHIA_INSTALL_ML=0
RUN --mount=type=cache,target=/root/.cache/pypoetry,sharing=locked \
    if [ "$SOPHIA_INSTALL_ML" = "1" ]; then \
      poetry install --only main,ml --no-root --no-interaction --no-ansi; \
    fi

COPY README.md ./
COPY src/ ./src/
RUN poetry install --only-root --no-interaction --no-ansi

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "sophia.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
