# trixie: the Z3 wheel for ARM needs glibc 2.38+
FROM python:3.13-slim-trixie
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --only-binary :all: -e .
COPY config.yaml ./
COPY web/dist ./web/dist
RUN useradd --create-home flowforge && chown flowforge /app
USER flowforge
EXPOSE 5050
CMD ["python", "-m", "src.api", "--host", "0.0.0.0", "--port", "5050"]
