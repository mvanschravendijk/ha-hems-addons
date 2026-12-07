# Debian (glibc) instead of the Alpine add-on base: LightGBM, pandas and
# numpy ship ready-made aarch64 wheels for glibc, so nothing is compiled
# on the ODROID.
ARG BUILD_FROM
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY hems ./hems

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "hems"]
