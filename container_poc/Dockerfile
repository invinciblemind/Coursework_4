FROM python:3.12-slim-bookworm AS coordinator
WORKDIR /app
COPY coordinator.py .
CMD ["python", "-u", "coordinator.py"]

FROM python:3.12-slim-bookworm AS arm-builder
ARG TARGETARCH
RUN if [ "$TARGETARCH" = arm64 ]; then \
      apt-get update && apt-get install -y --no-install-recommends build-essential cmake curl libgmp-dev zlib1g-dev && \
      curl -fsSL https://github.com/scipopt/scip/releases/download/v921/scipoptsuite-9.2.1.tgz -o /tmp/suite.tgz && \
      mkdir /src && tar -xzf /tmp/suite.tgz -C /src --strip-components=1 && \
      cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DSHARED=OFF -DBOOST=OFF \
        -DPAPILO=OFF -DZIMPL=OFF -DAMPL=OFF -DIPOPT=OFF -DREADLINE=OFF -DSYM=none -DGCG=OFF && \
      cmake --build /build --target scip --parallel 4 && \
      mkdir /solver && cp /build/bin/scip /solver/scip; \
    else mkdir /solver; fi

FROM python:3.12-slim-bookworm AS worker
ARG TARGETARCH
COPY --from=arm-builder /solver/ /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends time \
    && if [ "$TARGETARCH" = amd64 ]; then \
         apt-get install -y --no-install-recommends curl && \
         curl -fsSL https://github.com/scipopt/scip/releases/download/v921/SCIPOptSuite-9.2.1-Linux-debian12.deb -o /tmp/scip.deb && \
         apt-get install -y --no-install-recommends /tmp/scip.deb && rm /tmp/scip.deb; \
       else apt-get install -y --no-install-recommends libgmp10 zlib1g libstdc++6; fi \
    && scip -c quit && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY worker.py .
CMD ["python", "-u", "worker.py"]
