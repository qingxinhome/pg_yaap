FROM docker.cnb.cool/yuuchlab/pg_yaap:latest

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
      git openssh-server curl ca-certificates htop procps util-linux \
    && rm -rf /var/lib/apt/lists/*

# Let CNB manage the workspace container lifecycle rather than starting PostgreSQL as PID 1.
ENTRYPOINT []
CMD ["sleep", "infinity"]
