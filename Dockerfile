FROM python:3.13-slim
WORKDIR /srv/intelmap
RUN useradd --uid 10001 --create-home newsroom
COPY --chown=newsroom:newsroom newsroom.py national.py local_publishers.py earthquakes.py conflicts.py telegram_desk.py ./
COPY --chown=newsroom:newsroom history_api.py history_store.py story_groups.py public_history.py ./
COPY --chown=newsroom:newsroom tools/ci/validate_static_site.py ./tools/ci/
COPY requirements-postgres.txt ./
ARG POSTGRES=0
RUN if [ "$POSTGRES" = 1 ]; then pip install --no-cache-dir -r requirements-postgres.txt; fi
COPY --chown=newsroom:newsroom web ./web
COPY --chown=newsroom:newsroom editorial ./editorial
RUN mkdir .intelmap && chown newsroom:newsroom . .intelmap
USER newsroom
EXPOSE 8765
CMD ["python", "newsroom.py", "serve", "--host", "0.0.0.0", "--port", "8765"]
