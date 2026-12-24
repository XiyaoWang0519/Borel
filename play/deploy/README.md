# Short public Borel trial

The private archive contains both final u68722 weights. Keep it off web roots
and public releases. Run one Waitress process on a dedicated Linux host behind
Caddy. Each game lives in that process. The parent owns the registry and starts
a pool of CPU workers for blind inference. Keep HTTP traffic on the single
parent so a refresh always finds the same match.

## Package offline

From the repository root, with Python 3.11+ and the two trusted slim files:

```sh
python3 play/deploy/package.py --lemma "$LEMMA" --theorem "$THEOREM" borel.tar > borel.sha256
```

Use a fresh output name. The packager takes working copies of tracked runtime
sources plus an explicit list of web and deployment files. No repository
metadata, credentials, prior games or machine-specific extensions are needed.
Before releasing, verify the intended domain, audience, recording disclosure,
retention and removal process, hosting region and budget. Rehearse on the
target host before sharing a link.

## On a dedicated host after launch approval

Use Ubuntu 24.04 x86-64 with Python 3.12, python3-venv, python3-dev, g++,
CMake, Ninja and Caddy 2.11 or newer installed. Use a fresh host and an
empty /opt/borel. Transfer the archive privately, compare its digest with
the original, then run as the deployment administrator from the transfer
directory. The build downloads CPU-only PyTorch and dependencies.

```sh
set -eu
sha256sum -c borel.sha256
useradd --system --user-group --home-dir /var/lib/borel --shell /usr/sbin/nologin borel
install -d -m 0755 /opt/borel
tar --no-same-owner -xf borel.tar -C /opt/borel
cd /opt/borel
chown -R root:borel models
chmod 0750 models
chmod 0640 models/*.pt
sh play/deploy/build.sh
.venv/bin/python -m pip freeze > installed.txt
install -m 0644 play/deploy/borel.service /etc/systemd/system/borel.service
```

Set TABLE_HOST to the real lowercase DNS hostname, without a scheme or path.
Point its A record at this host and publish an AAAA record only if IPv6 works.
Allow TCP 80 and 443, restrict administrator access, and keep 18700 private.
Use Caddy directly at the edge. Its proxy overwrites X-Table-Client using the
TCP peer, so putting another proxy in front would group clients together.
Use a dedicated Caddy instance without unrelated sites.

```sh
: "${TABLE_HOST:?set a real hostname first}"
export TABLE_HOST
printf 'TABLE_HOST=%s\nTABLE_WORKERS=4\nTABLES=32\n' "$TABLE_HOST" > /etc/borel.env
install -d /etc/systemd/system/caddy.service.d
printf '[Service]\nEnvironmentFile=/etc/borel.env\n' > /etc/systemd/system/caddy.service.d/borel.conf
caddy validate --config play/deploy/Caddyfile
install -m 0644 play/deploy/Caddyfile /etc/caddy/Caddyfile
systemctl daemon-reload
systemctl enable --now borel
# Wait for the two model checksums and initial load before enabling the edge.
curl --retry 10 --retry-delay 2 --retry-connrefused -fsS -H "Host: $TABLE_HOST" http://127.0.0.1:18700/healthz
systemctl enable caddy
systemctl restart caddy
curl -fsS "https://$TABLE_HOST/healthz"
```

Caddy requests the certificate automatically. The admin API is disabled, so
use restart for configuration changes. Check the public page from a separate
network, play with saving unchecked, refresh, and test the intended mobile
webviews. Keep test replays separate from human data. Use a private staging
instance for load testing. Check RAM, CPU and slow decisions before increasing
TABLE_WORKERS. Change /etc/borel.env only between sessions.

## Before opening seats

32 is an admission limit, not a throughput guarantee. On an idle host, before
starting the service, run this as the unprivileged service user from /opt/borel:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=python:. \
  .venv/bin/python -m play.deploy.capacity --models models --tables 32 --workers 4
```

This short probe uses both final opponents and the whole-turn API. It reports seconds for queued
simultaneous deals and four moves per player, with 2–4 seconds between moves.
It excludes HTTP, recording and late rounds. Check the slowest starts and
play p95, reduce TABLES if needed and verify the actual HTTPS path separately.
Increasing TABLES leaves the process count unchanged. For the 32-seat
rehearsal, reserve four cores for inference. Re-test with other CPU jobs
running before sharing the host. In the browser, each AI play overlaps
the next request, so measure both initial latency and stalls between plays.

## Operation and shutdown

- 32 blind seats plus one practice seat by default. Four inference slots
  across both modes, one CPU thread each. Each spawned worker loads both
  actors. Budget for four copies plus the parent and check combined RSS.
  A match lock serializes turns. Allow model startup time before health checks.
  Full tables reject new starts with HTTP 429. No automatic waitlist. Idle
  tables expire after ten minutes and are reclaimed on access or a new deal.
- API requests use an in-memory burst limit of 24 per IPv4 address or IPv6
  /64, refilling five per second. Starts also cost one of four credits,
  refilling one every 15 seconds. A 429 does not schedule a game. No raw IP
  is written to replays. Proxy error logs may contain network metadata.
- Health is GET /healthz. Check systemctl status borel caddy and journalctl
  -u borel for faults. Monitor free space under /var/lib/borel. There is no
  automatic purge. A restart drops live matches. Saved files persist at match
  start, round boundaries and flags, not every in-progress move.
- At the end stop Caddy, allow any pending writes to complete, then stop
  borel. Privately copy /var/lib/borel, verify the copy by checksum and run
  `python -m play.trial DIRECTORY` on each lineup/engine directory separately
  with the matching engine. Confirm the backup before retiring the machine
  under the agreed retention and spending limits.
