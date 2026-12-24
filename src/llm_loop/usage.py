"""
usage.py - the "what does the account say" layer for Claude usage limits.

This module owns everything about *reading* the plan's utilisation: the HTTP
round-trip, caching its response, and turning it into the three quota figures the
loop gates on. It knows nothing about *policy* (which quota to gate on, what
ceiling to allow, when to pause) — that lives in limits.py, which consumes the
`Usage` snapshots this module produces.

The figures come from `GET /api/oauth/usage` — the same endpoint the CLI's own
`/usage` panel and the status line are built from — authenticated with the OAuth
token the CLI already keeps on disk. The response is machine-readable:

    {"five_hour": {"utilization": 9.0, "resets_at": "2026-08-15T15:19:59+00:00"},
     "seven_day": {"utilization": 40.0, "resets_at": "2026-08-19T12:59:59+00:00"},
     "seven_day_sonnet": null, ...}

Each entry becomes a `UsageReading` (percent + reset epoch); the three together,
plus summary lines rendered for the log, make a `Usage` snapshot.

**Why not `claude -p "/usage"`** (what this used to do): that is not a local
command — it starts a whole session and lets the model read the panel and retell
it in prose, which we then had to parse with regexes. Measured on opus: $0.33,
17.4 s and 1174 output tokens *per check* — i.e. the measurement was spending a
noticeable slice of the very budget it measured, and the parse broke on any
rewording. This costs no tokens and ~0.3 s.

The endpoint is undocumented, so treat a failure as "no figures" rather than a
fatal error: the loop degrades to the free backstop instead, i.e. the
`rate_limit_event` the CLI emits on its own stream — which reports a hard
refusal even when this reading is missing, and which is `RateLimitEvent` below,
here for the same reason `CLAUDE_SESSION_DURATION` is.

`EMPTY_READING`, `EMPTY_USAGE` and `summary_line` are public here because
`codex_usage` builds the same snapshots from its own protocol and needs them;
`_` in this package means "this file's business" and nothing wider — see
tests/test_package_privacy.py.
"""

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Callable, NamedTuple, Optional, Tuple

# The one thing this module prints rather than computes: a reset MOMENT in the
# same wording every other line of the run uses for one. `_fmt_reset` below is
# not that wording — it is the "Aug 15, 6:19pm" of the usage summary lines, whose
# exact text is a contract with LimitPolicy.log_snapshot — so the verdict's
# `describe()` borrows the console's spelling rather than growing a third.
from .console import fmt_moment, print_line
# One event of the provider stream reaches this module — the rate-limit verdict —
# and the word the stream calls it by lives with the rest of that vocabulary.
from . import wire
from . import stopclock

# The usage endpoint, and the OAuth credentials the CLI stores for its own calls.
# ANTHROPIC_BASE_URL / CLAUDE_CONFIG_DIR are the CLI's own environment overrides,
# honoured here so a redirected install keeps working.
USAGE_URL_PATH = "/api/oauth/usage"
DEFAULT_BASE_URL = "https://api.anthropic.com"
CREDENTIALS_FILENAME = ".credentials.json"
HTTP_TIMEOUT = 10        # seconds — the CLI uses 5s; a little slack for a busy box
# Inside an ending the whole read is bounded by its budget instead
# (`UsageSource._ask`).

# The least time between two requests of one source, whoever reads it and however
# often: the endpoint answers 429 to a fleet that asks on every event (2026-12-24,
# 1-1.5 requests a minute plus retries).
USAGE_CACHE_TTL = 70  # seconds

# How long the endpoint is left alone after a 429 that names no usable
# Retry-After, and the most a named one is honoured for: a wrong header must not
# blind the gate for hours. The default is a guess: with a fleet asking about
# once a minute, 429s came in clusters of minutes (2026-12-24).
THROTTLE_PAUSE = 120       # seconds
THROTTLE_PAUSE_MAX = 900   # seconds

# How long a Claude session window lasts. The one number both users of it need:
# a run that hit a token limit waits out that window before retrying, and a
# policy with no reset time in the report falls back to "one window from now".
#
# Here rather than in a runner because it is a fact about the QUOTA, and this is
# the module that reads quotas — it was the last thing `limits` had to import a
# runner for, and that import is what made the limit rules unusable without the
# sequential loop. The +3s is an unmeasured safety margin against waking exactly
# on the boundary; it moved here verbatim and nothing here justifies the number.
CLAUDE_SESSION_DURATION = 5 * 60 * 60 + 3  # 5 hours, in seconds


class UsageReading(NamedTuple):
    """One quota from the usage report: its utilisation % and reset time.

    `percent` is None when the quota was absent or null in the response (an
    unused / not-applicable quota, e.g. the Sonnet-only week on a plan without
    one). `reset_ts` is the epoch time the quota's window resets (None if the
    response carried no reset time).
    """
    percent: Optional[float]
    reset_ts: Optional[float]


class Quota(NamedTuple):
    """One of the windows an account is metered on — the *description* of a
    quota, not a reading of it.

    Everything that needs to speak about a quota (the parser, the log lines, the
    rules in limits.py, the status line) names it through this table rather than
    with a string of its own, so the four namings cannot drift apart:

      field  — the `Usage` attribute holding its reading, and the name a
               LimitRule's `quota` selects it by.
      key    — the response key it is parsed from.
      label  — what its summary line starts with (a contract: LimitPolicy
               picks its lines by matching a rule's `label` against them).
      short  — the status line's abbreviation; a pinned row has no room for prose.
      always — pinned on the status line even with no figure to show. True for
               the windows every plan has, so the reader always sees both;
               false for the ones a plan may simply not have.
    """
    field: str
    key: str
    label: str
    short: str
    always: bool


QUOTAS = (
    Quota("session", "five_hour", "Current session", "session", True),
    Quota("week_all", "seven_day", "Current week (all models)", "week", True),
    Quota("week_sonnet", "seven_day_sonnet", "Current week (Sonnet only)",
          "week/sonnet", False),
)
QUOTA_BY_FIELD = {quota.field: quota for quota in QUOTAS}


# --- the other source of the same knowledge: the wire's own verdict ------------
#
# Every `claude` run streams a line of its own, built from the ratelimit headers
# the API already returned to it:
#
#   {"type":"rate_limit_event","rate_limit_info":{"status":"allowed",
#     "resetsAt":1786807200,"rateLimitType":"five_hour", …}}
#
# Reading it costs nothing — that stream is parsed anyway — and unlike the
# queried figures above it cannot be stale or unavailable: it is the wire's own
# verdict on the request that just went out. It carries no percentage, so it
# cannot drive a ceiling; it is the backstop *under* the proactive check in
# limits.py. "rejected" means this run hit the wall, and `resetsAt` says when
# that quota comes back.
#
# Here rather than in a runner for the reason `CLAUDE_SESSION_DURATION` is: it is
# a fact about a QUOTA, and BOTH runners read it — the sequential one out of the
# stream it renders, the parallel one out of each worker's stream — so living in
# either made the other import a loop it does not run. What does NOT live here is
# the latch remembering the last verdict: that is single-stream state, and it
# stays with the single-stream renderer, behind
# `streamrender.last_rate_limit_event`.

# Quota id -> the name the CLI itself uses for it in limit messages.
#
# A fifth naming of the windows `Quota` above describes, and deliberately not
# folded into it: this table is keyed by the ids that appear on the WIRE, and it
# carries two the usage report has no entry for at all ("seven_day_opus",
# "seven_day_overage_included"). Merging it would mean inventing report keys and
# status-line abbreviations for windows the report never mentions. Adjacency is
# the point instead — a sixth window arriving on the wire is now visibly a
# question about both tables rather than about whichever file was open.
RATE_LIMIT_LABELS = {
    "five_hour": "session limit",
    "seven_day": "weekly limit",
    "seven_day_opus": "Opus limit",
    "seven_day_sonnet": "Sonnet limit",
    "seven_day_overage_included": "usage-credit limit",
}


class RateLimitEvent(NamedTuple):
    """One rate_limit_event: which quota it is about, how it stands, when it resets.

    `status` is the API's own verdict — "allowed", "allowed_warning" (close to
    the wall) or "rejected" (refused). `resets_at` is epoch seconds, or None when
    the event carried no reset time.
    """
    status: str
    limit_type: str
    resets_at: Optional[float]

    @property
    def label(self) -> str:
        return RATE_LIMIT_LABELS.get(self.limit_type, self.limit_type or "limit")

    def describe(self) -> str:
        when = f", resets {fmt_moment(self.resets_at)}" if self.resets_at else ""
        return f"{self.label} {self.status}{when}"


def rate_limit_event_from(ev: dict) -> Optional[RateLimitEvent]:
    """The RateLimitEvent carried by a stream-json event, or None if it isn't one.

    The envelope's word is `wire`'s (one home for every literal the provider
    stream is dispatched on); the PAYLOAD's keys are this module's, because what
    a quota verdict is made of is a fact about a quota.
    """
    if wire.event_type(ev) != wire.RATE_LIMIT_EVENT:
        return None
    info = ev.get("rate_limit_info") or {}
    resets = info.get("resetsAt")
    return RateLimitEvent(
        status=str(info.get("status") or "unknown"),
        limit_type=str(info.get("rateLimitType") or ""),
        resets_at=float(resets) if isinstance(resets, (int, float)) else None,
    )


class Usage(NamedTuple):
    """A full parsed usage snapshot: the three quota readings plus summary lines
    rendered for the log. The readings are the QUOTAS above, in that order:

      * session     — the ~5-hour window ("five_hour").
      * week_all    — the weekly all-models window ("seven_day").
      * week_sonnet — the weekly Sonnet-only window ("seven_day_sonnet").

    `stale` is "" for current figures, else since when they are and, after a
    failed request, why there are no newer ones; whoever LOGS a figure logs it too.

    `summary_lines` keeps the historical "Current session: 9% used · resets …"
    wording: LimitPolicy.log_snapshot picks the lines it wants by matching a
    rule's `label` against their start, so the labels are a contract, not prose.
    """
    session: UsageReading
    week_all: UsageReading
    week_sonnet: UsageReading
    summary_lines: list
    stale: str = ""

    def readings(self) -> tuple:
        """((Quota, UsageReading), …) for every quota, in report order.

        The one way to walk a snapshot without hard-coding its field names, so a
        fourth window would reach the log and the status line by being added to
        QUOTAS alone.
        """
        return tuple((quota, getattr(self, quota.field)) for quota in QUOTAS)


EMPTY_READING = UsageReading(None, None)
EMPTY_USAGE = Usage(EMPTY_READING, EMPTY_READING, EMPTY_READING, [])


def _config_dir() -> str:
    """The CLI's config directory (~/.claude, or CLAUDE_CONFIG_DIR)."""
    return (os.environ.get("CLAUDE_CONFIG_DIR")
            or os.path.join(os.path.expanduser("~"), ".claude"))


def oauth_token() -> Optional[str]:
    """The OAuth access token to authenticate the usage request with.

    Read fresh on every call rather than cached: the CLI rewrites the credentials
    file whenever it refreshes the token, and this loop runs the CLI constantly —
    so re-reading is what keeps a long run authenticated for free.
    """
    token, failure = _read_token()
    if failure:
        print_line(f"  · no usage figures: {failure}")
    return token


def _read_token() -> Tuple[Optional[str], str]:
    """`(token, "")`, or `(None, why there is none)`."""
    env = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    if env:
        return env.strip(), ""
    path = os.path.join(_config_dir(), CREDENTIALS_FILENAME)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return None, (f"{path} not found (is this machine signed in with an "
                      f"OAuth login?)")
    except (OSError, ValueError) as e:
        return None, f"could not read {path} ({e})"
    token = (data.get("claudeAiOauth") or {}).get("accessToken")
    if not token:
        return None, f"no OAuth access token in {path}"
    return token, ""


def _iso_to_ts(value) -> Optional[float]:
    """Epoch seconds for an ISO-8601 timestamp from the report, or None.

    The endpoint returns offset-aware ISO strings ("…+00:00"); a bare "Z" suffix
    is normalised first because datetime.fromisoformat only learned it in 3.11.
    """
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _reading_from(entry) -> UsageReading:
    """Parse one quota object ({"utilization": …, "resets_at": …}) into a reading.

    A quota that does not apply to the plan comes back as JSON null, and an
    entitlement that exists but was never touched can carry a null utilisation —
    both mean "no figure", which is what an all-None reading says.
    """
    if not isinstance(entry, dict):
        return EMPTY_READING
    percent = entry.get("utilization")
    percent = float(percent) if isinstance(percent, (int, float)) else None
    return UsageReading(percent, _iso_to_ts(entry.get("resets_at")))


def _fmt_percent(percent: float) -> str:
    """"9%" / "9.5%" — drop the decimal point when the figure is a whole number."""
    return f"{percent:.0f}%" if float(percent).is_integer() else f"{percent:.1f}%"


def _fmt_reset(ts: float) -> str:
    """"Aug 15, 6:19pm" in local time — built field by field because the obvious
    strftime forms for an unpadded day/hour (%-d, %-I) are not portable to
    Windows."""
    dt = datetime.fromtimestamp(ts)
    hour = dt.hour % 12 or 12
    ampm = "am" if dt.hour < 12 else "pm"
    return f"{dt.strftime('%b')} {dt.day}, {hour}:{dt.minute:02d}{ampm}"


def summary_line(label: str, reading: UsageReading) -> str:
    """One "Current session: 9% used · resets Aug 15, 6:19pm" line for the log."""
    line = f"{label}: {_fmt_percent(reading.percent)} used"
    if reading.reset_ts is not None:
        line += f" · resets {_fmt_reset(reading.reset_ts)}"
    return line


def _throttle_pause(retry_after: Optional[str]) -> float:
    """Seconds to leave the endpoint alone after a 429 with this Retry-After."""
    try:
        seconds = int(retry_after)
    except (TypeError, ValueError):     # absent, or the HTTP-date form
        return THROTTLE_PAUSE
    return min(seconds, THROTTLE_PAUSE_MAX) if seconds > 0 else THROTTLE_PAUSE


def _usage_of(readings: dict) -> Usage:
    """The snapshot of {quota field: reading}, its summary lines rendered."""
    return Usage(**readings, summary_lines=[
        summary_line(quota.label, readings[quota.field]) for quota in QUOTAS
        if readings[quota.field].percent is not None])


def _still_open(usage: Usage, now: float, failed: bool) -> Usage:
    """`usage` as it may be read at `now`: without the windows that have reset.

    Utilisation only grows until its window resets, so an old reading of a
    window still open is a lower bound worth showing and gating on; past the
    reset it says nothing. With no reset time it says nothing either once a
    newer request has `failed`: there is no telling whether the window is open.
    """
    def open_(reading):
        return (not failed if reading.reset_ts is None
                else now < reading.reset_ts)
    return _usage_of({
        quota.field: reading if open_(reading) else EMPTY_READING
        for quota, reading in usage.readings()})


def parse_usage(data: dict) -> Usage:
    """Turn a raw /api/oauth/usage response into a Usage snapshot.

    Quotas that are absent or null come back as all-None readings and contribute
    no summary line, so a plan without a Sonnet-only week simply has nothing to
    say about it (and a rule watching it never fires). A response naming no
    quota at all is not a report: EMPTY_USAGE itself.
    """
    if not isinstance(data, dict) or not any(q.key in data for q in QUOTAS):
        return EMPTY_USAGE
    return _usage_of({quota.field: _reading_from(data.get(quota.key))
                      for quota in QUOTAS})


class Answer(NamedTuple):
    """What one request for the figures brought: them, or why there are none."""
    usage: Optional[Usage] = None
    failure: str = ""
    pause: float = 0.0      # seconds the provider wants to be left alone for


class _Known(NamedTuple):
    """What the finished requests left, replaced whole: a reader that could not
    wait for the lock (`UsageSource.get_usage`) sees one state or the next."""
    usage: Optional[Usage] = None
    read_at: float = 0.0    # epoch seconds
    failure: str = ""       # why the last request brought nothing


class UsageCache:
    """When a provider is asked for its figures, and what a read says meanwhile.

    The rules both sources share. The clock alone decides when to ask: the first
    read `ttl` seconds after the previous request makes the next one, whether
    that one failed or not, and every other read is answered from here. A failed
    request leaves the last figures standing (`_still_open`).

    No lock of its own: the owning source serialises `read` and `expire` with
    the lock its requests need anyway, so two requests never overlap and an
    older answer cannot replace a newer one.
    """

    def __init__(self, ttl: float, name: str):
        self._ttl = ttl
        self._name = name           # what the diagnostics call the figures
        self._known = _Known()
        # On time.monotonic(). A provider's pause is kept apart because `expire`
        # lifts the pacing but not the pause.
        self._next_request_at = 0.0
        self._paused_until = 0.0

    def read(self, ask: Callable[[], Answer]) -> Usage:
        """The current figures, through `ask` when a request is due.

        A spent ending makes no request and uses up no turn."""
        if time.monotonic() >= self._next_request_at and not stopclock.spent():
            self._request(ask)
        return self.figures()

    def _request(self, ask: Callable[[], Answer]) -> None:
        read_at = time.time()
        self._next_request_at = time.monotonic() + self._ttl
        try:
            answer = ask()
        except BaseException:
            self._known = self._known._replace(failure="the request broke off")
            raise
        if answer.usage is EMPTY_USAGE:     # not a report (`parse_usage`)
            answer = Answer(failure="the answer named no quota")
        if answer.usage is not None:
            self._known = _Known(answer.usage, read_at)
            return
        failure = answer.failure or "no answer"
        self._paused_until = time.monotonic() + answer.pause
        self._next_request_at = max(self._next_request_at, self._paused_until)
        if failure != self._known.failure:      # one outage, one line
            print_line(f"  · no {self._name} figures: {failure}")
        self._known = self._known._replace(failure=failure)

    def figures(self) -> Usage:
        """What is known without asking."""
        usage, read_at, failure = self._known
        if usage is None:
            return EMPTY_USAGE._replace(stale=failure)
        now = time.time()
        stale = ""
        # Twice the interval: a due request is made by the next read, not on the
        # tick. Past that nobody read, or a spent ending could not ask.
        if failure or now - read_at > 2 * self._ttl:
            stale = f"as of {fmt_moment(read_at)}" + (f"; {failure}" if failure else "")
        return _still_open(usage, now, bool(failure))._replace(stale=stale)

    def expire(self) -> None:
        """Make the next read ask, the provider's own pause permitting (e.g.
        after waiting out a window).

        The figures stay: one window's reset says nothing about the others, and
        forgetting a week over its ceiling because the session reset would
        release the run."""
        self._next_request_at = self._paused_until


class UsageSource:
    """Reads the usage endpoint; hands out parsed Usage snapshots.

    The read-only counterpart to a LimitPolicy: the policy asks this for the
    current figures and decides what to do. `UsageCache` decides when the
    endpoint is asked.
    """

    def __init__(self, cache_ttl: float = USAGE_CACHE_TTL):
        self._cache = UsageCache(cache_ttl, "usage")
        self._lock = threading.Lock()

    def _url(self) -> str:
        base = os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_BASE_URL
        return base.rstrip("/") + USAGE_URL_PATH

    def _ask(self) -> Answer:
        """GET the usage report.

        A 401 means the stored token went stale; no refresh is attempted here —
        writing the credentials file from under a running CLI is not worth the
        race, and every `claude` run the loop makes refreshes it anyway, so the
        next request picks the new token up by itself.
        """
        token, failure = _read_token()
        if not token:
            return Answer(failure=failure)
        request = urllib.request.Request(self._url(), headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "anthropic-beta": "oauth-2025-04-20",
            "User-Agent": "llm-loop",
        })
        remaining = stopclock.left()
        if remaining is None:
            return self._fetch(request)
        if remaining <= 0:      # spent while the token was read
            return self._no_answer("the stop budget is spent")
        # Inside an ending the WHOLE read is bounded, not each socket
        # operation: `urlopen`'s timeout restarts at every connect, header
        # and body chunk, and does not cover the DNS lookup at all. The
        # read runs on a daemon worker joined for what is left; one that
        # outlives the join is abandoned and ends on its own limits
        # (a socket timeout, the resolver's retries), its result unread.
        box = []
        worker = threading.Thread(target=lambda: box.append(self._fetch(request)),
                                  name="usage-read", daemon=True)
        worker.start()
        worker.join(remaining)
        return box[0] if box else self._no_answer(
            f"no answer within the stop budget's {remaining:.3g} s")

    def _no_answer(self, why: str, pause: float = 0.0) -> Answer:
        return Answer(failure=f"{self._url()} did not answer ({why})", pause=pause)

    def _fetch(self, request) -> Answer:
        """One attempt: the next one is `UsageCache`'s to time."""
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as resp:
                return Answer(parse_usage(json.loads(resp.read().decode("utf-8"))))
        except urllib.error.HTTPError as e:
            if e.code == 401:
                return Answer(failure="the stored OAuth token was rejected (401) — "
                                      "it should refresh on the next `claude` run.")
            why = f"HTTP {e.code} {e.reason}"
            if e.code != 429:
                return self._no_answer(why)
            pause = _throttle_pause(e.headers.get("Retry-After"))
            # A length, not a clock time: the text names the outage, and one
            # that changed with every refusal would be printed every time.
            return self._no_answer(f"{why}; paused for {pause:.0f} s", pause)
        except (OSError, ValueError, http.client.HTTPException) as e:
            return self._no_answer(str(e) or type(e).__name__)

    def get_usage(self, cache_value: bool = True) -> Usage:
        """The current Usage snapshot (see `UsageCache.read`).

        `cache_value` is accepted and ignored: no reader outruns the pacing.
        """
        # Waiting here is waiting for a request in flight on another thread
        # (the status line's refresher); an ending waits what it has left.
        wait = stopclock.within(None)
        if not self._lock.acquire(timeout=-1 if wait is None else wait):
            return self._cache.figures()
        try:
            return self._cache.read(self._ask)
        finally:
            self._lock.release()

    def invalidate(self) -> None:
        """Ask on the next read: see `UsageCache.expire`."""
        with self._lock:
            self._cache.expire()
