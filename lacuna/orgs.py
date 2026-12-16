"""Organizations: accounts, classrooms, and the token ledger behind /{org}/admin.

An organization (STEM Fellowship is the first) gets its own corner of Lacuna
at /{slug}: staff sign in to a dashboard, create classrooms, and hand out join
codes; students join with a code and their runs, proposals and token spend are
attributed to their account so staff can supervise them.

Storage follows the same duality as everything else (see CLAUDE.md): locally
one JSON file under ORG_DIR, on Vercel Upstash Redis via storage.py. Both sit
behind the small `_store()` interface below so the domain code is written once.

Command budget (Redis): signed-in requests resolve their session from a short
in-process cache, usage is flushed once per stage (not per LLM call), and the
dashboard loads in one pipelined round trip.
"""

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import storage
from .config import (
    INVITE_TTL_DAYS,
    ORG_DIR,
    ORG_RUNS_PER_DAY,
    ORG_TOKEN_BUDGET,
    SESSION_TTL_DAYS,
)

SEED_PATH = Path(__file__).parent / "orgs.seed.json"
ROLES = ("admin", "instructor", "student")
STAFF = ("admin", "instructor")
# Top-level paths that can never be an org slug.
RESERVED = {
    "app", "api", "static", "launch", "admin", "login", "join", "invite", "org",
    "orgs", "docs", "redoc", "openapi", "assets", "about", "pricing", "help",
}
SLUG_RE = re.compile(r"^[a-z][a-z0-9-]{2,31}$")
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,24}$")
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I: codes get read aloud
CODE_LEN = 6


class OrgError(Exception):
    """A request the caller can fix; `status` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _day(offset: int = 0) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=offset)).strftime("%Y%m%d")


def _h(token: str) -> str:
    """Sessions and invites are stored by hash, so a leaked store is not a
    pile of live credentials."""
    return hashlib.sha256(token.encode()).hexdigest()[:40]


# ---------------------------------------------------------------- store ----


class _LocalStore:
    """One JSON file, reloaded when another process changes it (tests,
    scripts and the server stay consistent). Fine for development; deployed
    instances use Redis."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict | None = None
        self._mtime: int | None = None

    @property
    def path(self) -> Path:
        return Path(ORG_DIR) / "store.json"

    def _load(self) -> dict:
        try:
            mtime = self.path.stat().st_mtime_ns
        except OSError:
            mtime = None
        if self._data is None or mtime != self._mtime:
            data = {"kv": {}, "h": {}, "l": {}}
            if mtime is not None:
                try:
                    data.update(json.loads(self.path.read_text()))
                except (json.JSONDecodeError, OSError):
                    pass
            self._data, self._mtime = data, mtime
        return self._data

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".tmp{threading.get_ident()}")
        tmp.write_text(json.dumps(self._data))
        tmp.replace(self.path)
        self._mtime = self.path.stat().st_mtime_ns

    def get(self, key: str) -> str | None:
        with self._lock:
            ent = self._load()["kv"].get(key)
            if not ent:
                return None
            if ent[1] and ent[1] < time.time():
                del self._data["kv"][key]
                self._flush()
                return None
            return ent[0]

    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        with self._lock:
            self._load()["kv"][key] = [value, time.time() + ttl if ttl else None]
            self._flush()

    def delete(self, key: str) -> None:
        with self._lock:
            if self._load()["kv"].pop(key, None) is not None:
                self._flush()

    def incr(self, key: str, ttl: int) -> int:
        with self._lock:
            n = int(self.get(key) or 0) + 1
            ent = self._data["kv"].get(key)
            self._data["kv"][key] = [str(n), ent[1] if ent else time.time() + ttl]
            self._flush()
            return n

    def hget(self, name: str, field: str) -> str | None:
        with self._lock:
            return self._load()["h"].get(name, {}).get(field)

    def hmget(self, name: str, fields: list[str]) -> list[str | None]:
        with self._lock:
            h = self._load()["h"].get(name, {})
            return [h.get(f) for f in fields]

    def hset(self, name: str, field: str, value: str) -> None:
        with self._lock:
            self._load()["h"].setdefault(name, {})[field] = value
            self._flush()

    def hsetnx(self, name: str, field: str, value: str) -> bool:
        with self._lock:
            h = self._load()["h"].setdefault(name, {})
            if field in h:
                return False
            h[field] = value
            self._flush()
            return True

    def hdel(self, name: str, *fields: str) -> None:
        with self._lock:
            h = self._load()["h"].get(name, {})
            if any(h.pop(f, None) is not None for f in fields):
                self._flush()

    def hgetall(self, name: str) -> dict[str, str]:
        with self._lock:
            return dict(self._load()["h"].get(name, {}))

    def hgetall_many(self, names: list[str]) -> list[dict[str, str]]:
        with self._lock:
            return [self.hgetall(n) for n in names]

    def hkeys(self, name: str) -> list[str]:
        return list(self.hgetall(name))

    def hincr_many(self, items: list[tuple[str, str, int]]) -> None:
        with self._lock:
            hs = self._load()["h"]
            for name, field, n in items:
                h = hs.setdefault(name, {})
                h[field] = str(int(h.get(field) or 0) + int(n))
            self._flush()

    def lpush(self, name: str, value: str, cap: int) -> None:
        with self._lock:
            lst = self._load()["l"].setdefault(name, [])
            lst.insert(0, value)
            del lst[cap:]
            self._flush()

    def lrange(self, name: str, count: int) -> list[str]:
        with self._lock:
            return list(self._load()["l"].get(name, [])[:count])


def _pairs(flat) -> dict[str, str]:
    flat = flat or []
    if isinstance(flat, dict):
        return dict(flat)
    return {flat[i]: flat[i + 1] for i in range(0, len(flat) - 1, 2)}


class _RedisStore:
    """Upstash REST through storage.py's two primitives."""

    def get(self, key):
        return storage._cmd("GET", key)

    def set(self, key, value, ttl=None):
        storage.set(key, value, ttl_seconds=ttl)

    def delete(self, key):
        storage._cmd("DEL", key)

    def incr(self, key, ttl):
        n = storage.pipeline([["INCR", key], ["EXPIRE", key, int(ttl), "NX"]])[0]
        return int(n or 0)

    def hget(self, name, field):
        return storage._cmd("HGET", name, field)

    def hmget(self, name, fields):
        if not fields:
            return []
        return list(storage._cmd("HMGET", name, *fields) or [None] * len(fields))

    def hset(self, name, field, value):
        storage._cmd("HSET", name, field, value)

    def hsetnx(self, name, field, value):
        return int(storage._cmd("HSETNX", name, field, value) or 0) == 1

    def hdel(self, name, *fields):
        if fields:
            storage._cmd("HDEL", name, *fields)

    def hgetall(self, name):
        return _pairs(storage._cmd("HGETALL", name))

    def hgetall_many(self, names):
        return [_pairs(r) for r in storage.pipeline([["HGETALL", n] for n in names])]

    def hkeys(self, name):
        return list(storage._cmd("HKEYS", name) or [])

    def hincr_many(self, items):
        storage.pipeline([["HINCRBY", name, field, int(n)] for name, field, n in items])

    def lpush(self, name, value, cap):
        storage.pipeline([["LPUSH", name, value], ["LTRIM", name, 0, cap - 1]])

    def lrange(self, name, count):
        return list(storage._cmd("LRANGE", name, 0, count - 1) or [])


_local = _LocalStore()
_redis = _RedisStore()


def _store():
    return _redis if storage.REMOTE else _local


# Keys. Everything org-related lives under "o:" so it never collides with run
# state, telemetry or rate counters.
K_ORGS = "o:orgs"      # hash slug -> org json
K_EMAIL = "o:email"    # hash email -> "slug:uid" (an email belongs to one org)
K_JOIN = "o:join"      # hash join code -> "slug:cid"
K_TJOIN = "o:tjoin"    # hash team code -> "slug:tid"
TEAM_MAX = 5


def _k(slug: str, part: str) -> str:
    return f"o:{slug}:{part}"


def _loads(raw, default=None):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


# ----------------------------------------------------------------- orgs ----

_org_cache: dict[str, tuple[float, dict]] = {}
_slug_cache: tuple[float, set[str]] = (0.0, set())
_cls_cache: dict[str, tuple[float, dict]] = {}
_team_cache: dict[str, tuple[float, dict]] = {}
_sess_cache: dict[str, tuple[float, str, str, int]] = {}
_month_cache: dict[str, tuple[float, int]] = {}
_gate_cache: dict[tuple[str, str], tuple[float, int, int, str]] = {}
_seen_at: dict[tuple[str, str], float] = {}


def _reset_caches() -> None:
    """Drop every in-process cache (tests switch storage backends)."""
    global _slug_cache
    _slug_cache = (0.0, set())
    for cache in (_org_cache, _cls_cache, _team_cache, _sess_cache, _gate_cache, _seen_at, _user_cache, _month_cache):
        cache.clear()
    _local._data = None


def _seeds() -> dict:
    try:
        return json.loads(SEED_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _new_org(slug: str, name: str, **brand) -> dict:
    return {
        "slug": slug,
        "name": name.strip()[:80],
        "tagline": str(brand.get("tagline") or "")[:240],
        "logo_url": brand.get("logo_url") or "",
        "support_email": brand.get("support_email") or "",
        "settings": {
            "token_budget": ORG_TOKEN_BUDGET,
            "runs_per_day": ORG_RUNS_PER_DAY,
            "self_join": True,
            "email_domain": "",
            "monthly_cap": 0,
        },
        "created_at": now_iso(),
    }


def _known_slugs() -> set[str]:
    """Every org slug, cached a minute. Unknown paths (bots probing /wp-login
    and friends land on the /{slug} route) are answered from this set and
    never cost a storage read each."""
    global _slug_cache
    now = time.time()
    if now - _slug_cache[0] > 60:
        slugs = set(_seeds())
        try:
            slugs |= set(_store().hkeys(K_ORGS))
        except storage.StorageError:
            if _slug_cache[1]:
                slugs |= _slug_cache[1]
        _slug_cache = (now, slugs)
    return _slug_cache[1]


def get_org(slug: str) -> dict | None:
    slug = (slug or "").lower()
    if not SLUG_RE.match(slug) or slug in RESERVED or slug not in _known_slugs():
        return None
    hit = _org_cache.get(slug)
    if hit and time.time() - hit[0] < 30:
        return hit[1]
    org = _loads(_store().hget(K_ORGS, slug))
    if org is None:
        org = _seed_org(slug)
    if org:
        _org_cache[slug] = (time.time(), org)
    return org


def _seed_org(slug: str) -> dict | None:
    """First read of a seeded org writes it. HSETNX picks one winner across
    serverless instances; only the winner creates the seeded admin accounts."""
    seed = _seeds().get(slug)
    if not seed:
        return None
    brand = {k: v for k, v in seed.items() if k not in ("name", "admins")}
    org = _new_org(slug, seed.get("name") or slug, **brand)
    if _store().hsetnx(K_ORGS, slug, json.dumps(org)):
        for adm in seed.get("admins") or []:
            try:
                create_user(slug, adm["email"], adm.get("name") or adm["email"], role="admin")
            except OrgError:
                pass
        return org
    return _loads(_store().hget(K_ORGS, slug)) or org


def create_org(slug: str, name: str, **brand) -> dict:
    slug = (slug or "").lower().strip()
    if not SLUG_RE.match(slug) or slug in RESERVED:
        raise OrgError("Slug must be 3-32 characters: lowercase letters, digits, hyphens.")
    if not (name or "").strip():
        raise OrgError("Organization name is required.")
    org = _new_org(slug, name, **brand)
    if slug in _seeds() or not _store().hsetnx(K_ORGS, slug, json.dumps(org)):
        raise OrgError("That organization already exists.", 409)
    global _slug_cache
    _slug_cache = (0.0, _slug_cache[1])
    return org


def list_orgs() -> list[dict]:
    return [o for o in (get_org(s) for s in sorted(_known_slugs())) if o]


def update_org(slug: str, patch: dict) -> dict:
    org = _loads(_store().hget(K_ORGS, slug)) or get_org(slug)
    if not org:
        raise OrgError("Unknown organization.", 404)
    for key in ("name", "tagline", "support_email", "logo_url"):
        if key in patch and patch[key] is not None:
            org[key] = str(patch[key]).strip()[:240 if key == "tagline" else 200]
    if not org["name"]:
        raise OrgError("Organization name is required.")
    if org["logo_url"] and not org["logo_url"].startswith("https://"):
        raise OrgError("Logo URL must start with https://")
    if org["support_email"] and not EMAIL_RE.match(org["support_email"]):
        raise OrgError("Support email doesn't look like an email address.")
    st = org.setdefault("settings", {})
    for key in ("token_budget", "runs_per_day", "monthly_cap"):
        if key in patch and patch[key] is not None:
            st[key] = _nonneg(patch[key], key.replace("_", " "))
    if "self_join" in patch and patch["self_join"] is not None:
        st["self_join"] = bool(patch["self_join"])
    if "email_domain" in patch and patch["email_domain"] is not None:
        st["email_domain"] = str(patch["email_domain"]).strip().lower().lstrip("@")[:120]
    _store().hset(K_ORGS, slug, json.dumps(org))
    _org_cache[slug] = (time.time(), org)
    _gate_cache.clear()
    return org


def public_org(org: dict) -> dict:
    """What an unauthenticated visitor's page may know about an org."""
    return {k: org.get(k, "") for k in (
        "slug", "name", "tagline", "logo_url", "support_email")}


def _nonneg(value, label: str) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise OrgError(f"{label.capitalize()} must be a whole number.")
    if n < 0 or n > 10**12:
        raise OrgError(f"{label.capitalize()} is out of range.")
    return n


# ------------------------------------------------------------ passwords ----


def hash_pw(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def check_pw(password: str, stored: str | None) -> bool:
    try:
        scheme, salt, digest = (stored or "").split("$")
        if scheme != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(got.hex(), digest)
    except (ValueError, TypeError):
        return False


def _valid_pw(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise OrgError("Password must be at least 8 characters.")
    if len(password) > 200:
        raise OrgError("Password is too long.")
    return password


# ---------------------------------------------------------------- users ----


def norm_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not EMAIL_RE.match(email):
        raise OrgError("That doesn't look like an email address.")
    return email


def _norm_name(name: str) -> str:
    name = " ".join((name or "").split())[:80]
    if not name:
        raise OrgError("Name is required.")
    return name


def users(slug: str) -> dict[str, dict]:
    out = {}
    for uid, raw in _store().hgetall(_k(slug, "users")).items():
        u = _loads(raw)
        if isinstance(u, dict):
            out[uid] = u
    return out


def get_user(slug: str, uid: str) -> dict | None:
    return _loads(_store().hget(_k(slug, "users"), uid))


def _put_user(slug: str, user: dict) -> None:
    _store().hset(_k(slug, "users"), user["uid"], json.dumps(user))
    _forget(slug, user["uid"])  # role/status changes must not wait out the caches


def find_email(email: str) -> tuple[str, str] | None:
    ref = _store().hget(K_EMAIL, (email or "").strip().lower())
    if not ref or ":" not in ref:
        return None
    slug, uid = ref.split(":", 1)
    return slug, uid


def create_user(slug: str, email: str, name: str, role: str = "student",
                classes: list[str] | None = None, budget: int | None = None,
                by: str | None = None, password: str | None = None,
                via: str | None = None) -> dict:
    email, name = norm_email(email), _norm_name(name)
    if role not in ROLES:
        raise OrgError("Unknown role.")
    if password is not None:
        _valid_pw(password)
    uid = "u" + secrets.token_hex(6)
    if not _store().hsetnx(K_EMAIL, email, f"{slug}:{uid}"):
        raise OrgError(f"An account for {email} already exists.", 409)
    user = {
        "uid": uid, "email": email, "name": name, "role": role,
        "status": "active" if password else "invited",
        "classes": list(dict.fromkeys(classes or [])),
        "budget": budget,
        "pw": hash_pw(password) if password else None,
        "created_at": now_iso(), "created_by": by, "via": via,
    }
    _put_user(slug, user)
    return user


def update_user(slug: str, uid: str, patch: dict) -> dict:
    user = get_user(slug, uid)
    if not user:
        raise OrgError("Unknown user.", 404)
    if patch.get("name") is not None:
        user["name"] = _norm_name(patch["name"])
    if patch.get("role") is not None:
        if patch["role"] not in ROLES:
            raise OrgError("Unknown role.")
        user["role"] = patch["role"]
    if patch.get("status") is not None:
        if patch["status"] not in ("active", "suspended"):
            raise OrgError("Status must be active or suspended.")
        # An invited account stays "invited" until its password is set.
        if patch["status"] == "suspended" or user.get("pw"):
            user["status"] = patch["status"]
        else:
            user["status"] = "invited"
    if "budget" in patch:
        user["budget"] = None if patch["budget"] is None else _nonneg(patch["budget"], "allowance")
    if patch.get("classes") is not None:
        known = classes(slug)
        user["classes"] = [c for c in dict.fromkeys(patch["classes"]) if c in known]
    if patch.get("notes") is not None:
        user["notes"] = str(patch["notes"]).strip()[:2000]
    if patch.get("status") == "suspended":
        user["sv"] = int(user.get("sv") or 0) + 1  # paused: every session ends now
    _put_user(slug, user)
    return user


def delete_user(slug: str, uid: str) -> None:
    user = get_user(slug, uid)
    if not user:
        raise OrgError("Unknown user.", 404)
    s = _store()
    s.hdel(_k(slug, "users"), uid)
    s.hdel(K_EMAIL, user["email"])
    _forget(slug, uid)
    team = team_of(slug, uid)
    if team:
        _drop_member(slug, team, uid)


def safe_user(user: dict) -> dict:
    """A user as the browser may see it. Staff notes are kept out: callers
    that serve staff add them back explicitly."""
    out = {k: v for k, v in user.items() if k not in ("pw", "sv", "notes")}
    out["has_password"] = bool(user.get("pw"))
    return out


def end_all_sessions(slug: str, uid: str) -> dict:
    """Sign a person out everywhere: sessions carry the account's session
    version, and bumping it invalidates every cookie issued before."""
    user = get_user(slug, uid)
    if not user:
        raise OrgError("Unknown user.", 404)
    user["sv"] = int(user.get("sv") or 0) + 1
    _put_user(slug, user)
    return user


# ------------------------------------------------- sessions and invites ----


def throttle(kind: str, who: str, limit: int, window: int = 900) -> None:
    """Small fixed-window limiter for sign-in and join attempts. Fails open:
    a storage hiccup must not lock people out."""
    try:
        n = _store().incr(f"o:rl:{kind}:{_h(who)[:20]}", window)
    except storage.StorageError:
        return
    if n > limit:
        raise OrgError("Too many attempts. Wait a few minutes and try again.", 429)


def login(slug: str, email: str, password: str) -> dict:
    bad = OrgError("That email and password don't match an account here.", 401)
    ref = find_email(email)
    if not ref or ref[0] != slug:
        hash_pw(password or "x")  # keep timing similar whether or not the account exists
        raise bad
    user = get_user(slug, ref[1])
    if not user or not check_pw(password or "", user.get("pw")):
        if user and not user.get("pw"):
            raise OrgError("This account hasn't been activated yet. Use the invite link "
                           "you were sent, or ask for a new one.", 401)
        raise bad
    if user.get("status") == "suspended":
        raise OrgError("This account is paused. Contact your instructor.", 403)
    return user


def new_session(slug: str, uid: str) -> str:
    user = get_user(slug, uid) or {}
    token = secrets.token_urlsafe(32)
    _store().set(f"o:sess:{_h(token)}", f"{slug}:{uid}:{int(user.get('sv') or 0)}",
                 SESSION_TTL_DAYS * 86400)
    return token


def end_session(token: str) -> None:
    key = _h(token)
    _sess_cache.pop(key, None)
    _store().delete(f"o:sess:{key}")


def resolve_session(token: str) -> tuple[str, dict] | None:
    """(slug, user) for a session cookie. Cached 30s in-process so a run's
    burst of requests costs one storage lookup, not one each."""
    if not token or len(token) > 128:
        return None
    key = _h(token)
    hit = _sess_cache.get(key)
    now = time.time()
    if hit and now - hit[0] < 30:
        slug, uid, ver = hit[1], hit[2], hit[3]
    else:
        ref = _store().get(f"o:sess:{key}")
        if not ref or ":" not in ref:
            _sess_cache.pop(key, None)
            return None
        parts = ref.split(":")
        slug, uid = parts[0], parts[1]
        ver = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
        if len(_sess_cache) > 5000:
            _sess_cache.clear()
        _sess_cache[key] = (now, slug, uid, ver)
    user = _user_cached(slug, uid)
    if not user or int(user.get("sv") or 0) != ver:
        return None
    _touch(slug, uid)
    return slug, user


_user_cache: dict[tuple[str, str], tuple[float, dict | None]] = {}


def _user_cached(slug: str, uid: str) -> dict | None:
    hit = _user_cache.get((slug, uid))
    if hit and time.time() - hit[0] < 30:
        return hit[1]
    user = get_user(slug, uid)
    if len(_user_cache) > 5000:
        _user_cache.clear()
    _user_cache[(slug, uid)] = (time.time(), user)
    return user


def _forget(slug: str, uid: str) -> None:
    _user_cache.pop((slug, uid), None)
    _gate_cache.pop((slug, uid), None)


def _touch(slug: str, uid: str) -> None:
    """Last-seen, written at most every 10 minutes per person per instance."""
    now = time.time()
    if now - _seen_at.get((slug, uid), 0) < 600:
        return
    _seen_at[(slug, uid)] = now
    try:
        _store().hset(_k(slug, "seen"), uid, now_iso())
    except storage.StorageError:
        pass


def seen(slug: str) -> dict[str, str]:
    return _store().hgetall(_k(slug, "seen"))


def make_invite(slug: str, uid: str) -> str:
    """One-time link token that lets its holder set the account's password."""
    token = secrets.token_urlsafe(24)
    _store().set(f"o:inv:{_h(token)}", f"{slug}:{uid}", INVITE_TTL_DAYS * 86400)
    return token


def peek_invite(token: str) -> tuple[str, dict] | None:
    ref = _store().get(f"o:inv:{_h(token or '')}")
    if not ref or ":" not in ref:
        return None
    slug, uid = ref.split(":", 1)
    user = get_user(slug, uid)
    return (slug, user) if user else None


def redeem_invite(token: str, password: str) -> tuple[str, dict]:
    _valid_pw(password)
    found = peek_invite(token)
    if not found:
        raise OrgError("This invite link has expired or was already used. Ask for a new one.", 410)
    slug, user = found
    user["pw"] = hash_pw(password)
    if user.get("status") != "suspended":
        user["status"] = "active"
    user["sv"] = int(user.get("sv") or 0) + 1  # a reset link ends every old session
    _put_user(slug, user)
    _store().delete(f"o:inv:{_h(token)}")
    _store().hdel(_k(slug, "resets"), user["uid"])
    return slug, user


def set_password(slug: str, uid: str, current: str, new: str) -> None:
    user = get_user(slug, uid)
    if not user or not check_pw(current or "", user.get("pw")):
        raise OrgError("Current password is wrong.", 403)
    user["pw"] = hash_pw(_valid_pw(new))
    user["sv"] = int(user.get("sv") or 0) + 1  # caller issues this device a fresh session
    _put_user(slug, user)


def request_reset(slug: str, email: str) -> None:
    """'Forgot password' with no email service: the request waits in the
    staff dashboard until someone makes the person a new sign-in link. The
    caller answers the same way whether or not the account exists."""
    try:
        ref = find_email(norm_email(email))
    except OrgError:
        return
    if not ref or ref[0] != slug:
        return
    user = get_user(slug, ref[1])
    if user and user.get("status") != "suspended":
        _store().hset(_k(slug, "resets"), user["uid"], now_iso())


def clear_reset(slug: str, uid: str) -> None:
    _store().hdel(_k(slug, "resets"), uid)


# -------------------------------------------------------------- classes ----


def classes(slug: str, cached: bool = False) -> dict[str, dict]:
    if cached:
        hit = _cls_cache.get(slug)
        if hit and time.time() - hit[0] < 30:
            return hit[1]
    out = {}
    for cid, raw in _store().hgetall(_k(slug, "classes")).items():
        c = _loads(raw)
        if isinstance(c, dict):
            out[cid] = c
    _cls_cache[slug] = (time.time(), out)
    return out


def norm_code(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (code or "").upper())[:12]


def _claim_code(slug: str, cid: str) -> str:
    for _ in range(20):
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LEN))
        if _store().hsetnx(K_JOIN, code, f"{slug}:{cid}"):
            return code
    raise OrgError("Couldn't allocate a join code. Try again.", 503)


def _put_class(slug: str, cls: dict) -> None:
    _store().hset(_k(slug, "classes"), cls["cid"], json.dumps(cls))
    _cls_cache.pop(slug, None)
    _gate_cache.clear()


def create_class(slug: str, name: str, by: str, description: str = "",
                 budget: int | None = None, instructors: list[str] | None = None) -> dict:
    cid = "c" + secrets.token_hex(4)
    cls = {
        "cid": cid, "name": _norm_name(name),
        "description": " ".join((description or "").split())[:240],
        "code": _claim_code(slug, cid), "open": True, "archived": False,
        "budget": None if budget is None else _nonneg(budget, "allowance"),
        "instructors": list(dict.fromkeys(instructors or [])),
        "created_at": now_iso(), "created_by": by,
    }
    _put_class(slug, cls)
    return cls


def update_class(slug: str, cid: str, patch: dict) -> dict:
    cls = classes(slug).get(cid)
    if not cls:
        raise OrgError("Unknown classroom.", 404)
    if patch.get("name") is not None:
        cls["name"] = _norm_name(patch["name"])
    if patch.get("description") is not None:
        cls["description"] = " ".join(str(patch["description"]).split())[:240]
    if "budget" in patch:
        cls["budget"] = None if patch["budget"] is None else _nonneg(patch["budget"], "allowance")
    for flag in ("open", "archived"):
        if patch.get(flag) is not None:
            cls[flag] = bool(patch[flag])
    if patch.get("instructors") is not None:
        cls["instructors"] = list(dict.fromkeys(patch["instructors"]))
    _put_class(slug, cls)
    return cls


def regen_code(slug: str, cid: str) -> dict:
    cls = classes(slug).get(cid)
    if not cls:
        raise OrgError("Unknown classroom.", 404)
    old = cls.get("code")
    cls["code"] = _claim_code(slug, cid)
    _put_class(slug, cls)
    if old:
        _store().hdel(K_JOIN, old)
    return cls


def delete_class(slug: str, cid: str) -> None:
    cls = classes(slug).get(cid)
    if not cls:
        raise OrgError("Unknown classroom.", 404)
    for user in users(slug).values():
        if cid in user.get("classes", []):
            user["classes"] = [c for c in user["classes"] if c != cid]
            _put_user(slug, user)
    s = _store()
    s.hdel(_k(slug, "classes"), cid)
    if cls.get("code"):
        s.hdel(K_JOIN, cls["code"])
    _cls_cache.pop(slug, None)
    for team in list(teams(slug).values()):
        if team.get("cid") == cid:
            delete_team(slug, team["tid"])


def class_by_code(slug: str, code: str) -> dict:
    """The joinable classroom for a code, or an OrgError the student can read."""
    code = norm_code(code)
    ref = _store().hget(K_JOIN, code) if len(code) == CODE_LEN else None
    cls = None
    if ref and ref.split(":", 1)[0] == slug:
        cls = classes(slug).get(ref.split(":", 1)[1])
    if not cls or cls.get("archived"):
        raise OrgError("That join code isn't valid. Check it with your instructor.", 404)
    if not cls.get("open", True):
        raise OrgError(f"{cls['name']} isn't accepting new members right now.", 403)
    return cls


def join_new(slug: str, code: str, name: str, email: str, password: str) -> dict:
    """A student creates their own account with a classroom's join code."""
    org = get_org(slug)
    if not org:
        raise OrgError("Unknown organization.", 404)
    if not org["settings"].get("self_join", True):
        raise OrgError("Self sign-up is turned off. Ask your instructor for an invite.", 403)
    cls = class_by_code(slug, code)
    email = norm_email(email)
    domain = org["settings"].get("email_domain")
    if domain and not email.endswith("@" + domain):
        raise OrgError(f"Use your @{domain} email address to join.", 403)
    return create_user(slug, email, name, role="student", classes=[cls["cid"]],
                       password=_valid_pw(password), via=f"code:{cls['code']}")


def join_existing(slug: str, uid: str, code: str) -> dict:
    cls = class_by_code(slug, code)
    user = get_user(slug, uid)
    if not user:
        raise OrgError("Unknown user.", 404)
    if cls["cid"] not in user.get("classes", []):
        user.setdefault("classes", []).append(cls["cid"])
        _put_user(slug, user)
    return cls



# ---------------------------------------------------------------- teams ----
# A team is 1-5 students in one classroom who share their runs: any member can
# open, drive and turn in any teammate's run, and feedback on a run is seen by
# the whole team. A person is on at most one team. Token spend stays on the
# account of whoever started the run (the ledger is per run owner).


def teams(slug: str, cached: bool = False) -> dict[str, dict]:
    if cached:
        hit = _team_cache.get(slug)
        if hit and time.time() - hit[0] < 10:
            return hit[1]
    out = {}
    for tid, raw in _store().hgetall(_k(slug, "teams")).items():
        t = _loads(raw)
        if isinstance(t, dict):
            out[tid] = t
    _team_cache[slug] = (time.time(), out)
    return out


def _put_team(slug: str, team: dict) -> None:
    _store().hset(_k(slug, "teams"), team["tid"], json.dumps(team))
    _team_cache.pop(slug, None)


def team_of(slug: str, uid: str, cached: bool = False) -> dict | None:
    for t in teams(slug, cached).values():
        if uid in t.get("members", []):
            return t
    return None


def teammates(slug: str, uid: str) -> set[str]:
    """The person and everyone on their team. Cached for seconds: the run
    guard asks on every request."""
    team = team_of(slug, uid, cached=True)
    return set(team["members"]) | {uid} if team else {uid}


def _claim_team_code(slug: str, tid: str) -> str:
    for _ in range(20):
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LEN))
        if _store().hsetnx(K_TJOIN, code, f"{slug}:{tid}"):
            return code
    raise OrgError("Couldn't allocate a team code. Try again.", 503)


def _team_name(name: str) -> str:
    name = " ".join((name or "").split())[:60]
    if not name:
        raise OrgError("Give the team a name.")
    return name


def _check_member(slug: str, uid: str, cid: str) -> dict:
    user = get_user(slug, uid)
    if not user or user.get("role") != "student":
        raise OrgError("Only students can be on a team.", 400)
    if cid not in user.get("classes", []):
        raise OrgError(f"{user['name']} isn't in that classroom.", 400)
    if team_of(slug, uid):
        raise OrgError(f"{user['name']} is already on a team.", 409)
    return user


def create_team(slug: str, name: str, cid: str, members: list[str], by: str) -> dict:
    cls = classes(slug).get(cid)
    if not cls or cls.get("archived"):
        raise OrgError("Unknown classroom.", 404)
    members = list(dict.fromkeys(members))
    if not members:
        raise OrgError("A team needs at least one member.")
    if len(members) > TEAM_MAX:
        raise OrgError(f"A team has at most {TEAM_MAX} people.")
    for uid in members:
        _check_member(slug, uid, cid)
    tid = "t" + secrets.token_hex(4)
    team = {"tid": tid, "name": _team_name(name), "cid": cid, "members": members,
            "code": _claim_team_code(slug, tid), "created_at": now_iso(), "created_by": by}
    _put_team(slug, team)
    return team


def team_by_code(slug: str, code: str) -> dict:
    code = norm_code(code)
    ref = _store().hget(K_TJOIN, code) if len(code) == CODE_LEN else None
    team = None
    if ref and ref.split(":", 1)[0] == slug:
        team = teams(slug).get(ref.split(":", 1)[1])
    if not team:
        raise OrgError("That team code isn't valid. Ask a teammate for it.", 404)
    return team


def join_team(slug: str, uid: str, code: str) -> dict:
    team = team_by_code(slug, code)
    if len(team["members"]) >= TEAM_MAX:
        raise OrgError(f"{team['name']} already has {TEAM_MAX} people.", 409)
    _check_member(slug, uid, team["cid"])
    team["members"].append(uid)
    _put_team(slug, team)
    return team


def _drop_member(slug: str, team: dict, uid: str) -> None:
    team["members"] = [m for m in team["members"] if m != uid]
    if team["members"]:
        _put_team(slug, team)
    else:
        delete_team(slug, team["tid"])


def leave_team(slug: str, uid: str) -> None:
    team = team_of(slug, uid)
    if not team:
        raise OrgError("You aren't on a team.", 404)
    _drop_member(slug, team, uid)


def update_team(slug: str, tid: str, name: str | None = None,
                add: list[str] | None = None, remove: list[str] | None = None) -> dict:
    team = teams(slug).get(tid)
    if not team:
        raise OrgError("Unknown team.", 404)
    if name is not None:
        team["name"] = _team_name(name)
    team["members"] = [m for m in team["members"] if m not in set(remove or [])]
    for uid in dict.fromkeys(add or []):
        if uid in team["members"]:
            continue
        if len(team["members"]) >= TEAM_MAX:
            raise OrgError(f"A team has at most {TEAM_MAX} people.")
        _check_member(slug, uid, team["cid"])
        team["members"].append(uid)
    if not team["members"]:
        delete_team(slug, tid)
        return {**team, "deleted": True}
    _put_team(slug, team)
    return team


def delete_team(slug: str, tid: str) -> None:
    team = teams(slug).get(tid)
    if not team:
        raise OrgError("Unknown team.", 404)
    s = _store()
    s.hdel(_k(slug, "teams"), tid)
    if team.get("code"):
        s.hdel(K_TJOIN, team["code"])
    _team_cache.pop(slug, None)


# ------------------------------------------------- usage, budgets, runs ----


def record_usage(slug: str, uid: str, run_id: str, tokens_in: int, tokens_out: int) -> None:
    """Add one stage's token spend to the ledger: lifetime per person, per
    day (month-keyed hash, so the dashboard's 30-day chart is two reads), and
    per run."""
    day = _day()
    month, dd = _k(slug, f"um:{day[:6]}"), day[6:]
    _store().hincr_many([
        (_k(slug, "usage"), f"{uid}:i", tokens_in),
        (_k(slug, "usage"), f"{uid}:o", tokens_out),
        (month, f"{dd}:{uid}:i", tokens_in),
        (month, f"{dd}:{uid}:o", tokens_out),
        (_k(slug, "urun"), f"{run_id}:i", tokens_in),
        (_k(slug, "urun"), f"{run_id}:o", tokens_out),
        (_k(slug, "mtot"), day[:6], tokens_in + tokens_out),
    ])
    hit_m = _month_cache.get(slug)
    if hit_m:
        _month_cache[slug] = (hit_m[0], hit_m[1] + tokens_in + tokens_out)
    hit = _gate_cache.get((slug, uid))
    if hit:  # keep the cached allowance check honest between refreshes
        _gate_cache[(slug, uid)] = (hit[0], hit[1] + tokens_in + tokens_out, hit[2], hit[3])


def _split_io(flat: dict[str, str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for field, val in flat.items():
        key, _, kind = field.rpartition(":")
        if kind not in ("i", "o"):
            continue
        ent = out.setdefault(key, {"in": 0, "out": 0})
        ent["in" if kind == "i" else "out"] = int(val or 0)
    return out


def month_tokens(slug: str, cached: bool = False) -> int:
    """Tokens the whole org has used this calendar month (UTC)."""
    hit = _month_cache.get(slug)
    if cached and hit and time.time() - hit[0] < 15:
        return hit[1]
    n = int(_store().hget(_k(slug, "mtot"), _day()[:6]) or 0)
    _month_cache[slug] = (time.time(), n)
    return n


def user_usage(slug: str, uid: str) -> dict[str, int]:
    i, o = _store().hmget(_k(slug, "usage"), [f"{uid}:i", f"{uid}:o"])
    return {"in": int(i or 0), "out": int(o or 0)}


def effective_budget(org: dict, user: dict, cls_map: dict[str, dict]) -> int:
    """Token allowance for a person; 0 means no limit. A personal override
    wins, then the most generous of their classrooms', then the org default.
    Staff are not limited unless given an explicit allowance."""
    if user.get("budget") is not None:
        return int(user["budget"])
    if user.get("role") in STAFF:
        return 0
    default = int(org["settings"].get("token_budget") or 0)
    # A classroom without its own allowance gives the org default, so joining
    # a stricter classroom never lowers what another classroom already allows.
    per_class = [default if cls_map[c].get("budget") is None else int(cls_map[c]["budget"])
                 for c in user.get("classes", []) if c in cls_map and not cls_map[c].get("archived")]
    if not per_class:
        return default
    return 0 if 0 in per_class else max(per_class)


def spend_gate(slug: str, uid: str) -> None:
    """Called before every LLM-spending stage of an org run. Raises when the
    account is paused or its token allowance is spent. Cached 15s per person."""
    hit = _gate_cache.get((slug, uid))
    if hit and time.time() - hit[0] < 15:
        _, used, budget, status = hit
    else:
        org, user = get_org(slug), get_user(slug, uid)
        if not org or not user:
            raise OrgError("This account no longer exists.", 403)
        usage = user_usage(slug, uid)
        used, status = usage["in"] + usage["out"], user.get("status", "active")
        budget = effective_budget(org, user, classes(slug, cached=True))
        if len(_gate_cache) > 5000:
            _gate_cache.clear()
        _gate_cache[(slug, uid)] = (time.time(), used, budget, status)
    if status == "suspended":
        raise OrgError("This account is paused. Contact your instructor.", 403)
    org = get_org(slug) or {}
    cap = int((org.get("settings") or {}).get("monthly_cap") or 0)
    user = _user_cached(slug, uid) or {}
    if cap and user.get("role") not in STAFF and month_tokens(slug, cached=True) >= cap:
        raise OrgError(f"{org.get('name', 'Your organization')} has used its token budget for this "
                       "month. An admin can raise it in Settings.", 429)
    if budget and used >= budget:
        raise OrgError("You've used your token allowance for this class. "
                       "Ask your instructor to raise it to keep going.", 429)


def check_run_quota(org: dict, user: dict) -> None:
    """Org members get the org's own runs-per-day cap instead of the public
    beta's per-IP faucet (a whole classroom shares one school IP)."""
    cap = int(org["settings"].get("runs_per_day") or 0)
    if not cap or user.get("role") in STAFF:
        return
    try:
        n = _store().incr(_k(org["slug"], f"rl:{_day()}:{user['uid']}"), 172800)
    except storage.StorageError:
        return
    if n > cap:
        raise OrgError(f"That's your {cap} runs for today. Come back tomorrow, "
                       "or ask your instructor to raise the daily limit.", 429)


def sync_run(slug: str, meta: dict | None, uid: str | None,
             tokens_in: int = 0, tokens_out: int = 0) -> None:
    """Called from Pipeline.save(): keep the org's run index current and
    flush any token spend accumulated since the last save."""
    if meta:
        _store().hset(_k(slug, "runs"), meta["run_id"], json.dumps(meta))
    if uid and (tokens_in or tokens_out) and meta:
        record_usage(slug, uid, meta["run_id"], tokens_in, tokens_out)


def runs(slug: str) -> dict[str, dict]:
    return {rid: m for rid, m in ((r, _loads(v)) for r, v in
            _store().hgetall(_k(slug, "runs")).items()) if isinstance(m, dict)}


def work_of(slug: str, uid: str) -> list[dict]:
    """One person's runs and their teammates', newest first, with the feedback
    left on each."""
    runs_, fb, rev = _store().hgetall_many([_k(slug, "runs"), _k(slug, "fb"), _k(slug, "rev")])
    team = team_of(slug, uid)
    crew = set(team["members"]) | {uid} if team else {uid}
    names = {m: (get_user(slug, m) or {}).get("name", "") for m in crew if m != uid}
    mine = [m for m in (_loads(v) for v in runs_.values())
            if isinstance(m, dict) and m.get("uid") in crew]
    mine.sort(key=lambda m: m.get("created_at") or "", reverse=True)
    return [{**m, "feedback": _loads(fb.get(m["run_id"]), []) or [],
             "review": _loads(rev.get(m["run_id"])),
             "by": names.get(m.get("uid"), "") if m.get("uid") != uid else ""} for m in mine[:60]]


def get_run_meta(slug: str, run_id: str) -> dict | None:
    return _loads(_store().hget(_k(slug, "runs"), run_id))


def add_feedback(slug: str, run_id: str, by: dict, text: str) -> list[dict]:
    text = (text or "").strip()[:4000]
    if not text:
        raise OrgError("Feedback is empty.")
    notes = _loads(_store().hget(_k(slug, "fb"), run_id), []) or []
    notes.append({"by": by["uid"], "name": by["name"], "at": now_iso(), "text": text})
    _store().hset(_k(slug, "fb"), run_id, json.dumps(notes[-30:]))
    set_review(slug, run_id, by, True)  # writing feedback is reviewing it
    return notes


# ---------------------------------------------------- turn in and review ----
# A run's review state: absent (just work), "submitted" (the student turned it
# in for feedback) or "reviewed" (staff looked at it, or returned feedback).


def get_review(slug: str, run_id: str) -> dict | None:
    return _loads(_store().hget(_k(slug, "rev"), run_id))


def submit_run(slug: str, run_id: str, uid: str, note: str = "") -> dict:
    meta = get_run_meta(slug, run_id)
    if not meta or meta.get("uid") not in teammates(slug, uid):
        raise OrgError("Unknown run.", 404)
    rev = {"state": "submitted", "submitted_at": now_iso(),
           "note": " ".join((note or "").split())[:500]}
    _store().hset(_k(slug, "rev"), run_id, json.dumps(rev))
    return rev


def unsubmit_run(slug: str, run_id: str, uid: str) -> None:
    meta = get_run_meta(slug, run_id)
    if not meta or meta.get("uid") not in teammates(slug, uid):
        raise OrgError("Unknown run.", 404)
    rev = get_review(slug, run_id)
    if rev and rev.get("state") == "reviewed":
        raise OrgError("Your instructor has already reviewed this one.", 409)
    _store().hdel(_k(slug, "rev"), run_id)


def set_review(slug: str, run_id: str, by: dict, reviewed: bool) -> dict | None:
    rev = get_review(slug, run_id) or {}
    if reviewed:
        rev.update({"state": "reviewed", "at": now_iso(), "by": by["uid"], "name": by["name"]})
    elif rev.get("submitted_at"):
        rev = {k: rev[k] for k in ("submitted_at", "note") if k in rev}
        rev["state"] = "submitted"
    else:
        _store().hdel(_k(slug, "rev"), run_id)
        return None
    _store().hset(_k(slug, "rev"), run_id, json.dumps(rev))
    return rev


# --------------------------------------------------------- announcements ----


def announcements(slug: str) -> list[dict]:
    out = [a for a in (_loads(v) for v in _store().hgetall(_k(slug, "ann")).values())
           if isinstance(a, dict)]
    out.sort(key=lambda a: (a.get("at") or "", a.get("ts") or 0), reverse=True)
    return out


def post_announcement(slug: str, by: dict, text: str, cid: str = "", title: str = "") -> dict:
    text = (text or "").strip()[:2000]
    if not text:
        raise OrgError("Write the announcement first.")
    if cid and cid not in classes(slug):
        raise OrgError("Unknown classroom.", 404)
    ann = {"id": "a" + secrets.token_hex(5), "cid": cid or "", "text": text,
           "by": by["uid"], "name": by["name"], "at": now_iso(), "ts": time.time()}
    if title:
        ann["title"] = title.strip()[:200]
    s = _store()
    s.hset(_k(slug, "ann"), ann["id"], json.dumps(ann))
    return ann


def edit_announcement(slug: str, ann: dict, by: dict, title: str, text: str, cid: str) -> dict:
    title, text = title.strip()[:200], text.strip()[:2000]
    if not title:
        raise OrgError("Add a title.")
    if not text:
        raise OrgError("Write the announcement first.")
    if cid and cid not in classes(slug):
        raise OrgError("Unknown classroom.", 404)
    updated = {**ann, "title": title, "text": text, "cid": cid,
               "updated_at": now_iso(), "updated_by": by["uid"]}
    _store().hset(_k(slug, "ann"), ann["id"], json.dumps(updated))
    return updated


def delete_announcement(slug: str, ann_id: str) -> None:
    _store().hdel(_k(slug, "ann"), ann_id)


def purge_run_index(slug: str, run_id: str) -> None:
    """Drop a run from the org's records (index, feedback, review, per-run
    tokens). Token totals per person and per day stay: they are the bill."""
    s = _store()
    s.hdel(_k(slug, "runs"), run_id)
    s.hdel(_k(slug, "fb"), run_id)
    s.hdel(_k(slug, "rev"), run_id)
    s.hdel(_k(slug, "urun"), f"{run_id}:i", f"{run_id}:o")


def audit(slug: str, actor: dict | None, action: str, detail: str = "") -> None:
    """Who changed what. Best-effort: never fails the action it records."""
    try:
        _store().lpush(_k(slug, "audit"), json.dumps({
            "at": now_iso(), "by": (actor or {}).get("name") or "system",
            "uid": (actor or {}).get("uid"), "action": action, "detail": detail[:300],
        }), 300)
    except storage.StorageError:
        pass


def snapshot(slug: str) -> dict:
    """Everything the dashboard needs, in one pipelined round trip."""
    day = _day()
    prev = (datetime.now(timezone.utc).replace(day=1) - timedelta(days=1)).strftime("%Y%m")
    names = ["users", "classes", "usage", "runs", "seen", "fb", "urun",
             f"um:{day[:6]}", f"um:{prev}", "rev", "resets", "ann", "mtot", "teams"]
    raw = _store().hgetall_many([_k(slug, n) for n in names])
    users_, classes_, usage, runs_, seen_, fb, urun, m_now, m_prev, rev, resets, ann, mtot, teams_ = raw

    def objs(h):
        return {k: v for k, v in ((k, _loads(v)) for k, v in h.items()) if v is not None}

    days: dict[str, dict[str, dict[str, int]]] = {}
    for month, flat in ((day[:6], m_now), (prev, m_prev)):
        for field, val in flat.items():
            parts = field.split(":")
            if len(parts) != 3 or parts[2] not in ("i", "o"):
                continue
            ent = days.setdefault(month + parts[0], {}).setdefault(parts[1], {"in": 0, "out": 0})
            ent["in" if parts[2] == "i" else "out"] = int(val or 0)
    return {
        "users": objs(users_), "classes": objs(classes_), "teams": objs(teams_), "usage": _split_io(usage),
        "runs": objs(runs_), "seen": seen_, "feedback": objs(fb),
        "run_usage": _split_io(urun), "days": days,
        "reviews": objs(rev), "resets": resets,
        "announcements": sorted(objs(ann).values(), key=lambda a: (a.get("at") or "", a.get("ts") or 0),
                                reverse=True),
        # The day hash covers the same month; it also counts spend recorded
        # before the running total existed.
        "month_tokens": max(int(mtot.get(day[:6]) or 0),
                            sum(int(v or 0) for f, v in m_now.items() if f.count(":") == 2)),
    }


def audit_log(slug: str, count: int = 60) -> list[dict]:
    """Newest first. The store keeps the last 300 entries."""
    return [a for a in (_loads(r) for r in _store().lrange(_k(slug, "audit"), count)) if a]
