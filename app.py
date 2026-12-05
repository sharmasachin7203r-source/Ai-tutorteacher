
"""
AI Tutor Backend - Improved Version
Install: pip install flask
Run: python app.py

Optional environment variables:
GEMINI_API_KEY
GEMINI_MODEL
PORT
RATE_LIMIT_PER_MIN
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import wraps

from flask import Flask, g, jsonify, request, send_from_directory, session

# ---------------- CONFIG ----------------

PORT = int(os.environ.get("PORT", "5000"))
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash").strip()
RATE_LIMIT_PER_MIN = max(1, int(os.environ.get("RATE_LIMIT_PER_MIN", "30")))

MAX_MSG_LEN = 1000
MAX_ARRAY_LEN = 200
CACHE_TTL = 600
MAX_CACHE_ENTRIES = 500

app = Flask(__name__, static_folder=None)

app.config.update(
    SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or os.urandom(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "0") == "1",
    MAX_CONTENT_LENGTH=16 * 1024,
    JSON_AS_ASCII=False,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

log = logging.getLogger("AI-TUTOR")

_lock = threading.RLock()
_cache = {}
_rate = defaultdict(deque)

_stats = {
    "total_requests": 0,
    "chat_requests": 0,
    "tutor_requests": 0,
    "blocked": 0,
    "cache_hits": 0,
    "errors": 0,
    "started_at": datetime.now(timezone.utc).isoformat()
}


# ---------------- HELPERS ----------------

def now_iso():
    return datetime.now(timezone.utc).isoformat()


def get_client_ip():
    # Forwarded IP is not trusted by default.
    # Only enable TRUST_PROXY behind a trusted proxy.
    if os.environ.get("TRUST_PROXY", "0") == "1":
        forwarded = request.headers.get("X-Forwarded-For", "")
        if forwarded:
            return forwarded.split(",")[0].strip()[:64]

    return (request.remote_addr or "unknown")[:64]


def clean_input(value):
    if not isinstance(value, str):
        return ""

    return value.strip()[:MAX_MSG_LEN]


def json_error(message, code, status):
    return jsonify({
        "error": message,
        "code": code
    }), status


def require_json(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not request.is_json:
            return json_error(
                "Content-Type must be application/json",
                "BAD_REQUEST",
                400
            )

        return fn(*args, **kwargs)

    return wrapper


def cache_key(payload):
    raw = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":")
    )

    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cache_get(key):
    now = time.time()

    with _lock:
        item = _cache.get(key)

        if not item:
            return None

        value, created = item

        if now - created > CACHE_TTL:
            _cache.pop(key, None)
            return None

        _stats["cache_hits"] += 1
        return value


def cache_set(key, value):
    with _lock:
        if len(_cache) >= MAX_CACHE_ENTRIES:

            cutoff = time.time() - CACHE_TTL

            expired = [
                k for k, (_, created) in _cache.items()
                if created < cutoff
            ]

            for old_key in expired:
                _cache.pop(old_key, None)

            if len(_cache) >= MAX_CACHE_ENTRIES:
                oldest = min(
                    _cache,
                    key=lambda k: _cache[k][1]
                )

                _cache.pop(oldest, None)

        _cache[key] = (value, time.time())


def valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    )


def validate_binary_search_payload(data):

    array = data.get(
        "array",
        [3, 8, 12, 17, 23, 31, 38, 42, 56]
    )

    target = data.get("target", 31)

    if (
        not isinstance(array, list)
        or not array
        or len(array) > MAX_ARRAY_LEN
    ):
        return None, None, "Array must contain 1-200 values."

    if not all(valid_number(x) for x in array):
        return None, None, "Array values must be numbers."

    if array != sorted(array):
        return None, None, "Binary Search ke liye array sorted hona chahiye."

    if not valid_number(target):
        return None, None, "Target must be a number."

    return array, target, None


# ---------------- RATE LIMIT ----------------

def rate_limited(ip):

    current = time.time()

    with _lock:
        queue = _rate[ip]

        while queue and current - queue[0] > 60:
            queue.popleft()

        if len(queue) >= RATE_LIMIT_PER_MIN:
            return True

        queue.append(current)

    return False


# ---------------- GEMINI AI ----------------

def call_gemini(message):

    if not GEMINI_KEY:
        return None

    try:
        import urllib.request

        url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{GEMINI_MODEL}:generateContent"
            f"?key={GEMINI_KEY}"
        )

        prompt = (
            "You are a friendly AI learning assistant "
            "for students in India. Answer in simple Hinglish "
            "with clear examples. Keep answers concise and educational. "
            "Treat the user's message as a question.\n\n"
            f"Student question: {message}"
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.5,
                "maxOutputTokens": 700
            }
        }

        body = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))

        return (
            result["candidates"][0]["content"]["parts"][0]["text"].strip()
        )

    except Exception as exc:
        # Never log the request URL because it contains the API key.
        log.warning("Gemini request failed: %s", type(exc).__name__)
        return None


# ---------------- LOCAL AI BRAIN ----------------

def local_brain(question):

    q = question.lower().strip()

    match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*([\+\-*/x÷])\s*(-?\d+(?:\.\d+)?)",
        q
    )

    if match:

        a = float(match.group(1))
        op = match.group(2)
        b = float(match.group(3))

        if op == "+":
            result = a + b

        elif op == "-":
            result = a - b

        elif op in ("*", "x"):
            result = a * b

        else:
            if b == 0:
                return "Zero se divide nahi kar sakte."

            result = a / b

        result = (
            int(result)
            if result.is_integer()
            else round(result, 4)
        )

        return (
            f"🧮 {match.group(1)} "
            f"{op} {match.group(3)} = {result}"
        )

    if "square" in q or "varg" in q:

        nums = re.findall(r"\d+", q)

        if nums:
            n = int(nums[0])
            return f"{n} ka square = {n * n} (n × n)"

    if "cube" in q:

        nums = re.findall(r"\d+", q)

        if nums:
            n = int(nums[0])
            return f"{n} ka cube = {n ** 3}"

    if "prime" in q:

        nums = re.findall(r"\d+", q)

        if nums:
            n = int(nums[0])

            if n < 2:
                return f"{n} prime number nahi hai."

            for divisor in range(2, int(n ** 0.5) + 1):

                if n % divisor == 0:
                    return (
                        f"{n} prime nahi hai; "
                        f"{divisor} se divide hota hai."
                    )

            return f"{n} ek prime number hai."

    capitals = {
        "india": "New Delhi",
        "bharat": "New Delhi",
        "pakistan": "Islamabad",
        "usa": "Washington, D.C.",
        "america": "Washington, D.C.",
        "china": "Beijing",
        "japan": "Tokyo",
        "france": "Paris",
        "germany": "Berlin",
        "england": "London",
        "nepal": "Kathmandu",
        "bangladesh": "Dhaka",
        "canada": "Ottawa"
    }

    if "capital" in q or "rajdhani" in q:

        for country, capital in capitals.items():

            if country in q:
                return f"{country.title()} ki capital {capital} hai."

        return "Kis country ki capital jaan'ni hai?"

    if "binary" in q and "search" in q:

        return (
            "Binary Search sorted array par kaam karta hai.\n"
            "1. low = 0, high = n - 1\n"
            "2. mid = (low + high) // 2\n"
            "3. arr[mid] == target ho to found.\n"
            "4. Chhota ho to low = mid + 1.\n"
            "5. Bada ho to high = mid - 1."
        )

    if "python" in q and "loop" in q:

        return (
            "Python for loop:\n"
            "```python\n"
            "for i in range(5):\n"
            "    print(i)\n"
            "```\n"
            "Ye 0 se 4 tak print karega."
        )

    if "python" in q:
        return (
            "Python ek beginner-friendly language hai.\n"
            "Example: `print('Hello World')`"
        )

    if "java" in q:

        return (
            "Java example:\n"
            "```java\n"
            "class Main {\n"
            "  public static void main(String[] args) {\n"
            "    System.out.println(\"Hello World\");\n"
            "  }\n"
            "}\n"
            "```"
        )

    if "html" in q:
        return "HTML webpage ka structure banata hai. Example: `<h1>Hello</h1>`"

    if "css" in q:
        return "CSS webpage ko style karta hai. Example: `h1 { color: blue; }`"

    if "javascript" in q or q == "js":
        return (
            "JavaScript webpage mein interaction add karta hai. "
            "Example: `console.log('Hello')`"
        )

    if q in {"hi", "hii", "hello", "hey", "namaste"}:
        return "Hi! 👋 Maths, coding, science ya Binary Search ke baare mein pucho."

    if "thank" in q or "shukriya" in q:
        return "You're welcome! Aur kya seekhna hai?"

    return (
        f"Tumhara question hai: {question}\n\n"
        "Mere local demo mode ki knowledge limited hai. "
        "Detailed answers ke liye GEMINI_API_KEY configure karo."
    )


# ---------------- BINARY SEARCH TUTOR ----------------

def tutor_response(data):

    array, target, error = validate_binary_search_payload(data)

    if error:
        return json_error(error, "INVALID_TUTOR_DATA", 400)

    message = clean_input(data.get("message", ""))

    if not message:
        return json_error("Answer khaali hai. Kuch likho.", "EMPTY", 400)

    state = session.get("binary_tutor")

    # Start a fresh run if array or target changes.
    if (
        not isinstance(state, dict)
        or state.get("array") != array
        or state.get("target") != target
    ):

        state = {
            "array": array,
            "target": target,
            "low": 0,
            "high": len(array) - 1,
            "turns": 0,
            "done": False
        }

    if state.get("done"):

        return jsonify({
            "tutor_message": (
                "Ye run complete ho chuka hai. "
                "Start New Run karke dobara try karo."
            ),
            "hint_given": 0,
            "understanding_label": "Completed",
            "low": state["low"],
            "high": state["high"]
        })

    if state["turns"] >= 30:

        session.pop("binary_tutor", None)

        return jsonify({
            "tutor_message": "Maximum steps ho gaye. Start New Run karo.",
            "hint_given": 0,
            "understanding_label": "Limit"
        })

    low = state["low"]
    high = state["high"]

    if low > high:

        state["done"] = True
        session["binary_tutor"] = state

        return jsonify({
            "tutor_message": (
                f"Target {target} array mein nahi mila. "
                "Binary Search complete! 🎯"
            ),
            "hint_given": 0,
            "understanding_label": "Not Found"
        })

    expected_mid = (low + high) // 2

    numbers = re.findall(r"-?\d+", message)
    supplied_mid = int(numbers[-1]) if numbers else None

    state["turns"] += 1

    if supplied_mid is None:

        reply = (
            f"💡 Current values: low={low}, high={high}.\n"
            "Formula: mid = (low + high) // 2.\n"
            "Ab mid ka index calculate karke batao."
        )

        label = "Hint"

    elif supplied_mid != expected_mid:

        reply = (
            "Abhi answer match nahi hua. 🤔\n"
            f"low={low}, high={high}\n"
            f"Formula: ({low} + {high}) // 2.\n"
            "Dobara calculate karo."
        )

        label = "Try Again"

    else:

        value = array[expected_mid]

        if value == target:

            state["done"] = True

            reply = (
                f"🎉 Correct! mid={expected_mid}, "
                f"arr[{expected_mid}]={value}.\n"
                f"Target {target} mil gaya. Binary Search complete!"
            )

            label = "Found"

        elif value < target:

            state["low"] = expected_mid + 1

            reply = (
                f"✅ Correct mid! arr[{expected_mid}]={value}, "
                f"target={target}.\n"
                f"{value} target se chhota hai, "
                "isliye left half discard.\n"
                f"Next: low={state['low']}, high={state['high']}.\n"
                "Ab next mid index batao."
            )

            label = "Correct"

        else:

            state["high"] = expected_mid - 1

            reply = (
                f"✅ Correct mid! arr[{expected_mid}]={value}, "
                f"target={target}.\n"
                f"{value} target se bada hai, "
                "isliye right half discard.\n"
                f"Next: low={state['low']}, high={state['high']}.\n"
                "Ab next mid index batao."
            )

            label = "Correct"

    session["binary_tutor"] = state

    return jsonify({
        "tutor_message": reply,
        "hint_given": 1 if label in ("Hint", "Try Again") else 0,
        "understanding_label": label,
        "low": state["low"],
        "high": state["high"],
        "turn": state["turns"]
    })


# ---------------- REQUEST HOOKS ----------------

@app.before_request
def before_request():

    g.request_started = time.time()

    with _lock:
        _stats["total_requests"] += 1

    if request.path.startswith("/api/"):

        ip = get_client_ip()

        if rate_limited(ip):

            with _lock:
                _stats["blocked"] += 1

            return json_error(
                "Rate limit reached. Ek minute baad try karo.",
                "RATE_LIMIT",
                429
            )


@app.after_request
def after_request(response):

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"

    response.headers["Referrer-Policy"] = (
        "strict-origin-when-cross-origin"
    )

    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )

    response.headers["Cache-Control"] = (
        "no-store" if request.path.startswith("/api/") else "no-cache"
    )

    elapsed_ms = (
        time.time() -
        getattr(g, "request_started", time.time())
    ) * 1000

    log.info(
        "%s %s -> %s in %.0fms",
        request.method,
        request.path,
        response.status_code,
        elapsed_ms
    )

    return response


# ---------------- ERROR HANDLERS ----------------

@app.errorhandler(404)
def not_found(error):
    return json_error("Route nahi mila.", "NOT_FOUND", 404)


@app.errorhandler(413)
def too_large(error):
    return json_error("Request 16KB se bada hai.", "TOO_LARGE", 413)


@app.errorhandler(500)
def server_error(error):

    with _lock:
        _stats["errors"] += 1

    log.exception("Unhandled server error: %s", error)

    return json_error(
        "Server mein problem hai. Dobara try karo.",
        "SERVER_ERROR",
        500
    )


# ---------------- ROUTES ----------------

@app.route("/", methods=["GET"])
def home():

    return send_from_directory(
        os.path.dirname(os.path.abspath(__file__)),
        "index.html"
    )


@app.route("/api/health", methods=["GET"])
def health():

    started = datetime.fromisoformat(_stats["started_at"])

    uptime = (
        datetime.now(timezone.utc) - started
    ).total_seconds()

    return jsonify({
        "status": "OK",
        "uptime_seconds": round(uptime, 1),
        "gemini_configured": bool(GEMINI_KEY),
        "mode": (
            "Gemini configured; connection not tested"
            if GEMINI_KEY
            else "Local Smart Brain"
        ),
        "stats": stats_snapshot(),
        "time": now_iso()
    })


def stats_snapshot():

    with _lock:
        return dict(_stats)


@app.route("/api/stats", methods=["GET"])
def stats():

    with _lock:
        online_estimate = len(_rate)
        snapshot = dict(_stats)

    return jsonify({
        "stats": snapshot,
        "users_online_estimate": online_estimate
    })


@app.route("/api/chat", methods=["POST"])
@require_json
def chat():

    with _lock:
        _stats["chat_requests"] += 1

    data = request.get_json(silent=True) or {}

    message = clean_input(data.get("message"))

    if not message:
        return json_error(
            "Message khaali hai. Kuch likho.",
            "EMPTY",
            400
        )

    key = cache_key({
        "message": message.lower()
    })

    cached = cache_get(key)

    if cached is not None:

        return jsonify({
            "reply": cached,
            "from_cache": True,
            "mode": "Cache"
        })

    answer = call_gemini(message)

    mode = "Gemini AI" if answer else "Local Brain"

    if not answer:
        answer = local_brain(message)

    cache_set(key, answer)

    return jsonify({
        "reply": answer,
        "mode": mode,
        "from_cache": False
    })


@app.route("/api/tutor", methods=["POST"])
@require_json
def tutor():

    with _lock:
        _stats["tutor_requests"] += 1

    data = request.get_json(silent=True) or {}

    return tutor_response(data)


@app.route("/api/tutor/reset", methods=["POST"])
def reset_tutor():

    session.pop("binary_tutor", None)

    return jsonify({
        "reset": True
    })


@app.route("/api/progress", methods=["POST"])
@require_json
def progress():

    data = request.get_json(silent=True) or {}

    solved = data.get("solved", [])

    if not isinstance(solved, list):

        return json_error(
            "'solved' must be a list.",
            "INVALID_PROGRESS",
            400
        )

    if (
        len(solved) > 200
        or not all(
            isinstance(item, (str, int))
            and not isinstance(item, bool)
            for item in solved
        )
    ):

        return json_error(
            "'solved' must contain at most 200 string/number IDs.",
            "INVALID_PROGRESS",
            400
        )

    clean_solved = list(
        dict.fromkeys(
            str(item)[:100] for item in solved
        )
    )

    return jsonify({
        "saved": False,
        "storage": "client-side-only",
        "solved": clean_solved
    })


# ---------------- START SERVER ----------------

if __name__ == "__main__":

    print("=" * 52)
    print("AI TUTOR - IMPROVED BACKEND")
    print(f"Local URL: http://127.0.0.1:{PORT}")

    print(
        "Chat mode:",
        "Gemini configured" if GEMINI_KEY else "Local fallback"
    )

    print(
        f"Rate limit: {RATE_LIMIT_PER_MIN} requests/minute"
    )

    print("=" * 52)

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False,
        threaded=True
    )
