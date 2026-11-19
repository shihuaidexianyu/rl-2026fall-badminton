"""Send a short Chinese status message through Server酱 (ServerChan).

The SendKey is read from ``$SERVERCHAN_SENDKEY`` and never printed or logged.  Supports both key styles:
Server酱³ ``sctp<uid>t...`` -> https://<uid>.push.ft07.com/send/<key>.send, and Turbo ``SCT...`` ->
https://sctapi.ftqq.com/<key>.send.

    python scripts/skill/notify.py --title "M2 训练进度" --desp "正文（Markdown）"
    echo "正文" | python scripts/skill/notify.py --title "M2 训练进度"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request


def endpoint(key: str) -> str:
    m = re.match(r"^sctp(\d+)t", key)
    if m:
        return f"https://{m.group(1)}.push.ft07.com/send/{key}.send"
    return f"https://sctapi.ftqq.com/{key}.send"


def send(title: str, desp: str, timeout: float = 15.0) -> bool:
    key = os.environ.get("SERVERCHAN_SENDKEY", "").strip()
    if not key:
        print("[notify] SERVERCHAN_SENDKEY is not set; message not sent", file=sys.stderr)
        return False
    body = json.dumps({"title": title[:32], "desp": desp}).encode()
    req = urllib.request.Request(endpoint(key), data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            reply = json.loads(resp.read().decode() or "{}")
    except Exception as exc:  # network errors must never break a training/eval chain
        print(f"[notify] send failed: {type(exc).__name__}", file=sys.stderr)
        return False
    ok = reply.get("code") == 0
    print(f"[notify] {'sent' if ok else 'rejected'} (code={reply.get('code')}, message={reply.get('message')})")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--title", required=True)
    p.add_argument("--desp", default=None, help="Markdown body; read from stdin when omitted")
    a = p.parse_args()
    desp = a.desp if a.desp is not None else sys.stdin.read()
    sys.exit(0 if send(a.title, desp) else 1)


if __name__ == "__main__":
    main()
