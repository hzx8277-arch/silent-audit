"""Silent Training Failure Audit - Agentverse Hosted single-file version v2.
Paste this whole file into the hosted agent Build tab (agent.py), then Run.
Hosted rule: the platform pre-creates `agent`. Do not create Agent().
Do not call agent.run(). No seed, no .env, no API key. Deterministic engine, no LLM.
"""

from __future__ import annotations

import math
import re

NUM_CLASSES = 10
CHANCE = math.log(NUM_CLASSES)          # ln(10) = 2.302585...
CHANCE_ACC = 1 / NUM_CLASSES            # 0.10

NAMES = {
    "C1": "C1 Initial loss",
    "C2": "C2 Chance level",
    "C3": "C3 Single-batch overfit",
    "C4a": "C4a Train/validation divergence",
    "C4b": "C4b Shuffled-label probe",
    "C5": "C5 Dead neurons / gradients",
    "C6": "C6 Split overlap",
}

FIX = {
    "C1": "Check the loss function and label wiring. Initial loss should sit near ln(number of classes).",
    "C2": "Loss is stuck at chance. The model learned no input-label relation. Check the data pipeline and label mapping.",
    "C3": "It cannot overfit one batch. Check the data pipeline and gradients first.",
    "C4a": "Check that labels match inputs and the split is clean.",
    "C4b": "Validation contains training samples. Re-split, then retest with the correct probe: merge first, shuffle once.",
    "C5": "High dead fraction: check learning rate and initialization. NaN or oversized gradients: check whether the learning rate is too large.",
    "C6": "Validation contains training samples. Re-split.",
}

# Demo scenarios, identical numbers to the web page DEMOS.
DEMOS = {
    "healthy":   dict(num_classes=10, init_loss=2.2802, final_loss=0.0077, train_acc=1.0,   val_acc=1.0,    sb_loss=0.0026, shuf_acc=0.0925, dead_frac=0.0,   grad_norm=0.0892,  overlap=0.0),
    "shuffled":  dict(num_classes=10, init_loss=2.3307, final_loss=1.6246, train_acc=0.384, val_acc=0.075,  sb_loss=0.0050, shuf_acc=None,   dead_frac=0.0,   grad_norm=2.87,    overlap=0.0),
    "dead":      dict(num_classes=10, init_loss=2.3026, final_loss=1.887,  train_acc=0.303, val_acc=0.25,   sb_loss=1.7909, shuf_acc=None,   dead_frac=0.859, grad_norm=0.23,    overlap=0.0),
    "leaked":    dict(num_classes=10, init_loss=2.2802, final_loss=0.0077, train_acc=1.0,   val_acc=1.0,    sb_loss=0.0026, shuf_acc=0.2525, dead_frac=0.0,   grad_norm=0.0892,  overlap=0.5),
    "diverged":  dict(num_classes=10, init_loss=2.2802, final_loss=12.952, train_acc=0.338, val_acc=0.3925, sb_loss=0.243,  shuf_acc=None,   dead_frac=0.0,   grad_norm=2.38e17, overlap=0.0),
}

DEMO_ALIASES = {
    "healthy": "healthy",
    "shuffled": "shuffled", "shuffled labels": "shuffled", "label shuffle": "shuffled",
    "label shuffled": "shuffled", "shuffle": "shuffled",
    "dead": "dead", "dead relu": "dead",
    "leaked": "leaked", "leaked split": "leaked", "leak": "leaked", "leakage": "leaked",
    "diverged": "diverged", "diverged (large lr)": "diverged", "large lr": "diverged",
    "divergence": "diverged",
}

REQUIRED = ["num_classes", "init_loss", "final_loss", "train_acc", "val_acc"]
REQUIRED_LABELS = {
    "num_classes": "number of classes",
    "init_loss": "initial loss",
    "final_loss": "final loss",
    "train_acc": "train accuracy",
    "val_acc": "validation accuracy",
}

# key=value aliases a user might type in chat
ALIASES = {
    "num_classes": ["num_classes", "numclasses", "classes", "n_classes", "num classes", "number of classes"],
    "init_loss": ["init_loss", "initloss", "initial_loss", "initial loss", "init loss", "start loss"],
    "final_loss": ["final_loss", "finalloss", "final loss", "end loss"],
    "train_acc": ["train_acc", "trainacc", "train_accuracy", "train accuracy", "training accuracy"],
    "val_acc": ["val_acc", "valacc", "val_accuracy", "validation_accuracy", "val accuracy", "validation accuracy"],
    "sb_loss": ["sb_loss", "sbloss", "single_batch_loss", "single-batch loss", "single batch loss", "overfit loss"],
    "shuf_acc": ["shuf_acc", "shufacc", "shuffled_acc", "shuffled accuracy", "shuffled-label probe", "probe accuracy"],
    "dead_frac": ["dead_frac", "deadfrac", "dead_fraction", "dead fraction", "dead neuron fraction", "dead neurons"],
    "grad_norm": ["grad_norm", "gradnorm", "gradient_norm", "grad norm", "gradient norm", "median gradient norm"],
    "overlap": ["overlap", "overlap_rate", "overlap rate"],
}
_ALIAS_TO_FIELD = {a: f for f, names in ALIASES.items() for a in names}
# longest alias first so "validation accuracy" wins over shorter matches
_ALIAS_RE = re.compile(
    r"(?P<key>" + "|".join(re.escape(a) for a in sorted(_ALIAS_TO_FIELD, key=len, reverse=True)) +
    r")\s*[:=]?\s*(?P<val>nan|inf|-inf|[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?%?)",
    re.IGNORECASE,
)
_BARE_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?", re.IGNORECASE)


def _to_float(raw: str):
    raw = raw.strip().lower()
    if raw.endswith("%"):
        return float(raw[:-1]) / 100.0
    return float(raw)  # handles nan / inf


def parse_input(text: str) -> dict:
    """Parse chat text into audit inputs.

    Accepts: a demo scenario name ("label shuffle"), key=value pairs
    ("init_loss=2.28 final_loss=0.01 ..."), or a bare list of numbers in
    page order: classes, init_loss, final_loss, train_acc, val_acc,
    sb_loss, shuf_acc, dead_frac, grad_norm, overlap.
    Returns dict with fields (None when missing) plus '_demo' name or None.
    """
    clean = (text or "").strip()
    low = clean.lower()

    for alias in sorted(DEMO_ALIASES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", low):
            out = dict(DEMOS[DEMO_ALIASES[alias]])
            out["_demo"] = DEMO_ALIASES[alias]
            return out

    out = {f: None for f in list(REQUIRED) + ["sb_loss", "shuf_acc", "dead_frac", "grad_norm", "overlap"]}
    out["_demo"] = None

    found = False
    for m in _ALIAS_RE.finditer(low):
        field = _ALIAS_TO_FIELD[m.group("key").lower()]
        try:
            out[field] = _to_float(m.group("val"))
            found = True
        except ValueError:
            pass
    if found:
        if out["num_classes"] is None:
            out["num_classes"] = NUM_CLASSES  # page fixes classes at 10
        return out

    nums = _BARE_NUM_RE.findall(clean)
    order = ["num_classes", "init_loss", "final_loss", "train_acc", "val_acc",
             "sb_loss", "shuf_acc", "dead_frac", "grad_norm", "overlap"]
    if len(nums) >= 4:  # at least the 4 measured required numbers
        vals = [float(n) for n in nums[:10]]
        if len(vals) == 4:
            vals = [NUM_CLASSES] + vals
        for field, v in zip(order, vals):
            out[field] = v
    return out


def run_battery(inp: dict) -> dict:
    """Run the 6 checks / 7 sub-checks. Same thresholds as the web page."""
    chance, chance_acc = CHANCE, CHANCE_ACC
    out = {}

    v = inp.get("init_loss")
    if v is None:
        out["C1"] = ("UNVERIFIED", "Missing initial loss")
    else:
        rel = abs(v - chance) / chance
        out["C1"] = ("FAIL" if rel > 0.20 else "PASS",
                     f"Initial loss {v:.4f}, chance level ln(10)={chance:.4f}, deviation {rel:.3f} (threshold 0.20)")

    v = inp.get("final_loss")
    if v is None:
        out["C2"] = ("UNVERIFIED", "Missing final loss")
    else:
        out["C2"] = ("FAIL" if v >= 0.90 * chance else "PASS",
                     f"Final loss {v:.4f}, chance level {chance:.4f}, ratio {v / chance:.3f} (threshold 0.90)")

    v = inp.get("sb_loss")
    if v is None:
        out["C3"] = ("UNVERIFIED", "Missing single-batch final loss")
    else:
        out["C3"] = ("FAIL" if v > 0.10 else "PASS",
                     f"Single-batch final loss {v:.4f} (threshold 0.10)")

    ta, va = inp.get("train_acc"), inp.get("val_acc")
    if ta is None or va is None:
        out["C4a"] = ("UNVERIFIED", "Missing train/validation accuracy")
    else:
        gap = ta - va
        fail = gap >= 0.30 and va <= chance_acc + 0.10
        out["C4a"] = ("FAIL" if fail else "PASS",
                      f"Train {ta:.4f}, validation {va:.4f}, gap {gap:.3f} "
                      f"(threshold: gap >= 0.30 and validation <= {chance_acc + 0.10:.2f})")

    v = inp.get("shuf_acc")
    if v is None:
        out["C4b"] = ("UNVERIFIED", "Missing shuffled-label probe accuracy (optional)")
    else:
        line = chance_acc + 0.10
        out["C4b"] = ("FAIL" if v >= line else "PASS",
                      f"Shuffled validation {v:.4f}, chance accuracy {chance_acc:.2f}, threshold {line:.2f}")

    dead, grad = inp.get("dead_frac"), inp.get("grad_norm")
    grad_bad = grad is not None and (not math.isfinite(grad) or grad > 1e3)
    f5 = (dead is not None and dead > 0.40) or grad_bad
    parts = []
    if dead is not None:
        parts.append(f"Dead fraction {dead:.3f}" + (" (above threshold 0.40)" if dead > 0.40 else " (threshold 0.40)"))
    else:
        parts.append("Dead fraction not provided")
    if grad is not None:
        if not math.isfinite(grad):
            parts.append(f"Median gradient norm {grad} (not finite: fail)")
        elif grad > 1e3:
            parts.append(f"Median gradient norm {grad:.2e} (above 1e3 cap: diverged)")
        else:
            parts.append(f"Median gradient norm {grad:.2e} (cap 1e3)")
    else:
        parts.append("Median gradient norm not provided")
    parts.append("C5 rests mainly on the dead fraction. Gradient norm alone is not evidence of dead ReLU.")
    if f5:
        out["C5"] = ("FAIL", "; ".join(parts))
    elif dead is None:
        out["C5"] = ("UNVERIFIED", "; ".join(parts))
    else:
        out["C5"] = ("PASS", "; ".join(parts))

    v = inp.get("overlap")
    if v is None:
        out["C6"] = ("UNVERIFIED", "Missing overlap rate or sample lists")
    else:
        out["C6"] = ("FAIL" if v > 0.01 else "PASS",
                     f"Overlap rate {v:.4f} (threshold 0.01)")

    return out


def audit(inp: dict) -> dict:
    """Full audit: verdict + checks. Mirrors the web page render logic."""
    missing = [REQUIRED_LABELS[f] for f in REQUIRED if inp.get(f) is None]
    keys = ["C1", "C2", "C3", "C4a", "C4b", "C5", "C6"]

    if inp.get("num_classes") is not None and inp["num_classes"] != NUM_CLASSES:
        checks = {k: ("UNVERIFIED",
                      f"Out of scope: classes {inp['num_classes']:g}. This tool supports 10 classes only")
                  for k in keys}
        return {"verdict": "Not enough data to judge", "missing": missing, "checks": checks,
                "note": f"Out of scope: classes {inp['num_classes']:g}. This tool supports balanced "
                        "10-class classification with no label smoothing."}
    if inp.get("num_classes") is None:
        checks = {k: ("UNVERIFIED", "Missing number of classes. Chance level cannot be computed")
                  for k in keys}
        return {"verdict": "Not enough data to judge", "missing": missing, "checks": checks, "note": ""}

    checks = run_battery(inp)
    if missing:
        return {"verdict": "Not enough data to judge", "missing": missing, "checks": checks, "note": ""}
    fails = [k for k in keys if checks[k][0] == "FAIL"]
    passes = [k for k in keys if checks[k][0] == "PASS"]
    if fails:
        return {"verdict": "Anomaly found. Investigate.", "missing": [], "checks": checks,
                "note": "Failed: " + ", ".join(NAMES[k] for k in fails) + "."}
    return {"verdict": f"No anomaly in tested checks ({len(passes)}/7)", "missing": [],
            "checks": checks,
            "note": f"{len(passes)}/7 tested checks passed. Untested checks do not change the verdict."}


def format_report(inp: dict, result: dict) -> str:
    lines = [f"**Verdict: {result['verdict']}**"]
    if result.get("note"):
        lines.append(result["note"])
    if result["missing"]:
        lines.append("Missing required: " + ", ".join(result["missing"]) + ".")
    lines.append("")
    lines.append("| Check | Result | Measured vs threshold |")
    lines.append("|---|---|---|")
    for k in ["C1", "C2", "C3", "C4a", "C4b", "C5", "C6"]:
        status, detail = result["checks"][k]
        lines.append(f"| {NAMES[k]} | {status} | {detail} |")
        if status == "FAIL":
            lines.append(f"| | | Fix: {FIX[k]} |")
    lines.append("")
    lines.append(f"Backend: chance level = ln(10) = {CHANCE:.4f}; chance accuracy = 0.1000. "
                 "Scope: balanced 10-class classification, no label smoothing. "
                 "Missing optional numbers stay UNVERIFIED. Nothing is invented.")
    return "\n".join(lines)


HELP_TEXT = (
    "I audit training runs for silent failures. Paste 10 numbers from your run. "
    "5 required. 5 optional.\n\n"
    "Example: `init_loss=2.28 final_loss=0.01 train_acc=1.0 val_acc=0.91 "
    "sb_loss=0.003 dead_frac=0.05 grad_norm=0.09 overlap=0`\n\n"
    "Or try a demo scenario: `healthy`, `label shuffle`, `dead relu`, "
    "`leaked split`, `large lr`.\n\n"
    "Scope: balanced 10-class classification, no label smoothing. "
    "Missing optional numbers are marked UNVERIFIED. I do not invent numbers."
)

# ---- Agentverse Hosted entry (single file, no seed / no .env / no mailbox) ----
import asyncio
from datetime import datetime, timezone
from uuid import uuid4

from uagents import Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    TextContent,
    chat_protocol_spec,
)

# `agent` is pre-created by Agentverse in the hosted editor.
chat_proto = Protocol(spec=chat_protocol_spec)


@chat_proto.on_message(ChatMessage)
async def on_chat_message(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(
        sender,
        ChatAcknowledgement(
            timestamp=datetime.now(timezone.utc),
            acknowledged_msg_id=msg.msg_id,
        ),
    )
    user_text = "\n".join(
        item.text.strip()
        for item in msg.content
        if getattr(item, "type", "") == "text" and getattr(item, "text", "").strip()
    )
    if not user_text:
        return
    try:
        inp = parse_input(user_text)
        has_numbers = any(
            inp.get(f) is not None
            for f in ("init_loss", "final_loss", "train_acc", "val_acc")
        )
        if not has_numbers and not inp.get("_demo"):
            reply = HELP_TEXT
        else:
            reply = format_report(inp, audit(inp))
            if inp.get("_demo"):
                reply = f"Demo scenario: **{inp['_demo']}** (sample numbers).\n\n" + reply
    except Exception as exc:  # never hang, never crash the chat
        reply = f"Could not complete that audit ({type(exc).__name__}). Send `help` for the input format."
    await ctx.send(
        sender,
        ChatMessage(
            timestamp=datetime.now(timezone.utc),
            msg_id=uuid4(),
            content=[TextContent(type="text", text=reply)],
        ),
    )


@chat_proto.on_message(ChatAcknowledgement)
async def on_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    ctx.logger.debug("Ack for %s", msg.acknowledged_msg_id)


agent.include(chat_proto, publish_manifest=True)
