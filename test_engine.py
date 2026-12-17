"""Offline tests for the audit engine. No network, no accounts, no keys.

Run: python3 test_engine.py
"""

from audit_engine import audit, parse_input

HEALTHY = ("init_loss=2.2802 final_loss=0.0077 train_acc=1.0 val_acc=1.0 "
           "sb_loss=0.0026 shuf_acc=0.0925 dead_frac=0.0 grad_norm=0.0892 overlap=0.0")

passed = 0


def check(name, cond):
    global passed
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    assert cond, name
    passed += 1


def main():
    r = audit(parse_input(HEALTHY))
    check("healthy: no anomaly", r["verdict"].startswith("No anomaly"))
    check("healthy: all checks pass", all(v[0] == "PASS" for v in r["checks"].values()))

    changed = HEALTHY.replace("val_acc=1.0", "val_acc=0.075")
    r2 = audit(parse_input(changed))
    check("one number changed: C4a FAIL", r2["checks"]["C4a"][0] == "FAIL")
    check("one number changed: anomaly verdict", r2["verdict"].startswith("Anomaly"))

    r3 = audit(parse_input("init_loss=2.28 final_loss=0.01"))
    check("missing numbers: not enough data", r3["verdict"] == "Not enough data to judge")

    r4 = audit(parse_input("label shuffle"))
    check("demo label shuffle: C4a FAIL", r4["checks"]["C4a"][0] == "FAIL")

    r5 = audit(parse_input("healthy"))
    check("demo healthy: no anomaly", r5["verdict"].startswith("No anomaly"))

    r6 = audit(parse_input("dead relu"))
    check("demo dead relu: C5 FAIL", r6["checks"]["C5"][0] == "FAIL")

    r7 = audit(parse_input("leaked split"))
    check("demo leaked split: C6 FAIL", r7["checks"]["C6"][0] == "FAIL")

    r8 = audit(parse_input("garbage with no numbers"))
    check("garbage input: not enough data", r8["verdict"] == "Not enough data to judge")

    print(f"\n{passed}/{passed} passed")


if __name__ == "__main__":
    main()
