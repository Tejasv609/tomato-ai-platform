"""Seed demo data: a support-reply prompt (v1/v2) + golden dataset, so the
eval runner and dashboard have something real to show on first boot.

Run: python -m app.seed_demo
"""
from . import prompts as prompt_mod
from . import store


def main():
    store.init_db()
    prompt_mod.create_or_version(
        "support-reply",
        "You are Tomato support. Answer the customer query: {{input}}")
    prompt_mod.create_or_version(
        "support-reply",
        "You are Tomato support. Answer briefly and mention the refund "
        "window when relevant. Query: {{input}}")
    prompt_mod.save_dataset("support-golden", [
        {"input": "How long do I have to return earbuds?",
         "expected_contains": ["Answer"]},
        {"input": "Where is my order?",
         "expected_contains": ["Answer"]},
        {"input": "Can I change my delivery address?",
         "expected_contains": ["Answer"]},
    ])
    print("seeded prompt 'support-reply' (v1, v2) and dataset 'support-golden'")


if __name__ == "__main__":
    main()
