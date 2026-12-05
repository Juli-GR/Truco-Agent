---
title: TrucoBot
emoji: 🃏
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# TrucoBot

Play hands of truco con envido (1 vs 1, no flor) against an MCCFR bot.

The front matter above configures the Hugging Face Space; `deploy.py` uploads this folder and the
`truco` package to it. The Space needs these settings:

- Variable `POLICY_REPO`: the model repo with the exported table (`experiments/export_policy.py`).
- Variable `LOG_REPO` (optional): a dataset repo where the played hands are uploaded.
- Secret `HF_TOKEN`: a token that can read `POLICY_REPO` and write `LOG_REPO`, if they are private.

Locally: `python web/app.py --policy results/exports/<name>`.
