"""05_demo.py —— 交互式纠错演示（默认 Flask，本地可直接打开）。

    python scripts/05_demo.py
    python scripts/05_demo.py --run-name main --port 7860
    python scripts/05_demo.py --backend gradio    # 可选：Gradio 版（部分环境启动受限）

Flask 后端只依赖 spellcheck.predictor.SpellCorrector，前端在 web/index.html，
改界面不需要动 Python 代码。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from spellcheck.config import CKPT_DIR, WEB_DIR  # noqa: E402
from spellcheck.predictor import SpellCorrector  # noqa: E402
from spellcheck.utils import get_logger  # noqa: E402

log = get_logger()


def pick_ckpt(run_name: str | None) -> Path:
    if run_name:
        p = CKPT_DIR / f"{run_name}.pt"
        if not p.exists():
            raise FileNotFoundError(f"找不到 {p}")
        return p
    # 正式模型 main_v4_py_v3.pt（SIGHAN15 句级 0.553）；
    # ChineseBERT 对照版 main_cb_v4.pt 句级仅 0.185，需显式 --run-name 指定
    for name in ["main_v4_py_v3.pt", "main_v3c.pt", "main_v2.pt", "main.pt", "tiny_main.pt", "quick_E1_enhanced.pt"]:
        p = CKPT_DIR / name
        if p.exists():
            return p
    files = sorted(CKPT_DIR.glob("*.pt"), key=lambda x: -x.stat().st_mtime)
    if not files:
        raise FileNotFoundError("没有任何 checkpoint，请先运行 scripts/02_train.py")
    return files[0]


def run_flask(engine: SpellCorrector, ck: Path, port: int):
    from flask import Flask, jsonify, request, send_from_directory
    app = Flask(__name__, static_folder=None)

    @app.route("/")
    def index():
        return send_from_directory(str(WEB_DIR), "index.html")

    @app.route("/api/info")
    def info():
        return jsonify({"checkpoint": ck.name, "encoder": engine.mcfg.encoder,
                        "threshold": engine.threshold})

    @app.route("/api/correct", methods=["POST"])
    def correct():
        try:
            text = (request.get_json(force=True) or {}).get("text", "")
            lines = [t.strip() for t in text.split("\n") if t.strip()]
            if not lines:
                return jsonify({"error": "输入为空"})
            return jsonify({"results": engine.correct_batch(lines[:20])})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    log.info(f"Demo 已启动: http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def run_gradio(engine: SpellCorrector, port: int, share: bool):
    """Gradio 版（可选）。某些离线环境下 launch() 会卡住，此时请用默认的 Flask 后端。"""
    import gradio as gr

    def fn(text: str):
        res = engine.correct_batch([t.strip() for t in text.split("\n") if t.strip()])
        first = res[0]
        pos = {e["pos"] for e in first["errors"]}
        hl = [(c, "纠正" if i in pos else None) for i, c in enumerate(first["corrected"])]
        tbl = [[e["pos"], e["wrong"], e["correct"], e["p_error"]] for e in first["errors"]]
        return hl, tbl

    with gr.Blocks(title="中文拼写纠错") as demo:
        gr.Markdown("# 中文拼写纠错（Soft-Masked BERT）")
        inp = gr.Textbox(label="输入句子", lines=3)
        btn = gr.Button("开始纠错", variant="primary")
        btn.click(fn, inputs=inp, outputs=[gr.HighlightedText(label="结果",
                  color_map={"纠正": "#e74c3c"}),
                  gr.Dataframe(headers=["位置", "原字", "纠正", "概率"], label="修改明细")])
    demo.launch(server_name="127.0.0.1", server_port=port, share=share)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="仅 Gradio 后端有效")
    ap.add_argument("--threshold", type=float, default=None,
                    help="不指定则使用 checkpoint 中调优过的阈值")
    ap.add_argument("--backend", choices=["flask", "gradio"], default="flask")
    a = ap.parse_args()

    ck = pick_ckpt(a.run_name)
    log.info(f"加载模型 {ck.name}")
    engine = SpellCorrector(ck, device=a.device, threshold=a.threshold, use_rerank=True)
    if a.backend == "gradio":
        run_gradio(engine, a.port, a.share)
    else:
        run_flask(engine, ck, a.port)


if __name__ == "__main__":
    main()
