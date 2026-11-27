from __future__ import annotations

import argparse
from pathlib import Path

from flask import Flask, request, redirect, send_file, abort

ROOT = Path(__file__).resolve().parents[1]


def create_app(dataset_dir: Path) -> Flask:
    ds = Path(dataset_dir)
    img_dir = ds / "images"
    lbl_dir = ds / "labels"
    ov_dir = ds / "overlays"
    app = Flask(__name__)

    def scan():
        items = []
        for ov in sorted(ov_dir.glob("*.jpg")):
            name = ov.stem
            lbl = lbl_dir / f"{name}.txt"
            n = 0
            if lbl.exists():
                txt = lbl.read_text(encoding="utf-8").strip()
                n = len([ln for ln in txt.splitlines() if ln.strip()])
            items.append((name, n))
        return items

    @app.route("/")
    def index():
        q = request.args.get("q", "pos")
        try:
            page = int(request.args.get("page", 1))
        except ValueError:
            page = 1
        per = 60
        allit = scan()
        npos = sum(1 for _, n in allit if n > 0)
        nbg = len(allit) - npos
        if q == "pos":
            items = [it for it in allit if it[1] > 0]
        elif q == "bg":
            items = [it for it in allit if it[1] == 0]
        else:
            items = allit
        total = len(items)
        pages = max(1, (total + per - 1) // per)
        page = max(1, min(page, pages))
        chunk = items[(page - 1) * per: page * per]

        cells = ""
        for name, n in chunk:
            badge = (f"<span style='color:#7CFC00'>n={n}</span>" if n > 0
                     else "<span style='color:#888'>bg</span>")
            cells += (
                "<div class='cell'>"
                f"<label><input type='checkbox' name='sel' value='{name}'>"
                f"<img src='/img/{name}' loading='lazy'></label>"
                f"<div class='cap'>{name} {badge}</div></div>"
            )

        nav = ""
        for p in range(1, pages + 1):
            if abs(p - page) <= 3 or p in (1, pages):
                cls = "cur" if p == page else ""
                nav += f"<a class='{cls}' href='/?q={q}&page={p}'>{p}</a> "

        def fcls(v):
            return "cur" if q == v else ""

        return f"""<!doctype html><html><head><meta charset=utf-8>
<title>pseudo-label review</title>
<style>
body{{background:#111;color:#ddd;font-family:system-ui;margin:0;padding:12px}}
.bar{{position:sticky;top:0;background:#111;padding:10px 0;z-index:10;border-bottom:1px solid #333}}
a{{color:#6cf;text-decoration:none;margin:0 3px}} a.cur{{color:#fff;font-weight:bold}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:8px;margin-top:12px}}
.cell{{background:#1c1c1c;border:1px solid #333;border-radius:6px;overflow:hidden}}
.cell img{{width:100%;display:block;cursor:pointer}}
.cap{{font-size:11px;padding:4px;word-break:break-all}}
.btn{{background:#c33;color:#fff;border:0;padding:8px 14px;border-radius:6px;cursor:pointer}}
</style></head><body>
<form method=post action=/delete>
<div class=bar>
  <b>Pseudo-label Review</b> &nbsp;
  <span>total {len(allit)} / muddy {npos} / bg {nbg}</span> &nbsp;|&nbsp;
  filter:
  <a class='{fcls("pos")}' href='/?q=pos'>muddy({npos})</a>
  <a class='{fcls("bg")}' href='/?q=bg'>bg({nbg})</a>
  <a class='{fcls("all")}' href='/?q=all'>all</a> &nbsp;|&nbsp;
  <label><input type=checkbox onclick="document.querySelectorAll('[name=sel]').forEach(c=>c.checked=this.checked)"> select all</label>
  &nbsp; <button class=btn onclick="return confirm('Delete selected (image+label+overlay)?')">Delete selected</button>
  &nbsp;|&nbsp; page: {nav}
  <input type=hidden name=q value='{q}'><input type=hidden name=page value='{page}'>
</div>
<div class=grid>{cells}</div>
</form></body></html>"""

    @app.route("/img/<name>")
    def img(name):
        p = ov_dir / f"{name}.jpg"
        if not p.exists():
            abort(404)
        return send_file(str(p))

    @app.route("/delete", methods=["POST"])
    def delete():
        sel = request.form.getlist("sel")
        q = request.form.get("q", "pos")
        page = request.form.get("page", "1")
        for name in sel:
            for d, ext in ((img_dir, ".jpg"), (lbl_dir, ".txt"), (ov_dir, ".jpg")):
                f = d / f"{name}{ext}"
                if f.exists():
                    try:
                        f.unlink()
                    except Exception:
                        pass
        return redirect(f"/?q={q}&page={page}")

    return app


def main() -> int:
    ap = argparse.ArgumentParser(description="Flask review UI for pseudo-label dataset.")
    ap.add_argument("--dataset", default="datasets/hakpa_sam3_pseudo")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    app = create_app(ROOT / args.dataset)
    print(f"open http://127.0.0.1:{args.port}/  (dataset={args.dataset})", flush=True)
    app.run(host="127.0.0.1", port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
