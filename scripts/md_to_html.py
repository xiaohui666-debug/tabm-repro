"""把 docs/report.md 转成可插入 Word 的 HTML 片段。

只做格式转换，不改任何文字与数字；图片路径改成绝对路径并限定宽度，
表格加细边框，代码块转为等宽小字段落，避免在 Word 里出现黑底或超宽行。
"""

import re
from pathlib import Path

import markdown

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "docs" / "report.md"
OUT = REPO / "build" / "report_body.html"

CSS = """
<style>
  body { font-family: "宋体", "Times New Roman", serif; font-size: 10.5pt; }
  h1 { font-family: "黑体"; font-size: 16pt; text-align: center; margin: 12pt 0; }
  h2 { font-family: "黑体"; font-size: 14pt; margin: 14pt 0 8pt; }
  h3 { font-family: "黑体"; font-size: 12pt; margin: 10pt 0 6pt; }
  p { line-height: 1.6; text-indent: 2em; margin: 4pt 0; }
  table { border-collapse: collapse; width: 100%; font-size: 9.5pt; }
  th, td { border: 1px solid #666666; padding: 3pt 4pt; text-indent: 0; }
  th { background-color: #F2F2F2; font-weight: bold; text-align: center; }
  img { display: block; margin: 6pt auto; }
  .caption { text-align: center; text-indent: 0; font-size: 9.5pt; margin: 2pt 0 10pt; }
  .code { font-family: "Consolas", monospace; font-size: 8.5pt; text-indent: 0;
          margin: 2pt 0; line-height: 1.25; }
</style>
"""

IMG_W = 470  # 正文宽度约 16cm，留出边距


def convert(md_text: str) -> str:
    # 去掉内部状态说明（引用块）与首个一级标题（题目由封面承担）
    lines = [ln for ln in md_text.split("\n") if not ln.startswith(">")]
    body = "\n".join(lines)
    body = re.sub(r"^# .*?\n", "", body, count=1)

    html = markdown.markdown(body, extensions=["tables", "fenced_code", "sane_lists"])
    # 表格边框：引擎只认单元格上的内联 border，
    # <table border=...> 属性会被写成 "solid # 1px"（缺颜色，边框不可见）
    cell = 'style="border:0.75pt solid #000000;padding:3pt 4pt"'
    head = (
        'style="border:0.75pt solid #000000;padding:3pt 4pt;background-color:#F2F2F2"'
    )
    html = html.replace("<td ", f"<td {cell} ").replace("<td>", f"<td {cell}>")
    html = html.replace("<th ", f"<th {head} ").replace("<th>", f"<th {head}>")

    # 图片：相对路（相对 md 文件所在目录，与 GitHub 渲染一致）→ 绝对路，限定宽度
    def fix_img(m: re.Match) -> str:
        alt, src = m.group(1), m.group(2)
        path = (SRC.parent / src).resolve()
        return (
            f'<img src="{path.as_posix()}" alt="{alt}" width="{IMG_W}"/>'
            f'<p class="caption">{alt}</p>'
        )

    html = re.sub(r'<img alt="([^"]*)" src="([^"]*)"\s*/?>', fix_img, html)

    # 代码块：每个 <pre><code> 拆成多行等宽段落，避免 Word 里长行溢出
    def fix_pre(m: re.Match) -> str:
        code = m.group(1)
        code = re.sub(r"<[^>]+>", "", code)
        for a, b in [("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"), ("&quot;", '"')]:
            code = code.replace(a, b)
        rows = "".join(
            f'<p class="code">{ln if ln.strip() else "."}</p>'
            for ln in code.split("\n")
        )
        return rows

    html = re.sub(r"<pre><code[^>]*>(.*?)</code></pre>", fix_pre, html, flags=re.S)

    html = "<h1>TabM 论文复现报告</h1>" + html

    # 图题：以「图 N」开头的段落居中、不加首行缩进
    html = re.sub(r"<p>(图\s*\d)", r'<p class="caption">\1', html)
    html = re.sub(r"<p>(表\s*\d)", r'<p class="caption">\1', html)
    return CSS + html


def main() -> int:
    md_text = SRC.read_text(encoding="utf-8")
    html = convert(md_text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"[ok  ] {OUT.relative_to(REPO)}  {len(html)} 字符")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
