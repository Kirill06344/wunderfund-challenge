"""Перенос README курсовой в DOCX с титульным листом и стилями референса из project.yaml.

Нужны python-docx, markdown-it-py, pyyaml и matplotlib (в runtime-окружение проекта не входят):
    COURSEWORK_HF_TOKEN=hf_... ~/ml_image_captioning/.venv/bin/python docs/coursework/scripts/export_docx.py
Оглавление, номера страниц и PDF — scripts/render_docx.py (LibreOffice), см. README раздел 7.
"""
from __future__ import annotations

import copy
import re
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
import os
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report'
BUILD = Path(tempfile.gettempdir()) / 'connectome-docx'
PROJECT = yaml.safe_load((ROOT / 'project.yaml').read_text(encoding='utf-8'))
AUTHOR = PROJECT['author']
FONT = 'Times New Roman'
TABLE_TITLES = PROJECT.get('table_titles', [])
SOURCE_TITLES = {
    'https://arxiv.org/abs/1705.03233': 'Ntakaris A. et al. Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods // Journal of Forecasting. 2018. Vol. 37, no. 8. P. 852–866.',
    'https://arxiv.org/abs/1808.03668': 'Zhang Z., Zohren S., Roberts S. DeepLOB: Deep Convolutional Neural Networks for Limit Order Books // IEEE Transactions on Signal Processing. 2019. Vol. 67, no. 11. P. 3001–3012.',
    'https://arxiv.org/abs/1011.6402': 'Cont R., Kukanov A., Stoikov S. The Price Impact of Order Book Events // Journal of Financial Econometrics. 2014. Vol. 12, no. 1. P. 47–88.',
    'https://arxiv.org/abs/1406.1078': 'Cho K. et al. Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation // EMNLP. 2014. P. 1724–1734.',
    'https://www.bioinf.jku.at/publications/older/2604.pdf': 'Hochreiter S., Schmidhuber J. Long Short-Term Memory // Neural Computation. 1997. Vol. 9, no. 8. P. 1735–1780.',
    'https://doi.org/10.1162/neco.1990.2.4.490': 'Williams R. J., Peng J. An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories // Neural Computation. 1990. Vol. 2, no. 4. P. 490–501.',
    'https://arxiv.org/abs/2203.05556': 'Gorishniy Y., Rubachev I., Babenko A. On Embeddings for Numerical Features in Tabular Deep Learning // NeurIPS. 2022.',
    'https://arxiv.org/abs/1806.04613': 'Imani E., White M. Improving Regression Performance with Distributional Losses // ICML. 2018.',
    'https://arxiv.org/abs/2403.03950': 'Farebrother J. et al. Stop Regressing: Training Value Functions via Classification for Scalable Deep RL // ICML. 2024.',
    'https://arxiv.org/abs/1711.05101': 'Loshchilov I., Hutter F. Decoupled Weight Decay Regularization // ICLR. 2019.',
    'https://papers.nips.cc/paper/6907': 'Ke G. et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree // NeurIPS. 2017. P. 3146–3154.',
    'https://arxiv.org/abs/1712.05877': 'Jacob B. et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference // CVPR. 2018. P. 2704–2713.',
    'https://arxiv.org/abs/1512.03385': 'He K. et al. Deep Residual Learning for Image Recognition // CVPR. 2016. P. 770–778.',
    'https://arxiv.org/abs/1706.03762': 'Vaswani A. et al. Attention Is All You Need // NeurIPS. 2017. P. 5998–6008.',
    'https://arxiv.org/abs/1910.07467': 'Zhang B., Sennrich R. Root Mean Square Layer Normalization // NeurIPS. 2019.',
    'https://arxiv.org/abs/2002.05202': 'Shazeer N. GLU Variants Improve Transformer. arXiv:2002.05202. 2020.',
    'https://arxiv.org/abs/1708.07120': 'Smith L. N., Topin N. Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates. arXiv:1708.07120. 2017.',
    'https://arxiv.org/abs/1803.05407': 'Izmailov P. et al. Averaging Weights Leads to Wider Optima and Better Generalization // UAI. 2018.',
    'https://huggingface.co/settings/tokens': 'Hugging Face. Токены доступа.',
    'https://drive.google.com/file/d/1V8Lu8oTh0cd3aZB2oRLFZAVBnxjix0bV/view?usp=sharing': 'Баженов К. М. Код курсовой работы: архив репозитория на Google Диске.',
    'https://github.com/Kirill06344/wunderfund-challenge': 'Баженов К. М. Код курсовой работы: репозиторий GitHub.',
    'https://huggingface.co/stewie67/alfa-connectome-coursework': 'Баженов К. М. Обученные модели курсовой работы: закрытый репозиторий Hugging Face.',
    'https://files.wundernn.io/wnn_connectome_starterpack.tar.gz': 'Alfa Connectome. Стартовый набор данных соревнования.',
}


# В git README хранит заглушку, настоящий токен чтения HF попадает только в DOCX/PDF для dl.spbstu.ru.
TOKEN_PLACEHOLDER = '<токен из отчёта на dl.spbstu.ru>'


def readme_text() -> str:
    text = (ROOT / 'README.md').read_text(encoding='utf-8')
    token = os.environ.get('COURSEWORK_HF_TOKEN')
    if not token:
        raise SystemExit('Задайте COURSEWORK_HF_TOKEN: токен чтения HF подставляется в шаг 2 отчёта')
    assert TOKEN_PLACEHOLDER in text, 'в README нет заглушки токена'
    return text.replace(TOKEN_PLACEHOLDER, token)


def element(tag: str, **attrs):
    node = OxmlElement(tag)
    for key, value in attrs.items():
        node.set(qn(key), str(value))
    return node


def font(run, size=14, bold=None):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        run.bold = bold
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn('w:rFonts'))
    if fonts is None:
        fonts = element('w:rFonts')
        rpr.insert(0, fonts)
    for key in ('ascii', 'hAnsi', 'cs', 'eastAsia'):
        fonts.set(qn('w:' + key), FONT)
    language = element('w:lang', **{'w:val': 'ru-RU'})
    rpr.append(language)
    return run


def typography(text):
    """Текст переносится как написан в README; модуль вида |y| склеивается, чтобы не рваться на переносе."""
    return re.sub(r'\|(\w+)\|', '|\u2060\\1\u2060|', text)


def replace_paragraph(p, text, *, size=14, bold=False, alignment=None):
    p.clear()
    font(p.add_run(text), size, bold)
    if alignment is not None:
        p.alignment = alignment


def field(p, instruction, value='1'):
    run = p.add_run()
    run._r.append(element('w:fldChar', **{'w:fldCharType': 'begin'}))
    instr = element('w:instrText', **{'xml:space': 'preserve'})
    instr.text = ' ' + instruction + ' '
    run._r.append(instr)
    run._r.append(element('w:fldChar', **{'w:fldCharType': 'separate'}))
    font(p.add_run(value))
    end = p.add_run()
    end._r.append(element('w:fldChar', **{'w:fldCharType': 'end'}))


def bookmark(p, name, number):
    p._p.insert(0, element('w:bookmarkStart', **{'w:id': number, 'w:name': name}))
    p._p.append(element('w:bookmarkEnd', **{'w:id': number}))


def draw_diagram(path):
    import os
    os.environ.setdefault('MPLCONFIGDIR', str(BUILD / 'mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(8, 4.2))
    nodes = {
        'A': (0, 2, 'Строка рынка\n112 признаков'),
        'B': (1.4, 2, 'Нормализация\nи ограничение'),
        'C': (2.8, 2, 'Режим входа: x,\nприращения или z'),
        'D': (2.8, 1, 'PLE для стакана i0,\nвходной MLP'),
        'E': (1.4, 1, 'Два слоя GRU по 128,\nсостояние между строками'),
        'F': (0, 1, 'Голова: линейная\nили гистограмма'),
        'G': (0, 0, 'Линейная\nкалибровка'),
        'H': (1.4, 0, 'Среднее шести моделей,\nпрогноз t0 и t1')}
    for x, y, label in nodes.values():
        ax.add_patch(FancyBboxPatch((x-.6, y-.27), 1.2, .54, boxstyle='round,pad=.02',
                                   facecolor='#eef2f6', edgecolor='#333333', linewidth=1))
        ax.text(x, y, label, ha='center', va='center', fontsize=10, fontfamily='DejaVu Sans')
    for a, b in [('A','B'),('B','C'),('C','D'),('D','E'),('C','E'),('E','F'),('F','G'),('G','H')]:
        x1,y1,_=nodes[a];x2,y2,_=nodes[b]
        if y1==y2:
            sign=1 if x2>x1 else -1
            x1+=.64*sign;x2-=.64*sign
        elif x1==x2:
            y1-=.3;y2+=.3
        else:
            x1-=.45;y1-=.3;x2+=.3;y2+=.3
        ax.annotate('', (x2,y2), (x1,y1), arrowprops={'arrowstyle':'-|>','color':'#333333','lw':1.2})
    ax.set(xlim=(-.7,3.5), ylim=(-.35,2.35));ax.axis('off')
    fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)


class Exporter:
    def __init__(self):
        OUT.mkdir(exist_ok=True, parents=True)
        BUILD.mkdir(exist_ok=True, parents=True)
        self.doc = Document(Path(os.path.expanduser(PROJECT['template'])))
        body = self.doc._element.body
        # Сохраняем титульные абзацы и разрыв первой секции из референса.
        cover = [copy.deepcopy(x) for x in list(body)[:34]]
        final_section = copy.deepcopy(body.sectPr)
        for child in list(body):
            body.remove(child)
        for child in cover:
            body.append(child)
        body.append(final_section)
        # Удаляем изображения и ссылки чужой работы из пакета.
        for key, rel in list(self.doc.part.rels.items()):
            if any(kind in rel.reltype for kind in ('/image', '/hyperlink', '/comments', '/customXml')):
                del self.doc.part.rels[key]
        p = self.doc.paragraphs
        replace_paragraph(p[17], f"по дисциплине «{PROJECT['discipline']}»", alignment=WD_ALIGN_PARAGRAPH.CENTER)
        replace_paragraph(p[19], PROJECT['title'], size=16,
                          bold=True, alignment=WD_ALIGN_PARAGRAPH.CENTER)
        replace_paragraph(p[24], f"{PROJECT.get('author_verb', 'Выполнил')}\tгр. {PROJECT.get('group') or '________________'}")
        replace_paragraph(p[25], AUTHOR, alignment=WD_ALIGN_PARAGRAPH.RIGHT)
        for index in (26, 27, 28, 29):
            replace_paragraph(p[index], '')
        replace_paragraph(p[31], f"Руководитель\t{PROJECT.get('supervisor') or '________________'}")
        for paragraph in p[:34]:
            paragraph.paragraph_format.first_line_indent = Cm(0)
        for section in self.doc.sections:
            section.header.is_linked_to_previous = False
            for paragraph in section.header.paragraphs:
                paragraph.clear()
            for paragraph in section.first_page_footer.paragraphs:
                paragraph.paragraph_format.first_line_indent = Cm(0)
                for run in paragraph.runs:
                    if '2023' in run.text:
                        run.text = run.text.replace('2023', str(PROJECT['year']))
            for paragraph in section.first_page_header.paragraphs:
                paragraph.paragraph_format.first_line_indent = Cm(0)
            section.footer.is_linked_to_previous = False
            for paragraph in section.footer.paragraphs:
                paragraph.clear()
        main = self.doc.sections[-1]
        main.different_first_page_header_footer = False
        num = main._sectPr.find(qn('w:pgNumType'))
        if num is None:
            num = element('w:pgNumType')
            main._sectPr.append(num)
        num.set(qn('w:start'), '1')
        fp = main.footer.paragraphs[0]
        fp.paragraph_format.first_line_indent = Cm(0)
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field(fp, 'PAGE')
        for run in fp.runs:
            font(run, 12)
        self.styles()
        props = self.doc.core_properties
        props.title = PROJECT['title']
        props.subject = f"Курсовая работа по дисциплине «{PROJECT['discipline']}»"
        props.author = props.last_modified_by = AUTHOR
        props.keywords = PROJECT.get('keywords', '')
        props.comments = ''
        props.created = props.modified = datetime.now(timezone.utc)
        self.md = MarkdownIt('commonmark').enable('table')
        self.sources = {}
        self.headings = []
        self.figure_count = self.table_count = 0
        self.chapter = ''
        self.subchapter = ''

    def styles(self):
        styles = self.doc.styles
        normal = styles['Normal']
        normal.font.name = FONT
        normal.font.size = Pt(14)
        normal.paragraph_format.line_spacing = 1.15
        normal.paragraph_format.first_line_indent = Cm(1.27)
        normal.paragraph_format.space_before = Pt(0)
        normal.paragraph_format.space_after = Pt(4)
        normal.paragraph_format.widow_control = True
        # В образце основной текст выровнен по левому краю.
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for level in (1, 2, 3):
            style = styles[f'Heading {level}']
            style.font.name = FONT
            style.font.size = Pt(16)
            style.font.bold = True
            style.font.color.rgb = RGBColor(0, 0, 0)
            style.paragraph_format.first_line_indent = Cm(0)
            style.paragraph_format.left_indent = Cm(0 if level == 1 else .63)
            style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
            style.paragraph_format.space_before = Pt(12)
            style.paragraph_format.space_after = Pt(8)
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.keep_together = True
            style.paragraph_format.line_spacing = 1.0
            style.paragraph_format.page_break_before = level == 1
            style.element.get_or_add_pPr().append(element('w:outlineLvl', **{'w:val': level - 1}))
        for name, size in [('Report Code', 10), ('Report Caption', 12), ('Report TOC', 12)]:
            if name not in styles:
                styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style = styles[name]
            style.base_style = normal
            style.font.name = FONT
            style.font.size = Pt(size)
            style.paragraph_format.first_line_indent = Cm(0)
            style.paragraph_format.line_spacing = 1.0
            style.paragraph_format.space_after = Pt(6)
        styles['Report Caption'].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        styles['Report Caption'].paragraph_format.space_before = Pt(6)
        styles['Report Caption'].paragraph_format.space_after = Pt(8)
        styles['Report Caption'].paragraph_format.keep_with_next = False
        styles['Report Caption'].paragraph_format.keep_together = True
        styles['Report Code'].paragraph_format.line_spacing = 1.0
        styles['Report Code'].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        styles['Report TOC'].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    def add_heading(self, text, level, *, toc=True):
        p = self.doc.add_paragraph(style=f'Heading {level}')
        font(p.add_run(typography(text)), 16, True)
        if toc:
            name = f'report_h{len(self.headings) + 1}'
            bookmark(p, name, len(self.headings) + 100)
            self.headings.append((level, text, name))
        return p

    def inline(self, p, children, *, size=14, bold=False):
        strong, italic = bold, False
        href = None
        for node in children:
            kind = node.type
            if kind == 'strong':
                self.inline(p, node.children, size=size, bold=True)
            elif kind == 'em':
                before = len(p.runs)
                self.inline(p, node.children, size=size, bold=strong)
                for run in p.runs[before:]:
                    run.italic = True
            elif kind == 'link':
                self.inline(p, node.children, size=size, bold=strong)
                url = node.attrGet('href')
                if url.startswith('http'):
                    if url not in self.sources:
                        self.sources[url] = len(self.sources) + 1
                    font(p.add_run(f' [{self.sources[url]}]'), size)
            elif kind == 'strong_open':
                strong = True
            elif kind == 'strong_close':
                strong = bold
            elif kind == 'em_open':
                italic = True
            elif kind == 'em_close':
                italic = False
            elif kind == 'link_open':
                href = node.attrGet('href')
            elif kind == 'link_close':
                if href and href.startswith('http'):
                    if href not in self.sources:
                        self.sources[href] = len(self.sources) + 1
                    font(p.add_run(f' [{self.sources[href]}]'), size)
                href = None
            elif kind in ('text', 'code_inline'):
                content = node.content if kind == 'code_inline' else typography(node.content)
                run = font(p.add_run(content), size, strong)
                run.italic = italic
            elif kind in ('softbreak', 'hardbreak'):
                p.add_run(' ' if kind == 'softbreak' else '\n')
            elif kind == 'image':
                self.picture(ROOT / node.attrGet('src'), node.content)

    def paragraph(self, node, *, prefix='', size=14, quote=False):
        content = node.children[0].content if node.children else ''
        if content.startswith('$$'):
            self.formulas(content)
            return
        if node.children and any(x.type == 'image' for x in node.children[0].children):
            for image in node.children[0].children:
                if image.type == 'image':
                    self.picture(ROOT / image.attrGet('src'), image.content)
            return
        p = self.doc.add_paragraph()
        if content.rstrip().endswith(':'):
            p.paragraph_format.keep_with_next = True
        if prefix:
            p.paragraph_format.first_line_indent = Cm(-.5)
            p.paragraph_format.left_indent = Cm(.5)
            font(p.add_run(prefix), size)
        if quote:
            p.paragraph_format.left_indent = Cm(1)
            p.paragraph_format.right_indent = Cm(.5)
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
        if node.children:
            self.inline(p, node.children[0].children, size=size)
        return p

    def picture(self, path, caption):
        p = self.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        from PIL import Image
        with Image.open(path) as source:
            width_cm = min(17.0, 8.5 * source.width / source.height)
        p.add_run().add_picture(str(path), width=Cm(width_cm))
        self.figure_count += 1
        p = self.doc.add_paragraph(style='Report Caption')
        font(p.add_run(f'Рисунок {self.figure_count}. {caption}'), 12)

    def table(self, node):
        rows = []
        for part in node.children:
            for row in part.children:
                rows.append(row.children)
        self.table_count += 1
        columns = len(rows[0])
        table = self.doc.add_table(rows=len(rows), cols=columns)
        table.autofit = False
        # Сетка и поля ячеек задаются явно, без зависимости от стилей Word.
        widths = {2: [7.4, 9.6], 3: [8.6, 3.6, 4.8], 4: [5.0, 4.6, 3.4, 4.0],
                  5: [3.4, 3.4, 3.4, 3.4, 3.4], 7: [2.6, 2.4, 1.3, 2.7, 2.6, 2.0, 2.4], 9: [3.1, .9, 1.6, 1.6, 1.6, 1.6, 1.6, 2.4, 2.6], 6: [4.7, 2.0, 2.0, 2.0, 3.8, 2.5]}.get(columns, [17.0 / columns] * columns)
        if columns == 4 and rows[0][1].children[0].content == 'Устройство':
            widths = [2.0, 7.6, 4.6, 2.8]
        if columns == 6 and rows[0][1].children[0].content == 'Шаги':
            widths = [4.5, 2.7, 1.2, 2.8, 3.0, 2.8]
        props = table._tbl.tblPr
        borders = element('w:tblBorders')
        for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            borders.append(element('w:' + edge, **{'w:val': 'single', 'w:sz': '4', 'w:color': '555555'}))
        props.append(borders)
        for column, width in zip(table.columns, widths):
            column.width = Cm(width)
        for i, row in enumerate(rows):
            trpr = table.rows[i]._tr.get_or_add_trPr()
            trpr.append(element('w:cantSplit'))
            if i == 0:
                trpr.append(element('w:tblHeader'))
            for j, cell_node in enumerate(row):
                cell = table.cell(i, j)
                cell.width = Cm(widths[j])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcpr = cell._tc.get_or_add_tcPr()
                if i == 0:
                    tcpr.append(element('w:shd', **{'w:fill': 'E7E6E6'}))
                margins = element('w:tcMar')
                for edge in ('top', 'bottom', 'left', 'right'):
                    margins.append(element('w:' + edge, **{'w:w': '65', 'w:type': 'dxa'}))
                tcpr.append(margins)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.15
                # Строки не разрываются, таблица остаётся вместе с нижней подписью.
                p.paragraph_format.keep_with_next = True
                header = cell_node.children[0].content
                if i == 0 and header == 'Изображений':
                    font(p.add_run('N'), 11, True)
                else:
                    self.inline(p, cell_node.children[0].children, size=11, bold=i == 0)
        caption = self.doc.add_paragraph(style='Report Caption')
        title = TABLE_TITLES[self.table_count - 1] if self.table_count <= len(TABLE_TITLES) else (self.subchapter or self.chapter)
        font(caption.add_run(f'Таблица {self.table_count}. {title}'), 12)

    def code_block(self, text):
        # Команды: моноширинный шрифт, белый фон, тонкая рамка вокруг всего блока.
        lines = text.split('\n')
        for i, line in enumerate(lines):
            p = self.doc.add_paragraph(style='Report Code')
            fmt = p.paragraph_format
            fmt.keep_together = True
            fmt.keep_with_next = i < len(lines) - 1
            fmt.left_indent = fmt.right_indent = Cm(.2)
            fmt.space_before = Pt(6) if i == 0 else Pt(0)
            fmt.space_after = Pt(8) if i == len(lines) - 1 else Pt(0)
            run = p.add_run(line or ' ')
            run.font.size = Pt(10)
            rpr = run._element.get_or_add_rPr()
            rpr.insert(0, element('w:rFonts', **{'w:ascii': 'Courier New', 'w:hAnsi': 'Courier New',
                                                 'w:cs': 'Courier New', 'w:eastAsia': 'Courier New'}))
            borders = element('w:pBdr')
            for edge in ('top', 'left', 'bottom', 'right'):
                borders.append(element('w:' + edge, **{'w:val': 'single', 'w:sz': '4', 'w:space': '4',
                                                        'w:color': '555555'}))
            p._p.get_or_add_pPr().append(borders)

    def formulas(self, content):
        import os
        os.environ.setdefault('MPLCONFIGDIR', str(BUILD / 'mpl'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from PIL import Image
        expression = content.strip().removeprefix('$$').removesuffix('$$').strip()
        expression = ' '.join(expression.split())  # mathtext принимает только одну строку
        matplotlib.rcParams['mathtext.fontset'] = 'stix'
        fig = plt.figure(figsize=(8, 1))
        fig.text(.5, .5, '$' + expression + '$', ha='center', va='center', fontsize=14)
        path = BUILD / f'formula-{len(list(BUILD.glob("formula-*.png")))}.png'
        fig.savefig(path, dpi=220, bbox_inches='tight', pad_inches=.08)
        plt.close(fig)
        with Image.open(path) as image:
            width = min(17.0, image.width / 220 * 2.54)
        p = self.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Cm(width))

    def render(self, nodes, *, quote=False):
        for node in nodes:
            if node.type == 'heading':
                if node.tag == 'h1':
                    continue  # Название работы уже на титульном листе.
                text = node.children[0].content
                level = int(node.tag[1]) - 1
                if level == 1:
                    self.chapter = text
                    self.subchapter = ''
                else:
                    self.subchapter = text
                self.add_heading(text, level)
            elif node.type == 'paragraph':
                self.paragraph(node, quote=quote)
            elif node.type == 'table':
                self.table(node)
            elif node.type in ('bullet_list', 'ordered_list'):
                for i, item in enumerate(node.children, 1):
                    for paragraph in item.children:
                        if paragraph.type == 'paragraph':
                            self.paragraph(paragraph, prefix='• ' if node.type == 'bullet_list' else f'{i}. ')
                        else:
                            self.render([paragraph])
            elif node.type == 'blockquote':
                self.render(node.children, quote=True)
            elif node.type == 'fence':
                if node.info.strip() == 'mermaid':
                    path = BUILD / 'architecture.png'
                    draw_diagram(path)
                    self.picture(path, 'Устройство одной модели ансамбля')
                else:
                    self.code_block(node.content.rstrip())
            elif node.type == 'html_block':
                continue
            else:
                raise ValueError(f'Необработанный блок Markdown: {node.type}')

    def add_toc(self, anchor):
        # Кэш оглавления виден сразу; Word/LibreOffice обновляют номера полями PAGEREF.
        p = self.doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(12)
        font(p.add_run('Содержание'), 16)
        anchor.addprevious(p._p)
        start = self.doc.add_paragraph()
        run = start.add_run()
        run._r.append(element('w:fldChar', **{'w:fldCharType': 'begin'}))
        instr = element('w:instrText', **{'xml:space': 'preserve'})
        instr.text = ' TOC \\o "1-2" \\h \\z \\u '
        run._r.append(instr)
        run._r.append(element('w:fldChar', **{'w:fldCharType': 'separate'}))
        start.paragraph_format.space_after = Pt(0)
        start.paragraph_format.line_spacing = Pt(1)
        anchor.addprevious(start._p)
        for level, text, name in self.headings:
            p = self.doc.add_paragraph(style='Report TOC')
            p.paragraph_format.left_indent = Cm(0 if level == 1 else .65)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(17), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            link = element('w:hyperlink', **{'w:anchor': name})
            run = self.doc.add_paragraph().add_run(text)
            font(run, 12, level == 1)
            empty = run._r.getparent()
            link.append(run._r)
            empty.getparent().remove(empty)
            p._p.append(link)
            p.add_run('\t')
            field(p, f'PAGEREF {name} \\h', '…')
            anchor.addprevious(p._p)
        end = self.doc.add_paragraph()
        end.add_run()._r.append(element('w:fldChar', **{'w:fldCharType': 'end'}))
        end.paragraph_format.line_spacing = Pt(1)
        end.paragraph_format.space_after = Pt(0)
        anchor.addprevious(end._p)
        # Введение перед первым разделом переносится на отдельную страницу от оглавления.
        anchor.get_or_add_pPr().append(element('w:pageBreakBefore'))
        settings = self.doc.settings.element
        settings.append(element('w:updateFields', **{'w:val': 'true'}))

    def build(self):
        intro = self.doc.add_paragraph()
        nodes = SyntaxTreeNode(self.md.parse(readme_text())).children
        # Вводные сведения README идут в начале первого раздела, без отдельной пустой главы.
        first = next(i for i, n in enumerate(nodes) if n.type == 'heading' and n.tag == 'h2')
        # Строка с автором уже на титуле; вводные абзацы идут в начале первого раздела.
        self.render([nodes[first], *nodes[2:first], *nodes[first + 1:]])
        example_path = ROOT / 'examples.md'
        if example_path.exists():
            self.add_heading('Приложение А. Примеры описаний', 1)
            examples = SyntaxTreeNode(self.md.parse(example_path.read_text(encoding='utf-8')))
            example_number = 0
            for node in examples.children:
                if node.type == 'heading' and node.tag == 'h1':
                    continue
                if node.type == 'heading':
                    heading = self.add_heading(node.children[0].content.replace('`', ''), 2, toc=False)
                    if example_number:
                        heading.paragraph_format.page_break_before = True
                    example_number += 1
                elif node.type == 'paragraph':
                    self.paragraph(node, size=14)
                else:
                    self.render([node])
        self.add_heading('Список использованных источников', 1)
        for url, index in self.sources.items():
            p = self.doc.add_paragraph()
            p.paragraph_format.first_line_indent = Cm(0)
            font(p.add_run(typography(f'[{index}] {SOURCE_TITLES.get(url, "Электронный ресурс.")} ')), 12)
            link = element('w:hyperlink')
            from docx.opc.constants import RELATIONSHIP_TYPE
            rel = self.doc.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
            link.set(qn('r:id'), rel)
            r = element('w:r')
            rpr = element('w:rPr')
            rpr.append(element('w:rFonts', **{'w:ascii': FONT, 'w:hAnsi': FONT}))
            rpr.append(element('w:sz', **{'w:val': '24'}))
            r.append(rpr)
            t = element('w:t')
            t.text = url
            r.append(t)
            link.append(r)
            p._p.append(link)
            font(p.add_run(f' (дата обращения: {datetime.now():%d.%m.%Y}).'), 12)
        self.add_toc(intro._p)
        intro._p.getparent().remove(intro._p)
        path = OUT / (PROJECT['report_filename'] + '.docx')
        self.doc.save(path)
        # ASCII-копия для стабильного экспорта в Linux-контейнере.
        (BUILD / 'report.docx').write_bytes(path.read_bytes())
        print(path)
        print(f'Разделов в оглавлении: {len(self.headings)}; таблиц: {self.table_count}; рисунков: {self.figure_count}')


if __name__ == '__main__':
    Exporter().build()
