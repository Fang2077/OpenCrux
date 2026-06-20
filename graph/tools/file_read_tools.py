"""
file_read_tools.py — 文件阅读工具

- read_file: 在终端机上读取文件
- read_uploaded_files: 读取上传至中枢机的文件（无参数，自动扫描上传目录）
支持: txt/md/code/log 等纯文本, PDF, Word (.docx/.doc), Excel (.xlsx/.xls)
"""

from __future__ import annotations

import os
import base64
import subprocess
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from ssh_client import SSHClient


class ReadFileArgs(BaseModel):
    file_path: str = Field(
        ...,
        description="终端机上要读取的文件路径（绝对路径或相对路径）",
    )
    max_lines: int = Field(
        default=500,
        description="最大返回行数，默认500。超过则截断并提示。",
    )


# ── Python reader script (runs on terminal via python3 -c) ──────────────────

_READER_SCRIPT = r"""
import sys, os, subprocess

def fail(msg):
    print(f"[read_file] 不支持此格式: {msg}")
    sys.exit(1)

path = sys.argv[1]
max_lines = int(sys.argv[2])

if not os.path.exists(path):
    print(f"[read_file] 文件不存在: {path}")
    sys.exit(1)

ext = os.path.splitext(path)[1].lower()

# ── Plain text (by extension) ──
text_exts = {
    '.txt','.md','.markdown','.py','.js','.ts','.jsx','.tsx','.vue','.go','.rs','.java','.c','.cpp','.h','.hpp',
    '.sh','.bash','.zsh','.fish','.rb','.php','.swift','.kt','.scala','.r','.m','.pl','.lua','.sql',
    '.json','.xml','.yaml','.yml','.toml','.ini','.cfg','.conf','.env','.properties','.csv','.tsv',
    '.html','.htm','.css','.scss','.less','.sass','.svg','.log','.rst','.tex','.bib',
    '.gitignore','.dockerignore','.editorconfig','.makefile','.cmake','.gradle','.lock',
    '.patch','.diff','.nginx','.service','.timer','.socket','.mount',
}
if ext in text_exts or ext.startswith('.htm'):
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"[read_file] 读取失败: {e}")
        sys.exit(1)
    if len(lines) > max_lines:
        print(f"[read_file] 文件共 {len(lines)} 行，仅显示前 {max_lines} 行:\n")
        for line in lines[:max_lines]:
            print(line, end='')
        print(f"\n... 截断，剩余 {len(lines) - max_lines} 行")
    else:
        for line in lines:
            print(line, end='')
    sys.exit(0)

# ── PDF ──
if ext == '.pdf':
    # Try pdftotext first
    try:
        r = subprocess.run(['pdftotext', '-layout', path, '-'], capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            print(r.stdout[:max_lines * 200])
            sys.exit(0)
    except FileNotFoundError:
        pass
    except Exception:
        pass
    # Try PyPDF2 / pymupdf
    for mod in ['fitz', 'PyPDF2']:
        script = f'''
try:
    import {mod}
except ImportError:
    import sys; sys.exit(1)
import sys
path = sys.argv[1]
max_chars = {max_lines} * 200
'''
        if mod == 'fitz':
            script += '''
doc = fitz.open(path)
text = ''
for page in doc:
    text += page.get_text()
    if len(text) > max_chars:
        text = text[:max_chars] + '\\n[truncated]'
        break
print(text)
'''
        else:
            script += '''
from PyPDF2 import PdfReader
reader = PdfReader(path)
text = ''
for page in reader.pages:
    t = page.extract_text()
    if t:
        text += t + '\\n'
    if len(text) > max_chars:
        text = text[:max_chars] + '\\n[truncated]'
        break
print(text.strip())
'''
        try:
            r = subprocess.run(['python3', '-c', script, path], capture_output=True, text=True, timeout=60)
            if r.returncode == 0 and r.stdout.strip():
                print(r.stdout)
                sys.exit(0)
        except Exception:
            pass
    print("[read_file] 无法读取 PDF，请安装 poppler-utils (pdftotext) 或 PyPDF2/fitz")
    print("安装方式: sudo apt install poppler-utils  或  pip3 install PyPDF2")
    sys.exit(1)

# ── Word (.docx) ──
if ext == '.docx':
    script = f'''
try:
    from docx import Document
except ImportError:
    import sys; sys.exit(1)
import sys
doc = Document(sys.argv[1])
lines = []
for para in doc.paragraphs:
    if para.text.strip():
        lines.append(para.text)
text = '\\n'.join(lines)
max_chars = {max_lines} * 200
if len(text) > max_chars:
    text = text[:max_chars] + '\\n[truncated]'
print(text)
'''
    try:
        r = subprocess.run(['python3', '-c', script, path], capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            print(r.stdout)
            sys.exit(0)
    except Exception:
        pass
    print("[read_file] 无法读取 .docx，请安装 python-docx: pip3 install python-docx")
    sys.exit(1)

# ── Word (.doc, old format) ──
if ext == '.doc':
    # macOS: textutil
    try:
        r = subprocess.run(['textutil', '-convert', 'txt', '-stdout', path], capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            text = r.stdout
            max_chars = max_lines * 200
            if len(text) > max_chars:
                text = text[:max_chars] + '\n[truncated]'
            print(text)
            sys.exit(0)
    except FileNotFoundError:
        pass
    # Linux: libreoffice or antiword
    for converter in ['antiword', 'catdoc']:
        try:
            r = subprocess.run([converter, path], capture_output=True, text=True, timeout=30)
            if r.returncode == 0 and r.stdout.strip():
                text = r.stdout
                max_chars = max_lines * 200
                if len(text) > max_chars:
                    text = text[:max_chars] + '\n[truncated]'
                print(text)
                sys.exit(0)
        except FileNotFoundError:
            continue
    print("[read_file] 无法读取 .doc，请安装 textutil(macOS) / antiword(Linux) / LibreOffice")
    sys.exit(1)

# ── Excel (.xlsx, .xls) ──
if ext in ('.xlsx', '.xls', '.xlsm', '.xlsb'):
    script = ''
    if ext == '.xls':
        script = f'''
try:
    import xlrd
except ImportError:
    import sys; sys.exit(1)
wb = xlrd.open_workbook(sys.argv[1])
max_lines = {max_lines}
count = 0
for sn in wb.sheet_names():
    ws = wb.sheet_by_name(sn)
    print(f'\\n=== Sheet: {{sn}} ({{ws.nrows}} rows x {{ws.ncols}} cols) ===')
    for row_idx in range(min(ws.nrows, max_lines)):
        row = [str(ws.cell_value(row_idx, c)) for c in range(ws.ncols)]
        print('\\t'.join(row))
        count += 1
        if count >= max_lines:
            print('\\n[truncated]')
            break
    if count >= max_lines:
        break
'''
    else:
        script = f'''
try:
    import openpyxl
except ImportError:
    import sys; sys.exit(1)
wb = openpyxl.load_workbook(sys.argv[1], read_only=True, data_only=True)
max_lines = {max_lines}
count = 0
for sn in wb.sheetnames:
    ws = wb[sn]
    print(f'\\n=== Sheet: {{sn}} ({{ws.max_row}} rows x {{ws.max_column}} cols) ===')
    for row in ws.iter_rows(values_only=True):
        print('\\t'.join(str(c or '') for c in row))
        count += 1
        if count >= max_lines:
            print('\\n[truncated]')
            break
    if count >= max_lines:
        break
'''
    try:
        r = subprocess.run(['python3', '-c', script, path], capture_output=True, text=True, timeout=60)
        if r.returncode == 0 and r.stdout.strip():
            print(r.stdout)
            sys.exit(0)
    except Exception:
        pass
    print(f"[read_file] 无法读取 {ext}，请安装: pip3 install {'xlrd' if ext == '.xls' else 'openpyxl'}")
    sys.exit(1)

# ── Fallback: try as text ──
try:
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read(max_lines * 200)
    if content.strip():
        print(content)
        sys.exit(0)
except Exception:
    pass

# ── Last resort: file type detection ──
try:
    r = subprocess.run(['file', '-b', path], capture_output=True, text=True, timeout=10)
    ft = r.stdout.strip()
    print(f"[read_file] 未知文件格式: {ft}")
    print("可读的文本格式: txt, md, py, js, json, xml, yaml, csv, html, css, log, 等")
    print("可读的二进制格式: pdf, docx, doc, xlsx, xls")
except Exception:
    print("[read_file] 无法识别文件类型")
"""


def create_read_file_tool(ssh_client: SSHClient) -> StructuredTool:
    """创建「文件阅读」工具，在终端上读取各类文件并返回文本。"""

    def _read(file_path: str, max_lines: int = 500) -> str:
        encoded = base64.b64encode(_READER_SCRIPT.encode('utf-8')).decode('ascii')
        cmd = f'echo {encoded} | base64 -d | python3 - -- "{file_path}" {max_lines}'

        try:
            exit_code, stdout, stderr = ssh_client.execute(cmd, timeout=60)
        except Exception as e:
            return f"[read_file] SSH 执行失败: {e}"

        if exit_code != 0 and not stdout.strip():
            detail = stderr.strip() or "未知错误"
            return f"[read_file] 读取失败 (exit={exit_code}): {detail}"

        result = stdout.strip()
        if stderr.strip():
            result += f"\n[stderr] {stderr.strip()}"

        return result or "(文件为空)"

    return StructuredTool(
        name="read_file",
        description=(
            "读取终端机上的文件内容，自动识别格式并提取纯文本。"
            "支持格式："
            "纯文本 (txt/md/py/js/json/xml/yaml/csv/html/css/log/等各种代码和配置文件)、"
            "PDF (.pdf)、Word (.docx/.doc)、Excel (.xlsx/.xls)。"
            "参数 file_path 为文件路径，max_lines 为最大返回行数（默认500）。"
        ),
        args_schema=ReadFileArgs,
        func=_read,
    )


class ReadUploadedFilesArgs(BaseModel):
    """读取上传文件——无需参数，系统自动扫描该终端的上传目录。"""
    pass


def create_read_uploaded_files_tool(terminal_id: str, data_dir: str) -> StructuredTool:
    """创建「读取上传文件」工具——AI 调用后自动扫描上传目录，解析所有文件并返回内容。"""

    upload_dir = os.path.join(data_dir, "uploads", terminal_id)

    def _read_all_uploads() -> str:
        if not os.path.isdir(upload_dir):
            return f"终端 {terminal_id} 暂无上传文件。"

        files = sorted(
            f for f in os.listdir(upload_dir)
            if os.path.isfile(os.path.join(upload_dir, f))
        )
        if not files:
            return f"终端 {terminal_id} 暂无上传文件。"

        results = []
        for fname in files:
            fpath = os.path.join(upload_dir, fname)
            try:
                encoded = base64.b64encode(_READER_SCRIPT.encode('utf-8')).decode('ascii')
                cmd = f'echo {encoded} | base64 -d | python3 - -- "{fpath}" 500'
                r = subprocess.run(
                    cmd, shell=True, capture_output=True, text=True, timeout=60,
                )
                content = r.stdout.strip() or "(空文件或无法识别格式)"
                if r.stderr.strip():
                    content += f"\n[stderr] {r.stderr.strip()}"
            except subprocess.TimeoutExpired:
                content = "解析超时（>60秒）"
            except Exception as e:
                content = f"解析失败: {e}"
            results.append(f"=== {fname} ===\n{content}")

        return "\n\n".join(results) if results else f"终端 {terminal_id} 暂无上传文件。"

    return StructuredTool(
        name="read_uploaded_files",
        description=(
            "读取通过 API 上传到当前终端的所有文件。"
            "无需参数，调用后系统自动扫描上传目录，解析所有文件"
            "（支持 PDF/Word/Excel/文本等）并返回完整内容。"
            "当用户提到'上传了文件'或任务描述中包含文件路径线索时，主动调用此工具。"
        ),
        args_schema=ReadUploadedFilesArgs,
        func=_read_all_uploads,
    )
