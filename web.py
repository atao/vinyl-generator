#!/usr/bin/env python3
"""Spinning vinyl generator: local web interface.

Usage: uv run web.py [port]   then open http://127.0.0.1:8765
"""
import json, re, shutil, subprocess, sys, tempfile, threading, uuid
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import vinyl

HERE = Path(__file__).resolve().parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
FONTS = vinyl.installed_fonts()
COLOR = re.compile(r'#[0-9a-fA-F]{6}')
MAX_UPLOAD = 200 * 1024 * 1024
WORK = Path(tempfile.mkdtemp(prefix='vinyl-web-'))   # removed on exit
JOBS = {}
ONE_AT_A_TIME = threading.Lock()
TYPES = {'mp4': 'video/mp4', 'webm': 'video/webm', 'gif': 'image/gif', 'png': 'image/png'}


def run(job, params):
    with ONE_AT_A_TIME:
        try:
            job['state'] = 'running'
            files = vinyl.generate(progress=lambda p: job.update(progress=p), **params)
            job.update(state='done', files=[f.name for f in files])
        except ValueError as e:
            job.update(state='error', message=str(e))
        except subprocess.CalledProcessError:
            job.update(state='error', message='ffmpeg could not create the file.')
        except Exception as e:
            print(repr(e), file=sys.stderr)
            job.update(state='error', message='Unreadable image or internal error.')


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, content_type='application/json'):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Reject requests coming from any site other than this page."""
        hosts = {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}
        origin = self.headers.get('Origin')
        return (self.headers.get('Host') in hosts
                and (origin is None or origin.removeprefix('http://') in hosts))

    def do_GET(self):
        if not self.local():
            return self.reply(403, {'message': 'Access denied'})
        parts = self.path.split('?')[0].strip('/').split('/')
        if parts == ['fonts']:
            return self.reply(200, {'names': list(FONTS)})
        if parts == ['']:
            return self.reply(200, (HERE / 'page.html').read_bytes(), 'text/html; charset=utf-8')
        job = JOBS.get(parts[1]) if len(parts) > 1 else None
        if job and parts[0] == 'job':
            return self.reply(200, job)
        if job and parts[0] == 'file' and len(parts) == 3 and parts[2] in job.get('files', []):
            return self.send_media(WORK / parts[1] / 'output' / parts[2])
        self.reply(404, {'message': 'Not found'})

    def send_media(self, path):
        """Send a file, in ranges when the video player asks for them."""
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        wanted = self.headers.get('Range', '')
        if wanted.startswith('bytes='):
            a, _, b = wanted[6:].partition('-')
            if a.isdigit() and int(a) < size:
                start, code = int(a), 206
                if b.isdigit():
                    end = min(int(b), end)
        self.send_response(code)
        self.send_header('Content-Type', TYPES[path.suffix[1:]])
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        if code == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with path.open('rb') as f:
            f.seek(start)
            left = end - start + 1
            while left > 0 and (chunk := f.read(min(65536, left))):
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_POST(self):
        if not self.local() or self.path != '/generate':
            return self.reply(403, {'message': 'Access denied'})
        length = int(self.headers.get('Content-Length', 0))
        if not 0 < length <= MAX_UPLOAD:
            return self.reply(413, {'message': 'Files too large (200 MB maximum).'})
        header = f"Content-Type: {self.headers.get('Content-Type')}\r\n\r\n".encode()
        message = BytesParser(policy=policy.HTTP).parsebytes(header + self.rfile.read(length))
        fields, files = {}, {}
        for part in message.iter_parts():
            name = part.get_param('name', header='content-disposition')
            content = part.get_payload(decode=True)
            if part.get_filename() is None:
                fields.setdefault(name, []).append(content.decode())
            elif content:
                files[name] = content

        def one(name, default=''):
            return fields.get(name, [default])[0]

        try:
            outputs = [o for o in fields.get('outputs', []) if o in vinyl.OUTPUTS]
            format_ = fields['format'][0]
            speed = fields['speed'][0]
            raw = one('duration').strip()
            duration = float(raw) if raw else None
            if format_ not in vinyl.FORMATS or speed not in vinyl.SPEEDS:
                raise ValueError
            if duration is not None and not 1 <= duration <= vinyl.MAX_DURATION:
                raise ValueError
            background = one('background', 'blur')
            if background == 'color':
                background = one('background_color', '#ffffff')
            color = one('color', '#222222')
            if background not in ('white', 'blur') and not COLOR.fullmatch(background):
                raise ValueError
            if not COLOR.fullmatch(color):
                raise ValueError
            size = float(one('size', '1'))
            if not .4 <= size <= 2.5:
                raise ValueError
            title, subtitle = one('title')[:80], one('subtitle')[:120]
            font = FONTS.get(one('font')) or vinyl.default_font()
            placements = [p for p in fields.get('placements', []) if p in vinyl.PLACEMENTS]
        except (KeyError, ValueError):
            return self.reply(400, {'message': 'Invalid settings.'})
        if 'cover' not in files or not outputs:
            return self.reply(400, {'message': 'A cover and at least one output are required.'})

        blocks = None
        mode = one('blocks', 'auto')
        if mode == 'always' or (mode == 'auto' and 'label' not in files):
            blocks = {'title': one('block_title')[:60] or title,
                      'artist': one('block_artist')[:60] or subtitle,
                      'side': one('block_side')[:20], 'reference': one('block_reference')[:20],
                      'tracks': one('block_tracks')[:500]}

        ring = None
        if 'ring' in fields:
            ring = {key: one('ring_' + key)[:60] for key in vinyl.RING_TEXTS}
            for key, field, default in (('band', 'band', '#111111'), ('color', 'ring_color', '#e8c56a')):
                ring[key] = one(field, default)
                if not COLOR.fullmatch(ring[key]):
                    return self.reply(400, {'message': 'Invalid settings.'})

        ident = uuid.uuid4().hex
        folder = WORK / ident
        folder.mkdir()
        for name in ('cover', 'label', 'audio', 'font_file'):
            if name in files:
                (folder / name).write_bytes(files[name])
        if 'font_file' in files:
            font = folder / 'font_file'
        try:
            vinyl.load_font(font, 20)
            text = vinyl.Text(title, subtitle, font, color, size, placements, 'outline' in fields)
        except ValueError as e:
            shutil.rmtree(folder)
            return self.reply(400, {'message': str(e)})
        job = JOBS[ident] = {'id': ident, 'state': 'queued', 'progress': 0}
        params = dict(cover=folder / 'cover',
                      label=folder / 'label' if 'label' in files else None,
                      audio=folder / 'audio' if 'audio' in files else None,
                      out_dir=folder / 'output', outputs=outputs,
                      format_=format_, speed=speed, duration=duration,
                      background=background, text=text, needle=one('needle') if one('needle') in ('rich', 'simple') else False,
                      ring=ring, blocks=blocks)
        threading.Thread(target=run, args=(job, params), daemon=True).start()
        self.reply(202, job)

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print(f'Generator ready: http://127.0.0.1:{PORT}  (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
