"""실험 API와 브라우저 페이지, DASH 파일의 HTTP 진입점."""

import json
import re
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs

from .config import ROOT
from .media import mpd_xml, serve_segment
from .run_files import iso_utc

STATIC_DIR = ROOT / 'static'


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def __init__(self, *args, app):
        self.app = app
        super().__init__(*args)

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body: bytes, content_type='application/json', extra=None):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Origin', '*')
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _json(self, obj, code=HTTPStatus.OK):
        self._send(code, json.dumps(obj).encode())

    def _body(self):
        length = int(self.headers.get('Content-Length') or 0)
        data = json.loads(self.rfile.read(length) or b'{}') if length else {}
        if not isinstance(data, dict):
            raise ValueError('expected a JSON object')
        return data

    def _file(self, path, content_type):
        if not path.is_file():
            return self._not_found()
        self._send(HTTPStatus.OK, path.read_bytes(), content_type)

    def _not_found(self):
        self._send(HTTPStatus.NOT_FOUND, b'not found', 'text/plain')

    def do_HEAD(self):
        self.do_GET()

    def do_OPTIONS(self):
        self._send(HTTPStatus.OK, b'', 'text/plain', {
            'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type',
        })

    def do_GET(self):
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            session = self.app.session
            if session is not None:
                session.log_srv(dict(
                    type='server_error', path=self.path, error=repr(exc),
                    tb=traceback.format_exc()[-1500:],
                ))
            try:
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, repr(exc).encode(), 'text/plain')
            except OSError:
                self.close_connection = True

    def _get(self):
        path, _, query = self.path.partition('?')
        config = self.app.config
        if path == '/favicon.ico':
            return self._send(HTTPStatus.NO_CONTENT, b'', 'image/x-icon')
        if path in ('/', '/index.html'):
            return self._file(STATIC_DIR / 'control.html', 'text/html; charset=utf-8')
        if path == '/player':
            return self._file(STATIC_DIR / 'player.html', 'text/html; charset=utf-8')
        if path.startswith('/static/'):
            name = path.rsplit('/', 1)[-1]
            content_type = {
                'js': 'application/javascript', 'html': 'text/html; charset=utf-8',
            }.get(name.rsplit('.', 1)[-1], 'text/plain')
            return self._file(STATIC_DIR / name, content_type)
        if path == '/api/time':
            return self._send(HTTPStatus.OK, iso_utc().encode(), 'text/plain')
        if path == '/api/status':
            return self._json(self.app.status())
        if path == '/api/batch':
            return self._json(self.app.batch_status())
        if path == '/api/stop':
            params = parse_qs(query)
            session_id = params.get('session', [None])[-1]
            abort = params.get('abort', ['0'])[-1] == '1'
            return self._json(self.app.stop(session_id, abort))
        if path == '/api/manifest':
            return self._json(dict(
                manifest=config.manifest, policies=sorted(item.name for item in config.policies.iterdir()),
            ))
        if path.startswith('/live/'):
            return self._live(path.removeprefix('/live/'))
        return self._not_found()

    def _live(self, name):
        session = self.app.session
        if session is None:
            return self._send(HTTPStatus.SERVICE_UNAVAILABLE, b'no session', 'text/plain')
        if name == 'live.mpd':
            return self._send(
                HTTPStatus.OK, mpd_xml(self.app.config, session).encode(), 'application/dash+xml',
            )
        if re.fullmatch(r'init-\d+\.m4s', name):
            return self._file(self.app.config.content / 'live' / name, 'video/mp4')
        media = re.fullmatch(r'chunk-(\d+)-(\d+)\.m4s', name)
        if media:
            rep_id, number = map(int, media.groups())
            delivered = serve_segment(
                session, rep_id, number, respond=self._send, begin=self._begin_segment,
                write=self._write_segment,
            )
            if not delivered:
                self.close_connection = True
            return
        return self._not_found()

    def _begin_segment(self, length, model_chunk):
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Length', str(length))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Model-Chunk', str(model_chunk))
        self.end_headers()

    def _write_segment(self, data):
        self.wfile.write(data)
        self.wfile.flush()

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        session = self.app.session
        if path != '/api/start' and session is None:
            return self._json(dict(error='no session'), HTTPStatus.SERVICE_UNAVAILABLE)
        if path not in ('/api/start', '/api/decide', '/api/log'):
            return self._not_found()

        try:
            body = self._body()
        except (UnicodeError, ValueError):
            self.close_connection = True
            return self._json(dict(error='expected a JSON object'), HTTPStatus.BAD_REQUEST)

        if path == '/api/start':
            try:
                return self._json(self.app.start(body))
            except (FileNotFoundError, ValueError, AssertionError) as exc:
                return self._json(dict(error=str(exc)), HTTPStatus.BAD_REQUEST)
        if path == '/api/decide':
            return self._json(session.decide(body.get('N')))
        return self._json(self.app.log_client(body.get('session'), body.get('events', [])))
