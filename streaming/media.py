"""DASH 매니페스트와 모사 채널 속도에 따른 청크 전송."""
from __future__ import annotations

import time
from http import HTTPStatus

from .config import ETA, T_BUF, TICK
from .run_files import iso_utc


def mpd_xml(cfg: Cfg, sess: Session) -> str:
    man = cfg.manifest
    reps = ''.join(f'      <Representation id="{r["id"]}" bandwidth="{r["bandwidth"]}" width="{r["width"]}" height="{r["height"]}" codecs="{r["codecs"]}" frameRate="{r["frameRate"]}"/>\n'
                   for r in man['representations'])
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" profiles="urn:mpeg:dash:profile:isoff-live:2011" type="dynamic" '
            f'availabilityStartTime="{iso_utc(sess.T0)}" publishTime="{iso_utc()}" minimumUpdatePeriod="PT10S" timeShiftBufferDepth="PT120S" '
            f'minBufferTime="PT{ETA:g}S" suggestedPresentationDelay="PT{T_BUF:g}S" maxSegmentDuration="PT{ETA:g}S">\n'
            f'  <UTCTiming schemeIdUri="urn:mpeg:dash:utc:http-xsdate:2014" value="/api/time"/>\n'
            f'  <Period id="0" start="PT0S">\n'
            f'    <AdaptationSet id="0" contentType="video" mimeType="video/mp4" segmentAlignment="true" startWithSAP="1" maxWidth="{max(r["width"] for r in man["representations"])}" maxHeight="{max(r["height"] for r in man["representations"])}" frameRate="{man["representations"][0]["frameRate"]}">\n'
            f'      <SegmentTemplate timescale="{man["timescale"]}" duration="{man["duration"]}" initialization="{man["init"]}" media="{man["media"]}" startNumber="{man["startNumber"]}"/>\n'
            f'{reps}'
            f'    </AdaptationSet>\n  </Period>\n</MPD>\n')


def serve_segment(session, rep_id, number, *, respond, begin, write):
    """청크를 전송하고 성공 여부를 반환한다. 전송 실패 시 연결을 닫아야 한다."""
    with session.link:
        path, model_chunk, fresh = session.media_for_request(rep_id, number)
        if path is None:
            respond(HTTPStatus.NOT_FOUND, b'session finished', 'text/plain')
            return True
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            session.abort_media(model_chunk)
            respond(HTTPStatus.NOT_FOUND, b'no such segment', 'text/plain')
            return True
        except OSError:
            if fresh:
                session.abort_media(model_chunk)
            raise

        representation_sizes = session.cfg.sizes.get(str(rep_id + 1), [])
        expected = representation_sizes[model_chunk - 1] if model_chunk <= len(representation_sizes) else None
        if expected is not None and len(data) != expected:
            session.log_srv(dict(
                type='size_mismatch', m=model_chunk, rep_id=rep_id,
                file_bytes=len(data), expected=expected, path=str(path),
            ))
            session.abort_media(model_chunk)
            message = f'segment file size {len(data)} != sizes.json {expected} ({path.name}) — content folder incomplete?'
            respond(HTTPStatus.INTERNAL_SERVER_ERROR, message.encode(), 'text/plain')
            return True

        # 다음 요청이 먼저 도착해도 가용 시각과 전송 완료를 순서대로 처리한다.
        available_at = model_chunk * ETA
        remaining = available_at - session.rel()
        while remaining > 0:
            time.sleep(min(0.05, remaining))
            remaining = available_at - session.rel()

        started_at = session.rel()
        sent = 0
        try:
            begin(len(data), model_chunk)
            credit = 0.0
            last = time.time()
            while sent < len(data):
                now = time.time()
                credit += session.rate_bps(now - session.T0) * (now - last) / 8.0
                last = now
                nbytes = min(int(credit), len(data) - sent)
                if nbytes >= 1:
                    write(data[sent:sent + nbytes])
                    sent += nbytes
                    credit -= nbytes
                else:
                    time.sleep(TICK)
        except OSError:
            session.log_srv(dict(type='aborted', m=model_chunk, N=number, sent=sent, of=len(data)))
            if fresh:
                session.abort_media(model_chunk)
            return False

        if fresh:
            session.resolve_media(model_chunk, session.rel(), len(data), started_at)
        return True
