const ETA = 2.0, T_BUF = 4.0;
let DASHJS_ABR = false;   // algo = dashjs: dash.js 自己选码率（服务器只记录），不调用 /api/decide，速度保持 1.0
const BUFFER_CAP_S = 60;   // 10-16: dash.js 버퍼 목표 상한. 4.7 의 라이브 버퍼 목표 = min(stableBufferTime, liveDelay) (MediaPlayerModel.getStableBufferTime) 라 liveDelay = T_BUF(4 s) 이면
                           //        버퍼 4 s 에서 다음 세그먼트 요청을 멈춘다 → 모델(u = max{g, r_prev} 에서 즉시 다운로드)과 어긋남 (10-13~15 실기 180 세션: 요청 지연 1–2 s, SLVS level 1 고착, ALVS Λ 20–30 s).
                           //        liveDelay 는 시작 위치 max(liveEdge − liveDelay, DVR 시작) 에만 더 쓰이고 (StreamController) 스트림이 젊어 어차피 chunk 1 에서 시작; 재생 시작 시각은 아래 T0 + T_BUF 스케줄이 정한다.
const video = document.getElementById('video');
const $ = id => document.getElementById(id);
let plan = {};          // media chunk m -> playback speed v
let qual = {};          // media chunk m -> bitrate level k (결정값; 재생 중 chunk 의 레벨 표시용)
let bandwidths = null;  // 레벨별 bandwidth [bps] (/api/status)
let renderedK = null;   // dash.js QUALITY_CHANGE_RENDERED 기준 (qual 에 없을 때 대체)
let evq = [];           // 클라이언트 이벤트 큐 (1 s 마다 /api/log)
let nSkips = 0, nStalls = 0, stallSec = 0, stallStart = null, clockOffset = 0, T0 = null, started = false, lastSeekFrom = null;
let mySession = null, reloading = false;   // 배치 모드: 서버가 다음 run 세션을 만들면 (status 의 session 이 바뀌면) 페이지를 다시 읽어 새 dash.js 인스턴스로 시작한다 (10-09)
const logline = s => { const el = $('log'); el.textContent = (new Date().toISOString().substr(11, 12)) + '  ' + s + '\n' + el.textContent.slice(0, 6000); };
const ev = (type, d) => { evq.push(Object.assign({type, t_wall: Date.now() / 1000 + clockOffset, ct: video.currentTime, pr: video.playbackRate}, d || {})); };
async function syncClock() {           // 서버 시각과의 오프셋 (왕복 절반 보정)
  const a = Date.now(); const r = await fetch('/api/time', {cache: 'no-store'}); const txt = await r.text(); const b = Date.now();
  clockOffset = (Date.parse(txt) - (a + b) / 2) / 1000;  // seconds: server − client
}
// ---------------- 정책 호출: 세그먼트 완료마다 동기 XHR 로 /api/decide → 다음 chunk 의 레벨을 setQualityFor 로 적용 (dash.js 수동 품질 모드)
let nDecide = 0, nDecideErr = 0;
function decide(tag) {
  if (DASHJS_ABR) return null;
  try {
    const xhr = new XMLHttpRequest(); xhr.open('POST', '/api/decide', false); xhr.setRequestHeader('Content-Type', 'application/json');
    xhr.send(JSON.stringify({tag}));
    if (xhr.status !== 200) throw new Error('HTTP ' + xhr.status);
    const d = JSON.parse(xhr.responseText); nDecide += 1;
    if (d.skipped && d.skipped.length) { nSkips += d.skipped.length; $('skips').textContent = nSkips; flash('SKIP chunk ' + d.skipped.join(','), false); d.skipped.forEach(m => ev('skip_decided', {m})); logline('SKIP ' + d.skipped.join(',')); }
    if (!d.done) { plan[d.m] = d.v; qual[d.m] = d.k; ev('decide', {m: d.m, k: d.k, v: d.v, u: d.u, tag}); $('dec').textContent = 'm' + d.m + ' k=' + d.k + ' v=' + d.v; }
    $('calls').textContent = nDecide + ' / err ' + nDecideErr;
    return d;
  } catch (e) { nDecideErr += 1; ev('decide_error', {err: String(e), tag}); logline('decide error ' + e); $('calls').textContent = nDecide + ' / err ' + nDecideErr; return null; }
}
function applyQuality(d) {
  if (!d || d.done) return;
  try { player.setQualityFor('video', d.k - 1); ev('set_quality', {m: d.m, k: d.k}); } catch (e) { ev('set_quality_error', {err: String(e)}); logline('setQualityFor error ' + e); }
}
// ---------------- 요청 게이트 (안전망): 미디어 세그먼트 요청은 앞 요청이 끝난 뒤에만 보낸다. 잡히면 gate_hold 로 기록 (정상 동작이면 0 회)
let gateBusy = false, gateQueue = [], nGateHold = 0;
function gateRelease() { gateBusy = false; const next = gateQueue.shift(); if (next) { gateBusy = true; next(); } }
function gateAcquire(url) {
  if (!gateBusy) { gateBusy = true; return Promise.resolve(); }
  nGateHold += 1; ev('gate_hold', {url}); logline('gate hold ' + url.split('/').pop());
  return new Promise(res => { gateQueue.push(res); setTimeout(() => { const i = gateQueue.indexOf(res); if (i >= 0) { gateQueue.splice(i, 1); ev('gate_timeout', {url}); res(); } }, 15000); });
}
// ---------------- player
const player = dashjs.MediaPlayer().create();
// RequestModifier 확장: override=true 면 dash.js 가 우리가 돌려준 객체를 '통째로' 인스턴스로 쓴다 → 부모의 다른 메서드(modifyRequestURL·modifyRequestHeader)도
// 반드시 포함해야 한다 (10-06 실기 5차: 이것이 빠져 MPD·세그먼트 요청이 전부 TypeError 로 실패 → 결정은 되는데 영상이 안 나옴).
player.extend('RequestModifier', function () {
  const parent = (this && this.parent) ? this.parent : {};
  const base = { modifyRequestURL: function (u) { return u; }, modifyRequestHeader: function (r) { return r; }, modifyRequest: null };
  return Object.assign({}, base, parent, {
    modifyRequest: function (req) { try { if (req && req.url && /\/live\/chunk-/.test(req.url)) return gateAcquire(req.url); } catch (e) {} return Promise.resolve(); }
  });
}, true);
player.updateSettings({debug: {logLevel: dashjs.Debug.LOG_LEVEL_INFO}, streaming: {
  delay: {liveDelay: BUFFER_CAP_S}, liveCatchup: {enabled: false},
  buffer: {stableBufferTime: BUFFER_CAP_S, bufferTimeAtTopQuality: BUFFER_CAP_S, bufferTimeAtTopQualityLongForm: BUFFER_CAP_S, fastSwitchEnabled: false, bufferPruningInterval: 10, bufferToKeep: 6},
  abr: {useDefaultABRRules: false, autoSwitchBitrate: {video: false, audio: false}, limitBitrateByPortal: false, usePixelRatioInLimitBitrateByPortal: false, initialBitrate: {video: 595}},
  scheduling: {scheduleWhilePaused: true, defaultTimeout: 50, lowLatencyTimeout: 0},
  // 跳过的空洞由下面的 skip-jump 循环立即跳过；dash.js 4.7 在直播模式下会等"空洞那么长"才跳（GapController 的延迟 = 空洞 − 0.1 s），
  // 那样跳过就不能减少延迟，而且它的延迟跳转会和我们的跳转打架，所以关掉 dash.js 自己的跳洞。
  gaps: {jumpGaps: false, jumpLargeGaps: false, enableStallFix: false, smallGapLimit: 1.5, threshold: 0.1, enableSeekFix: true},
  utcSynchronization: {enabled: true, useManifestDateHeaderTimeSource: false, timeBetweenSyncAttempts: 30, defaultTimingSource: {scheme: 'urn:mpeg:dash:utc:http-xsdate:2014', value: '/api/time'}},
  retryAttempts: {MediaSegment: 20}, retryIntervals: {MediaSegment: 500}, fragmentRequestTimeout: 60000}});
// initialize 는 아래 시작 루틴에서 첫 결정(chunk 1) 뒤에 호출한다 (initialBitrate 로 첫 세그먼트 레벨을 맞추기 위해)
function flash(txt, stall) { const f = $('flash'); f.textContent = txt; f.className = 'flash' + (stall ? ' stall' : ''); f.style.display = 'block'; clearTimeout(f._t); f._t = setTimeout(() => f.style.display = 'none', 1500); }
// 이벤트
player.on(dashjs.MediaPlayer.events.FRAGMENT_LOADING_COMPLETED, e => {
  try { const r = e.request; if (r.mediaType === 'video' && r.type === 'MediaSegment') { ev('fragment', {index: r.index, startTime: r.startTime, quality: r.quality, bytes: r.bytesLoaded, ms: (r.requestEndDate - r.requestStartDate)}); gateRelease(); } } catch (x) { logline('fragment handler ' + x); }
});
try { player.on(dashjs.MediaPlayer.events.FRAGMENT_LOADING_ABANDONED, e => { gateRelease(); }); } catch (x) { logline('abandoned subscribe: ' + x); }
// 결정은 세그먼트가 SourceBuffer 에 붙은 뒤 (BYTES_APPENDED_END_FRAGMENT): dash.js 는 이 시점에 다음 요청 스케줄을 다시 시작하므로,
// 여기서 품질을 바꾸면 스케줄러가 한 번만 돌아 '전송 중 다음 세그먼트 선요청' 이 생기지 않는다 (10-05 실기 2차의 no_tentative 45/56 원인)
// 'bytesAppendedEndFragment' 는 dash.js 내부 이벤트라 MediaPlayer.events 에 없다 (undefined 로 on() 을 부르면 스크립트가 죽어 시작이 안 됨 — 10-05 실기 4차) → 문자열로 직접 구독
let lastAppendDecide = -1, lastCompleted = -1;
try {
  player.on('bytesAppendedEndFragment', e => {
    try { if (e && e.mediaType === 'video' && e.segmentType === 'MediaSegment') { lastAppendDecide = lastCompleted; applyQuality(decide('appended')); } } catch (x) { logline('appended handler ' + x); }
  });
} catch (x) { logline('cannot subscribe bytesAppendedEndFragment: ' + x); }
// 안전망: 완료 뒤 400 ms 안에 append 이벤트가 안 오면 완료 기준으로 결정 (이전 방식)
player.on(dashjs.MediaPlayer.events.FRAGMENT_LOADING_COMPLETED, e => {
  try { const r = e.request; if (r.mediaType === 'video' && r.type === 'MediaSegment') { const idx = r.index; lastCompleted = idx;
    setTimeout(() => { if (lastAppendDecide !== idx) { ev('decide_fallback', {index: idx}); applyQuality(decide('completed-fallback')); lastAppendDecide = idx; } }, 400); } } catch (x) {}
});
player.on(dashjs.MediaPlayer.events.QUALITY_CHANGE_RENDERED, e => { if (e.mediaType === 'video') { renderedK = e.newQuality + 1; $('lvl').textContent = renderedK; ev('quality_rendered', {k: renderedK}); } });
player.on(dashjs.MediaPlayer.events.PLAYBACK_STALLED, e => { ev('dash_stalled', {}); });
player.on(dashjs.MediaPlayer.events.BUFFER_EMPTY, e => { ev('buffer_empty', {}); });
player.on(dashjs.MediaPlayer.events.BUFFER_LOADED, e => { ev('buffer_loaded', {}); });
player.on(dashjs.MediaPlayer.events.ERROR, e => { ev('error', {err: JSON.stringify(e.error).slice(0, 300)}); logline('ERROR ' + JSON.stringify(e.error).slice(0, 200)); });
video.addEventListener('waiting', () => { if (!started) return; stallStart = performance.now(); nStalls += 1; ev('stall_start', {}); flash('STALL', true); });
video.addEventListener('playing', () => { if (stallStart !== null) { const d = (performance.now() - stallStart) / 1000; stallSec += d; stallStart = null; ev('stall_end', {dur: d}); $('stalls').textContent = nStalls + ' / ' + stallSec.toFixed(1) + ' s'; } });
video.addEventListener('seeking', () => { lastSeekFrom = video.currentTime; });
video.addEventListener('seeked', () => { ev('seeked', {from: lastSeekFrom, to: video.currentTime}); logline('seek ' + (lastSeekFrom || 0).toFixed(2) + ' → ' + video.currentTime.toFixed(2) + ' (gap jump = skip)'); });
video.addEventListener('ratechange', () => { $('pr').textContent = video.playbackRate.toFixed(2); });
// 跳过 = 服务器跳过第 m 块后，下一段内容提前，缓冲区里留下 η 秒（或几个 η）的空洞。播放头一到空洞就立即跳到下一段的开头，
// 与训练环境一致：被跳过的块不占播放时间，下一播放块在上一块结束后马上开始（已下载完的话）。
let nSkipJumps = 0;
setInterval(() => {
  if (!started || video.seeking) return;
  const b = video.buffered, ct = video.currentTime;
  let cur = -1;
  for (let i = 0; i < b.length; i++) if (ct >= b.start(i) - 0.05 && ct < b.end(i)) { cur = i; break; }
  if (cur >= 0 && ct < b.end(cur) - 0.12) return;                 // 还在当前缓冲段里播放
  for (let i = 0; i < b.length; i++) {
    const gapFrom = cur >= 0 ? b.end(cur) : ct;
    if (b.start(i) > ct + 0.05 && b.start(i) - gapFrom > 0.5) {     // 前方第一段缓冲，中间隔着空洞
      const to = b.start(i) + 0.001;
      ev('skip_jump', {from: ct, to, gap: b.start(i) - gapFrom}); nSkipJumps += 1;
      logline('skip jump ' + ct.toFixed(2) + ' → ' + to.toFixed(2) + ' (gap ' + (b.start(i) - gapFrom).toFixed(2) + ' s)');
      video.currentTime = to;
      break;
    }
  }
}, 50);
// 按段设速度（进入媒体块 m 时）+ 周期采样
setInterval(() => {
  const m = Math.floor(video.currentTime / ETA) + 1;
  const k = qual[m] !== undefined ? qual[m] : renderedK;
  const mbps = (k && bandwidths) ? (bandwidths[k - 1] / 1e6).toFixed(2) + ' Mb/s' : '';
  $('ovlChunk').textContent = 'CHUNK ' + m;
  $('ovlQ').innerHTML = '<span class="lv">LEVEL ' + (k || '–') + '</span>' + (mbps ? ' <small>' + mbps + '</small>' : '');
  $('ovlSpd').innerHTML = '<span class="sp">×' + video.playbackRate.toFixed(2) + '</span>';
  if (!started) return;
  if (plan[m] !== undefined && Math.abs(video.playbackRate - plan[m]) > 1e-6) { video.playbackRate = plan[m]; ev('rate_set', {m, v: plan[m]}); }
}, 50);
setInterval(() => {
  if (!started) return;
  let lat = NaN, buf = NaN; try { lat = player.getCurrentLiveLatency(); buf = player.getBufferLength('video'); } catch (e) {}
  const latOwn = (Date.now() / 1000 + clockOffset - T0) - video.currentTime;
  $('lat').textContent = isFinite(lat) ? lat.toFixed(2) + ' s' : '–'; $('buf').textContent = isFinite(buf) ? buf.toFixed(2) + ' s' : '–';
  $('latown').textContent = isFinite(latOwn) ? latOwn.toFixed(2) + ' s' : '–';
  ev('sample', {lat, buf, m_media: Math.floor(video.currentTime / ETA) + 1, lat_own: latOwn});
}, 500);
async function flushEvents() { if (!evq.length) return; const b = evq; evq = []; try { await fetch('/api/log', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({events: b, session: mySession})}); } catch (e) {} }
setInterval(flushEvents, 1000);
setInterval(async () => {
  try { const s = await (await fetch('/api/status', {cache: 'no-store'})).json(); if (!s.session) return;
    if (mySession && s.session !== mySession) { if (!reloading) { reloading = true; logline('next run started (' + s.session + ') → reloading player'); await flushEvents(); setTimeout(() => location.reload(), 300); } return; }
    $('hdr').textContent = s.session + '  (' + s.snr + ' dB' + (s.viewers > 1 ? ', ' + s.viewers + ' viewers' : '') + ', ' + (s.algo || 'proposed') + ', ' + s.policy + ')' + (s.run_label ? '   —  ' + s.run_label : (s.n_runs > 1 ? '   —  run ' + s.run_idx + ' / ' + s.n_runs : '')); if (s.bandwidths) bandwidths = s.bandwidths;
    const f2 = x => (x === null || x === undefined || !isFinite(x)) ? '–' : (+x).toFixed(2);
    $('m').textContent = s.m + ' / ' + s.M; $('rate').textContent = f2(s.rate_mbps) + ' Mb/s'; $('taus').textContent = f2(s.tau_state) + ' s'; $('taut').textContent = f2(s.tau_true) + ' s';
    $('B').textContent = f2(s.B) + ' s'; $('alg').textContent = s.algo + (s.algo === 'proposed' ? ' (model ' + s.model_snr + ' dB, ' + s.action_mode + ', τ ' + s.tau_mode + ')' : ''); $('mis').textContent = s.mismatch + ' / ' + s.no_tentative;
    if (s.last) $('dec').textContent = s.last.type === 'skip' ? ('m' + s.last.m + ' SKIP') : ('m' + s.last.m + ' k=' + s.last.k + ' v=' + s.last.v);
    const su = s.summary || {}; if (su.n_chunks) $('summ').textContent = su.avg_level.toFixed(2) + ' / ' + su.avg_bitrate_mbps.toFixed(3) + ' Mb/s / ' + su.avg_tau.toFixed(2) + ' s / ' + su.stall_total.toFixed(1) + ' s (' + su.stall_events + ') / ' + su.skip_pct.toFixed(1) + ' %  (' + su.n_chunks + ' chunks)';
    if (s.done && started) { started = false; logline('session finished (' + s.M + ' chunks) — saving'); await flushEvents(); const j = await (await fetch('/api/stop?session=' + encodeURIComponent(mySession))).json();
      logline(j.next ? ('saved; next run ' + j.next + ' starts in a few seconds — the player reloads by itself') : 'saved; batch complete — results on the control page'); if (!j.next) $('sched').textContent = 'batch complete'; }
  } catch (e) {}
}, 500);
// 시작: T0 + t_buf 에 play (모델의 E_0 와 정렬)
(async () => {
  await syncClock();
  const s = await (await fetch('/api/status', {cache: 'no-store'})).json();
  if (!s.session) { $('hdr').textContent = 'no session — start one from the control page'; return; }
  mySession = s.session; T0 = s.T0; DASHJS_ABR = (s.algo === 'dashjs');
  if (s.stopped) { $('hdr').textContent = s.session + ' — finished' + (s.n_runs > 1 ? ' (run ' + s.run_idx + ' / ' + s.n_runs + ')' : '') + '. Start a new batch from the control page.'; return; }
  // chunk 1 결정 → initialBitrate 를 그 레벨에 맞춘 뒤 initialize (dash.js 는 첫 세그먼트를 initialBitrate 이하 최고 표현으로 요청)
  if (DASHJS_ABR) {   // dash.js 自带 ABR：打开自动切换和默认规则
    player.updateSettings({streaming: {abr: {useDefaultABRRules: true, autoSwitchBitrate: {video: true, audio: false}, initialBitrate: {video: -1}}}});
    logline('algo = dashjs: dash.js default ABR chooses the bitrate; speed stays 1.0; no skips');
  } else {
    const d1 = decide('initial');
    if (d1 && !d1.done) { const bw = (s.bandwidths && s.bandwidths[d1.k - 1]) || 0; player.updateSettings({streaming: {abr: {initialBitrate: {video: Math.ceil(bw / 1000) + 1}}}}); }
  }
  player.initialize(video, '/live/live.mpd', false);
  const playAt = T0 + T_BUF;                                   // server time
  const wait = Math.max(0, playAt - (Date.now() / 1000 + clockOffset));
  $('sched').textContent = 'play scheduled at T0 + ' + T_BUF + ' s (in ' + wait.toFixed(1) + ' s); clock offset ' + clockOffset.toFixed(3) + ' s';
  setTimeout(() => { started = true; video.play().catch(e => logline('play() blocked: ' + e + ' — tap Play')); ev('play_start', {planned: playAt}); logline('play'); }, wait * 1000);
})();
$('btnPlay').onclick = () => { started = true; video.play(); };
$('btnStop').onclick = async () => { started = false; await flushEvents(); const j = await (await fetch('/api/stop?abort=1&session=' + encodeURIComponent(mySession))).json(); logline('saved ' + j.session + ' (batch aborted)  model: ' + JSON.stringify(j.model)); };
