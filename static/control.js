const $ = id => document.getElementById(id);
$('start').onclick = async () => {
  const sv = document.querySelector('input[name=snr]:checked').value;
  const b = {algo: document.querySelector('input[name=algo]:checked').value, snr: (sv === 'all' ? 'all' : +sv), model: $('model').value,
             action_mode: document.querySelector('input[name=am]:checked').value, viewers: +$('viewers').value,
             channel_seed: +$('chseed').value, policy_seed: +$('polseed').value, n_runs: +$('nruns').value};
  $('start').disabled = true;
  const r = await fetch('/api/start', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)});
  const j = await r.json();
  $('out').textContent = JSON.stringify(j, null, 1);
  if (j.session) setTimeout(() => { location.href = '/player'; }, 300); else $('start').disabled = false;
};
$('abort').onclick = async () => { const j = await (await fetch('/api/stop?abort=1')).json(); $('out').textContent = JSON.stringify({aborted: j.session || j.error, batch: j.batch}, null, 1); };
const f = (x, d) => (x === null || x === undefined || !isFinite(x)) ? '–' : (+x).toFixed(d);
async function poll() {
  try {
    const b = await (await fetch('/api/batch', {cache: 'no-store'})).json();
    if (!b || !b.id) { $('batch').textContent = 'no batch yet'; return; }
    const snrs = b.snrs || [b.snr]; const total = b.n_total || b.n_runs;
    let h = '<div><b>' + b.id + '</b> — ' + b.algo + (b.algo === 'proposed' ? ' (model ' + b.model + ', ' + b.action_mode + ')' : '') + ', SNR ' + snrs.join('/') + ' dB' + (b.viewers > 1 ? ', ' + b.viewers + ' viewers' : '') +
            ' × ' + b.n_runs + ' run(s) = ' + total + ' sessions, seeds ' + b.seed0 + '–' + (b.seed0 + b.n_runs - 1) +
            (b.done ? (b.aborted ? ' — <b>aborted</b>' : ' — <b>complete</b>') : (' — running ' + (b.current_label || ('run ' + b.n_started + ' / ' + total)))) + '</div>';
    const row = (c) => '<td>' + f(c.avg_level, 2) + '</td><td>' + f(c.avg_bitrate_mbps, 3) + '</td><td>' + f(c.avg_tau, 2) + '</td><td>' + f(c.final_tau, 2) + '</td><td>' + f(c.stall_total, 1) +
                      '</td><td>' + f(100 * c.stall_rate, 1) + '</td><td>' + f(c.skip_pct, 1) + '</td><td>' + f(c.avg_speed, 3) + '</td>';
    h += '<table><tr><th>run</th><th>SNR</th><th>seed</th><th>chunks</th><th>level</th><th>Mbps</th><th>mean τ (s)</th><th>final τ (s)</th><th>stall (s)</th><th>stall %</th><th>skip %</th><th>speed</th><th>player stalls</th><th>dash.js latency (s)</th></tr>';
    for (const r of b.runs) h += '<tr><td>' + r.run + (r.complete ? '' : ' (partial)') + '</td><td>' + r.snr + '</td><td>' + r.channel_seed + '</td><td>' + r.n_chunks + '</td>' + row(r) +
                                 '<td>' + (r.player ? (r.player.stalls + ' / ' + f(r.player.stall_s, 1) + ' s') : '–') + '</td><td>' + (r.player ? f(r.player.lat_mean, 2) : '–') + '</td></tr>';
    const meanRow = (label, m, s) => '<tr><td colspan="4"><b>' + label + '</b> (' + m.n + ' complete)</td><td>' + f(m.avg_level, 2) + ' ± ' + f(s.avg_level, 2) + '</td><td>' + f(m.avg_bitrate_mbps, 3) +
                                     '</td><td>' + f(m.avg_tau, 2) + ' ± ' + f(s.avg_tau, 2) + '</td><td>' + f(m.final_tau, 2) + '</td><td>' + f(m.stall_total, 1) + ' ± ' + f(s.stall_total, 1) + '</td><td>' + f(100 * m.stall_rate, 1) +
                                     '</td><td>' + f(m.skip_pct, 1) + '</td><td>' + f(m.avg_speed, 3) + '</td><td></td><td></td></tr>';
    if (b.per_snr && snrs.length > 1) for (const sn of snrs) { const q = b.per_snr[String(sn)]; if (q && q.mean && q.mean.n) h += meanRow(sn + ' dB mean ± sd', q.mean, q.std); }
    if (b.mean && b.mean.n && snrs.length === 1) h += meanRow('mean ± sd', b.mean, b.std);
    h += '</table>' + (b.dir ? '<div>folder: ' + b.dir + '</div>' : '');
    $('batch').innerHTML = h;
  } catch (e) { $('batch').textContent = 'status unavailable: ' + e; }
}
poll(); setInterval(poll, 2000);
