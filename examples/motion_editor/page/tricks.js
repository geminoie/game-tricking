'use strict';
// Trick Studio: author, simulate, auto-tune, and save data-driven physics trick programs
// (`assets/tricks/*.trick`) inside the motion editor.

(() => {
  const PHASE_COLORS = ['#1e46aa', '#cc5512', '#2c6b3a', '#8c3b8e', '#9a6b00', '#1c7a7a'];
  const EXIT_KINDS = [
    { name: 'time', label: 'After time (s)', hasHeight: false },
    { name: 'airborne_or', label: 'When airborne (or max s)', hasHeight: false },
    { name: 'grounded_or', label: 'When feet land (or max s)', hasHeight: false },
    { name: 'hand_down_or', label: 'When hands touch (or max s)', hasHeight: false },
    { name: 'inverted_or', label: 'When inverted (or max s)', hasHeight: false },
    { name: 'upright_or', label: 'When upright & falling (or max s)', hasHeight: false },
    { name: 'apex_or', label: 'At jump apex (or max s)', hasHeight: false },
    { name: 'height_below', label: 'Descending below height (m)', hasHeight: true },
  ];
  const PUSH_FIELDS = [
    { key: 'up', label: 'Up velocity', unit: 'm/s', min: -2, max: 6.4, step: 0.05 },
    { key: 'fwd', label: 'Forward velocity', unit: 'm/s', min: -4, max: 6.2, step: 0.05 },
    { key: 'side', label: 'Sideways velocity', unit: 'm/s', min: -4.5, max: 4.5, step: 0.05 },
    { key: 'flip', label: 'Flip spin (+fwd / -back)', unit: 'rad/s', min: -10.5, max: 10.5, step: 0.05 },
    { key: 'twist', label: 'Twist spin (+left)', unit: 'rad/s', min: -9.5, max: 9.5, step: 0.05 },
    { key: 'roll', label: 'Roll / aerial spin', unit: 'rad/s', min: -10.5, max: 10.5, step: 0.05 },
    { key: 'duration', label: 'Contact drive window', unit: 's', min: 0.03, max: 0.14, step: 0.005 },
  ];

  let schema = null;
  let prog = null;
  let sim = null;
  let selectedPhase = 0;
  let mirrorLR = true;
  let playing = true;
  let speed = 1;
  let clock = 0;
  let lastTs = 0;
  let camYaw = 52;
  let camDown = 14;
  let orbitDrag = null;
  let dirty = false;
  let simTimer = null;
  let simSeq = 0;

  const phaseColor = (i) => PHASE_COLORS[i % PHASE_COLORS.length];

  // ---------------------------------------------------------------- .trick parse / serialize

  function parseExit(token) {
    const p = token.split(':');
    if (p[0] === 'height_below') {
      return { kind: 'height_below', height: +(p[1] || 0.6), max: +(p[2] || 0.6) };
    }
    return { kind: p[0] || 'time', height: 0.6, max: +(p[1] || 0.25) };
  }

  function formatExit(ex) {
    if (ex.kind === 'height_below') return `height_below:${ex.height.toFixed(2)}:${ex.max.toFixed(2)}`;
    return `${ex.kind}:${ex.max.toFixed(2)}`;
  }

  function parseTrick(text) {
    const out = {
      id: 'custom_trick',
      title: 'Custom Trick',
      description: '',
      approach: { kind: 'jog', duration: 0.85, arena: 'flat' },
      phases: [],
    };
    for (const raw of text.split('\n')) {
      const line = raw.trim();
      if (!line || line.startsWith('#')) continue;
      const comma = line.indexOf(',');
      if (comma < 0) continue;
      const tag = line.slice(0, comma).trim();
      const rest = line.slice(comma + 1).trim();
      if (tag === 'id') out.id = rest;
      else if (tag === 'title') out.title = rest;
      else if (tag === 'description') out.description = rest;
      else if (tag === 'approach') {
        const parts = rest.split(',').map((s) => s.trim());
        out.approach = { kind: parts[0] || 'jog', duration: +(parts[1] || 0.85), arena: parts[2] || 'flat' };
      } else if (tag === 'phase') {
        const parts = rest.split(',').map((s) => s.trim());
        const ph = {
          name: parts[0] || 'phase',
          exit: { kind: 'time', height: 0.6, max: 0.25 },
          contact: 'none',
          stiffness: 1.0,
          blend: 0.08,
          pelvis_h: null,
          push: null,
          pose: {},
        };
        for (const kv of parts.slice(1)) {
          const eq = kv.indexOf('=');
          if (eq < 0) continue;
          const k = kv.slice(0, eq).trim(), v = kv.slice(eq + 1).trim();
          if (k === 'until') ph.exit = parseExit(v);
          else if (k === 'contact') ph.contact = v;
          else if (k === 'stiffness') ph.stiffness = +v;
          else if (k === 'blend') ph.blend = +v;
          else if (k === 'pelvis_h') ph.pelvis_h = +v;
        }
        out.phases.push(ph);
      } else if (tag === 'push' && out.phases.length) {
        const p = { up: 4.8, fwd: 1.8, side: 0, flip: 0, twist: 0, roll: 0, duration: 0.08 };
        for (const kv of rest.split(',').map((s) => s.trim())) {
          const eq = kv.indexOf('=');
          if (eq < 0) continue;
          p[kv.slice(0, eq).trim()] = +kv.slice(eq + 1).trim();
        }
        out.phases[out.phases.length - 1].push = p;
      } else if (tag === 'pose' && out.phases.length) {
        const pose = out.phases[out.phases.length - 1].pose;
        for (const kv of rest.split(',').map((s) => s.trim())) {
          const eq = kv.indexOf('=');
          if (eq < 0) continue;
          pose[kv.slice(0, eq).trim()] = +kv.slice(eq + 1).trim();
        }
      }
    }
    if (!out.phases.length) {
      out.phases.push({ name: 'phase_1', exit: { kind: 'time', height: 0.6, max: 0.25 }, contact: 'none', stiffness: 1, blend: 0.08, pelvis_h: null, push: null, pose: {} });
    }
    return out;
  }

  function serializeTrick(p) {
    const lines = [
      '# Physics trick program',
      `id,${p.id.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '_') || 'custom_trick'}`,
      `title,${(p.title || p.id).replace(/\n/g, ' ')}`,
    ];
    if (p.description && p.description.trim()) lines.push(`description,${p.description.trim().replace(/\n/g, ' ')}`);
    lines.push(`approach,${p.approach.kind},${(+p.approach.duration).toFixed(2)},${p.approach.arena}`);
    for (const ph of p.phases) {
      let head = `\nphase,${(ph.name || 'phase').replace(/[,\n]/g, ' ')},until=${formatExit(ph.exit)},contact=${ph.contact},stiffness=${(+ph.stiffness).toFixed(2)},blend=${(+ph.blend).toFixed(2)}`;
      if (ph.pelvis_h !== null && ph.pelvis_h !== undefined && !Number.isNaN(+ph.pelvis_h)) {
        head += `,pelvis_h=${(+ph.pelvis_h).toFixed(2)}`;
      }
      lines.push(head);
      if (ph.push) {
        const u = ph.push;
        lines.push(`  push,up=${(+u.up).toFixed(2)},fwd=${(+u.fwd).toFixed(2)},side=${(+u.side).toFixed(2)},flip=${(+u.flip).toFixed(2)},twist=${(+u.twist).toFixed(2)},roll=${(+u.roll).toFixed(2)},duration=${(+u.duration).toFixed(3)}`);
      }
      const joints = (schema ? schema.joints : []).map((j) => j.name);
      const entries = joints.filter((n) => Math.abs(+(ph.pose[n] || 0)) > 0.05).map((n) => `${n}=${(+(ph.pose[n] || 0)).toFixed(1)}`);
      if (entries.length) lines.push(`  pose,${entries.join(',')}`);
    }
    return lines.join('\n') + '\n';
  }

  // ---------------------------------------------------------------- API & simulation

  async function api(url, bodyText) {
    const r = await fetch(url, bodyText === undefined ? {} : {
      method: 'POST',
      headers: { 'Content-Type': 'text/plain; charset=utf-8', 'X-Motion-Editor': '1' },
      body: bodyText,
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    return data;
  }

  function scheduleSim(immediate = false) {
    dirty = true;
    updateSourceAndButtons();
    clearTimeout(simTimer);
    simTimer = setTimeout(runSim, immediate ? 0 : 90);
  }

  async function runSim() {
    if (!prog) return;
    const seq = ++simSeq;
    const text = serializeTrick(prog);
    $('studio-status').textContent = 'Simulating in Rapier...';
    try {
      const res = await api('/api/tricks/play', text);
      if (seq !== simSeq) return;
      sim = res;
      if (clock >= simLength()) clock = 0;
      $('studio-status').textContent = dirty ? 'Unsaved draft — simulated live' : 'Saved & verified';
      renderMetrics();
      renderTimeline();
      drawStudio();
    } catch (e) {
      if (seq !== simSeq) return;
      $('studio-status').textContent = `Error: ${e.message}`;
    }
  }

  async function runAutoTune() {
    if (!prog) return;
    const btn = $('studio-autotune');
    btn.disabled = true;
    $('studio-status').textContent = 'Running physics search (~1-2s)...';
    try {
      const beforeM = sim ? sim.metrics : null;
      const res = await api('/api/tricks/autotune', serializeTrick(prog));
      prog = parseTrick(res.text);
      sim = res;
      dirty = true;
      selectedPhase = Math.min(selectedPhase, prog.phases.length - 1);
      const afterM = res.metrics;
      const summary = afterM.landed_on_feet
        ? `Tuned! Landed cleanly (${Math.round(Math.abs(afterM.total_flip_deg))}° flip, ${Math.round(Math.abs(afterM.total_roll_deg))}° roll, apex ${afterM.apex_height.toFixed(2)} m)`
        : `Search finished (best torso_up=${afterM.final_torso_up.toFixed(2)}). Try adjusting poses or contact.`;
      $('studio-status').textContent = beforeM && !beforeM.landed_on_feet && afterM.landed_on_feet ? `Fixed landing! ${summary}` : summary;
      renderAll();
    } catch (e) {
      $('studio-status').textContent = `Auto-tune failed: ${e.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  async function saveTrick() {
    if (!prog) return;
    $('studio-status').textContent = 'Saving .trick file...';
    try {
      const text = serializeTrick(prog);
      schema = await api('/api/tricks/save', text);
      dirty = false;
      renderList();
      updateSourceAndButtons();
      $('studio-status').textContent = `Saved assets/tricks/${prog.id}.trick`;
    } catch (e) {
      $('studio-status').textContent = `Save failed: ${e.message}`;
    }
  }

  async function deleteTrick() {
    if (!prog) return;
    if (!confirm(`Delete assets/tricks/${prog.id}.trick?`)) return;
    try {
      schema = await api('/api/tricks/delete', prog.id);
      dirty = false;
      if (schema.tricks.length) selectTrick(schema.tricks[0].id);
      else createNewTrick();
    } catch (e) {
      $('studio-status').textContent = `Delete failed: ${e.message}`;
    }
  }

  function selectTrick(id) {
    const found = schema.tricks.find((t) => t.id === id);
    if (!found) return;
    prog = parseTrick(found.text);
    selectedPhase = 0;
    clock = 0;
    dirty = false;
    renderAll();
    runSim();
  }

  function createNewTrick() {
    const used = new Set((schema ? schema.tricks : []).map((t) => t.id));
    let n = 1, id = 'custom_trick';
    while (used.has(id)) id = `custom_trick_${++n}`;
    prog = parseTrick(schema.template);
    prog.id = id;
    prog.title = `Custom Trick ${n > 1 ? n : ''}`.trim();
    selectedPhase = 1;
    clock = 0;
    dirty = true;
    renderAll();
    runSim();
  }

  function cloneCurrentTrick() {
    if (!prog) return;
    const used = new Set((schema ? schema.tricks : []).map((t) => t.id));
    let n = 2, id = `${prog.id}_copy`;
    while (used.has(id)) id = `${prog.id}_${n++}`;
    prog = parseTrick(serializeTrick(prog));
    prog.id = id;
    prog.title = `${prog.title} (Copy)`;
    dirty = true;
    renderAll();
    runSim();
  }

  // ---------------------------------------------------------------- UI rendering

  const simLength = () => (sim && sim.frames.length ? sim.frames.length / 60 : 1);

  function renderAll() {
    renderList();
    renderMeta();
    renderPhaseTabs();
    renderPhaseEditor();
    renderMetrics();
    renderTimeline();
    updateSourceAndButtons();
    drawStudio();
  }

  function renderList() {
    const list = $('studio-list');
    if (!schema) return;
    const btns = schema.tricks.map((t) => {
      const b = document.createElement('button');
      const cur = prog && prog.id === t.id;
      b.setAttribute('aria-current', cur);
      b.innerHTML = `<strong>${escapeHtml(t.title)}</strong><small>${escapeHtml(t.id)}.trick</small>`;
      b.onclick = () => selectTrick(t.id);
      return b;
    });
    if (prog && !schema.tricks.some((t) => t.id === prog.id)) {
      const b = document.createElement('button');
      b.setAttribute('aria-current', 'true');
      b.innerHTML = `<strong>● ${escapeHtml(prog.title || prog.id)}</strong><small>${escapeHtml(prog.id)}.trick (unsaved)</small>`;
      btns.unshift(b);
    }
    list.replaceChildren(...btns);
  }

  function renderMeta() {
    if (!prog) return;
    $('studio-id').value = prog.id;
    $('studio-title').value = prog.title;
    $('studio-desc').value = prog.description;
    $('studio-approach').value = prog.approach.kind;
    $('studio-approach-dur').value = prog.approach.duration;
    $('studio-arena').value = prog.approach.arena;
    $('motion-title').textContent = `Trick Studio · ${prog.title}`;
  }

  function updateSourceAndButtons() {
    if (!prog) return;
    $('studio-source').value = serializeTrick(prog);
    $('studio-save').textContent = dirty ? 'Save .trick *' : 'Save .trick';
  }

  function renderPhaseTabs() {
    const box = $('studio-phase-tabs');
    if (!prog) return;
    selectedPhase = Math.max(0, Math.min(prog.phases.length - 1, selectedPhase));
    const tabs = prog.phases.map((ph, i) => {
      const b = document.createElement('button');
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', i === selectedPhase);
      const dot = document.createElement('span');
      dot.className = 'phase-dot';
      dot.style.background = phaseColor(i);
      b.append(dot, `${i + 1}. ${ph.name}`);
      b.onclick = () => { selectedPhase = i; renderPhaseTabs(); renderPhaseEditor(); };
      return b;
    });
    box.replaceChildren(...tabs);
    $('studio-del-phase').disabled = prog.phases.length <= 1;
    $('studio-move-left').disabled = selectedPhase === 0;
    $('studio-move-right').disabled = selectedPhase >= prog.phases.length - 1;
  }

  function renderPhaseEditor() {
    const root = $('studio-phase-editor');
    if (!prog || !schema) return;
    const ph = prog.phases[selectedPhase];
    root.replaceChildren();

    // Card 1: Timing, Contact, Stiffness
    const c1 = document.createElement('div');
    c1.className = 'studio-card';
    c1.innerHTML = '<h3>Phase mechanics &amp; surface contact</h3>';
    const g1 = document.createElement('div');
    g1.className = 'studio-grid';

    g1.append(
      fieldInput('Phase name', 'text', ph.name, {}, (v) => { ph.name = v.replace(/[,\n]/g, ' ') || 'phase'; renderPhaseTabs(); scheduleSim(); }),
      fieldSelect('Exit condition', EXIT_KINDS.map((e) => [e.name, e.label]), ph.exit.kind, (v) => { ph.exit.kind = v; renderPhaseEditor(); scheduleSim(); }),
      fieldInput(ph.exit.kind === 'time' ? 'Duration (s)' : 'Max time (s)', 'number', ph.exit.max, { min: 0.02, max: 2.5, step: 0.02 }, (v) => { ph.exit.max = Math.max(0.02, Math.min(2.5, +v || 0.2)); scheduleSim(); }),
    );
    if (ph.exit.kind === 'height_below') {
      g1.append(fieldInput('Height below (m)', 'number', ph.exit.height, { min: 0.1, max: 3.0, step: 0.05 }, (v) => { ph.exit.height = Math.max(0.1, Math.min(3.0, +v || 0.6)); scheduleSim(); }));
    }
    g1.append(
      fieldSelect('Contact anchor', schema.contacts.map((c) => [c.name, c.label]), ph.contact, (v) => { ph.contact = v; renderPhaseEditor(); scheduleSim(); }),
      fieldSlider('Muscle stiffness', ph.stiffness, 0.4, 1.8, 0.05, 'x', (v) => { ph.stiffness = v; scheduleSim(); }),
      fieldSlider('Pose blend time', ph.blend, 0.02, 0.35, 0.01, 's', (v) => { ph.blend = v; scheduleSim(); }),
      fieldSlider('Grounded hip height (0 = auto)', ph.pelvis_h === null ? 0 : ph.pelvis_h, 0, 1.02, 0.02, 'm', (v) => { ph.pelvis_h = v < 0.42 ? null : v; scheduleSim(); }),
    );
    c1.append(g1);
    root.append(c1);

    // Card 2: Physics-honest Contact Push / Takeoff Drive
    const c2 = document.createElement('div');
    c2.className = 'studio-card';
    const contactInfo = schema.contacts.find((c) => c.name === ph.contact) || { allows_push: false };
    const head2 = document.createElement('div');
    head2.className = 'studio-pose-head';
    head2.innerHTML = '<h3>Takeoff push &amp; angular momentum</h3>';
    const toggleLbl = document.createElement('label');
    const toggle = document.createElement('input');
    toggle.type = 'checkbox';
    toggle.checked = !!ph.push;
    toggle.onchange = () => {
      ph.push = toggle.checked ? { up: 5.0, fwd: 1.8, side: 0, flip: 6.0, twist: 0, roll: 0, duration: 0.085 } : null;
      renderPhaseEditor();
      scheduleSim(true);
    };
    toggleLbl.append(toggle, ' Enable takeoff push in this phase');
    head2.append(toggleLbl);
    c2.append(head2);

    if (!contactInfo.allows_push) {
      const note = document.createElement('p');
      note.className = 'studio-honesty';
      note.textContent = 'Midair phase (Contact = Air): Rapier strictly conserves angular momentum and ignores external pushes. Switch Contact to a foot, hand, or wall to author a takeoff impulse.';
      c2.append(note);
    }
    if (ph.push) {
      const g2 = document.createElement('div');
      g2.className = 'studio-grid';
      for (const f of PUSH_FIELDS) {
        g2.append(fieldSlider(f.label, ph.push[f.key], f.min, f.max, f.step, f.unit, (v) => {
          ph.push[f.key] = v;
          scheduleSim();
        }, !contactInfo.allows_push));
      }
      c2.append(g2);
    }
    root.append(c2);

    // Card 3: 21-DOF Anatomical Pose Targets
    const c3 = document.createElement('div');
    c3.className = 'studio-card';
    const head3 = document.createElement('div');
    head3.className = 'studio-pose-head';
    head3.innerHTML = '<h3>Target body pose (21 anatomical DOFs)</h3>';
    const mirLbl = document.createElement('label');
    const mirChk = document.createElement('input');
    mirChk.type = 'checkbox';
    mirChk.checked = mirrorLR;
    mirChk.onchange = () => { mirrorLR = mirChk.checked; };
    mirLbl.append(mirChk, ' Mirror Left ↔ Right');
    head3.append(mirLbl);
    c3.append(head3);

    const groupsWrap = document.createElement('div');
    groupsWrap.className = 'studio-pose-groups';
    const groupNames = ['Core & Head', 'Arms', 'Legs'];
    const sliderRefs = {};
    for (const gName of groupNames) {
      const gBox = document.createElement('div');
      gBox.className = 'studio-pose-group';
      gBox.innerHTML = `<h4>${gName}</h4>`;
      for (const j of schema.joints.filter((x) => x.group === gName)) {
        const val = +(ph.pose[j.name] || 0);
        const row = fieldSlider(j.label, val, j.min, j.max, 1, '°', (v) => {
          ph.pose[j.name] = v;
          if (mirrorLR && /^[lr]_/.test(j.name)) {
            const other = (j.name[0] === 'l' ? 'r' : 'l') + j.name.slice(1);
            ph.pose[other] = v;
            if (sliderRefs[other]) {
              sliderRefs[other].input.value = v;
              sliderRefs[other].out.textContent = `${v.toFixed(0)}°`;
            }
          }
          scheduleSim();
        });
        sliderRefs[j.name] = { input: row.querySelector('input'), out: row.querySelector('output') };
        gBox.append(row);
      }
      groupsWrap.append(gBox);
    }
    c3.append(groupsWrap);
    root.append(c3);
  }

  function renderMetrics() {
    if (!sim) return;
    const m = sim.metrics;
    const verdict = $('studio-verdict');
    verdict.className = `badge ${m.landed_on_feet ? 'SAME' : 'BROKEN'}`;
    verdict.textContent = m.landed_on_feet ? 'LANDED CLEANLY' : (m.fell ? 'FELL' : 'UNSTABLE');

    const flags = [];
    if (!m.hand_touched) flags.push(['No hands touched', 'good']);
    else flags.push(['Hands touched', '']);
    if (m.push_blocked_count > 0) flags.push([`${m.push_blocked_count} midair push blocked`, 'bad']);
    $('studio-flags').replaceChildren(...flags.map(([text, cls]) => {
      const s = document.createElement('span');
      s.className = `studio-pill ${cls}`;
      s.textContent = text;
      return s;
    }));

    const rows = [
      ['Apex height', `${m.apex_height.toFixed(2)} m`],
      ['Air time', `${m.air_time.toFixed(2)} s`],
      ['Flip rotation', `${m.total_flip_deg.toFixed(0)}°`],
      ['Roll / aerial', `${m.total_roll_deg.toFixed(0)}°`],
      ['Twist rotation', `${m.total_twist_deg.toFixed(0)}°`],
      ['Min head clearance', `${m.min_head_clearance.toFixed(2)} m`],
      ['Landing uprightness', `${(m.final_torso_up * 100).toFixed(0)}%`],
    ];
    $('studio-metrics').innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
  }

  function renderTimeline() {
    const bar = $('studio-timeline');
    if (!sim || !sim.frames.length) return;
    const total = sim.frames.length;
    const segs = [];
    let cur = { pi: sim.frames[0].pi, pn: sim.frames[0].pn, start: 0, len: 1 };
    for (let i = 1; i < total; i++) {
      const f = sim.frames[i];
      if (f.pi === cur.pi) cur.len++;
      else { segs.push(cur); cur = { pi: f.pi, pn: f.pn, start: i, len: 1 }; }
    }
    segs.push(cur);
    bar.replaceChildren(...segs.map((s) => {
      const el = document.createElement('div');
      el.className = 'seg';
      el.style.width = `${(s.len / total) * 100}%`;
      el.style.background = s.pi === null ? '#c7c1b4' : phaseColor(s.pi);
      el.title = s.pn ? `${s.pn} (${(s.len / 60).toFixed(2)} s)` : `approach / settle (${(s.len / 60).toFixed(2)} s)`;
      el.onclick = () => {
        playing = false;
        $('studio-play').textContent = 'Play';
        clock = (s.start + s.len * 0.3) / 60;
        if (s.pi !== null) { selectedPhase = s.pi; renderPhaseTabs(); renderPhaseEditor(); }
        drawStudio();
      };
      return el;
    }));
  }

  // ---------------------------------------------------------------- 3D canvas rendering

  function drawStudio() {
    const canvas = $('studio-stage');
    if (!canvas || $('studio').hidden) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    const w = canvas.clientWidth || 640, h = canvas.clientHeight || 420;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (!sim || !sim.frames.length) {
      ctx.fillStyle = '#6a655a';
      ctx.font = '14px system-ui, sans-serif';
      ctx.fillText('Simulating trick in Rapier...', 20, 36);
      return;
    }

    const totalS = simLength();
    const t = Math.max(0, Math.min(totalS - 1 / 60, clock));
    const idx = Math.min(sim.frames.length - 1, Math.floor(t * 60));
    const f = sim.frames[idx];
    $('studio-scrub').value = t / totalS;
    $('studio-moment').textContent = `${t.toFixed(2)} s / ${totalS.toFixed(2)} s`;
    $('studio-phase-overlay').textContent = f.pn
      ? `Phase ${f.pi + 1}: ${f.pn} · ${prog.phases[f.pi] ? prog.phases[f.pi].contact : ''}`
      : (t < sim.metrics.trick_start_s ? `Approach (${prog.approach.kind})` : 'Landing & recovery');

    const ppm = Math.min(w, h) * 0.31;
    const cx = w * 0.5, floorY = h * 0.80;
    const a = (camYaw * Math.PI) / 180, d = (camDown * Math.PI) / 180;
    const right = [Math.cos(a), 0, -Math.sin(a)];
    const toward = [Math.sin(a), 0, Math.cos(a)];
    const center = [f.p[0] / 1000, 0, f.p[2] / 1000];
    const proj = (pt) => {
      const q = [pt[0] - center[0], pt[1], pt[2] - center[2]];
      const near = q[0] * toward[0] + q[2] * toward[2];
      return [
        cx + (q[0] * right[0] + q[2] * right[2]) * ppm,
        floorY - (q[1] * Math.cos(d) - near * Math.sin(d)) * ppm,
        near * Math.cos(d) + q[1] * Math.sin(d),
      ];
    };

    // Floor grid
    ctx.strokeStyle = '#d3cec2';
    ctx.lineWidth = 1;
    const gx = Math.round(center[0]), gz = Math.round(center[2]);
    for (let k = -5; k <= 5; k++) {
      line3(ctx, proj([gx + k, 0, gz - 5]), proj([gx + k, 0, gz + 5]));
      line3(ctx, proj([gx - 5, 0, gz + k]), proj([gx + 5, 0, gz + k]));
    }

    // Arena obstacle blocks (Wall / Crate)
    const EDGES = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
    ctx.strokeStyle = '#6a655a';
    ctx.lineWidth = 1.5;
    for (const b of sim.blocks || []) {
      const c = (i) => proj([b[3 * i] / 1000, b[3 * i + 1] / 1000, b[3 * i + 2] / 1000]);
      for (const [u, v] of EDGES) line3(ctx, c(u), c(v));
    }

    // Ballistic pelvis trajectory colored by phase
    ctx.lineWidth = 2.2;
    for (let i = 1; i < sim.frames.length; i++) {
      const prev = sim.frames[i - 1], cur = sim.frames[i];
      ctx.strokeStyle = cur.pi === null ? 'rgba(138, 132, 120, 0.45)' : phaseColor(cur.pi);
      line3(ctx, proj([prev.p[0] / 1000, prev.p[1] / 1000, prev.p[2] / 1000]), proj([cur.p[0] / 1000, cur.p[1] / 1000, cur.p[2] / 1000]));
    }

    // Takeoff launch velocity ray arrow
    if (sim.launch) {
      const [lx, ly, lz, vx, vy, vz] = sim.launch;
      const p0 = proj([lx, ly, lz]);
      const p1 = proj([lx + vx * 0.16, ly + vy * 0.16, lz + vz * 0.16]);
      ctx.strokeStyle = '#2c6b3a';
      ctx.lineWidth = 2.5;
      line3(ctx, p0, p1);
      ctx.fillStyle = '#2c6b3a';
      ctx.beginPath();
      ctx.arc(p1[0], p1[1], 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Articulated 21-bone skeleton (matching play.js bone order)
    const jp = (b) => proj([f.j[3 * b] / 1000, f.j[3 * b + 1] / 1000, f.j[3 * b + 2] / 1000]);
    const drawChain = (bones, color, lw) => {
      ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineCap = ctx.lineJoin = 'round';
      ctx.beginPath();
      bones.forEach((b, i) => { const q = jp(b); ctx[i ? 'lineTo' : 'moveTo'](q[0], q[1]); });
      ctx.stroke();
    };
    const drawSide = (left, color) => {
      const arm = left ? [2, 6, 7, 8] : [2, 10, 11, 12];
      const leg = left ? [13, 14, 15, 16] : [17, 18, 19, 20];
      drawChain(arm, color, 4.5);
      drawChain(leg, color, 5.2);
      if (f.down[left ? 0 : 1]) {
        const toe = jp(left ? 16 : 20);
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(toe[0], toe[1], 4.5, 0, Math.PI * 2); ctx.fill();
      }
    };
    const rNearer = jp(17)[2] >= jp(13)[2];
    const col = { near: '#cc5512', far: '#e6a56e', mid: '#8f3f13' };
    if (rNearer) drawSide(true, col.far); else drawSide(false, col.near);
    drawChain([13, 0, 17], col.mid, 5);
    drawChain([0, 1, 2, 3, 4], col.mid, 5.5);
    // Head circle
    const n3 = [f.j[9] / 1000, f.j[10] / 1000, f.j[11] / 1000];
    const h3 = [f.j[12] / 1000, f.j[13] / 1000, f.j[14] / 1000];
    const dlen = Math.hypot(h3[0] - n3[0], h3[1] - n3[1], h3[2] - n3[2]) || 1;
    const hTop = proj([h3[0] + ((h3[0] - n3[0]) / dlen) * 0.1, h3[1] + ((h3[1] - n3[1]) / dlen) * 0.1, h3[2] + ((h3[2] - n3[2]) / dlen) * 0.1]);
    ctx.strokeStyle = col.mid; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(hTop[0], hTop[1], 0.11 * ppm, 0, Math.PI * 2); ctx.stroke();
    if (rNearer) drawSide(false, col.near); else drawSide(true, col.far);
  }

  function line3(ctx, a, b) {
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }

  // ---------------------------------------------------------------- DOM helpers

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function fieldInput(label, type, val, attrs, onChange) {
    const wrap = document.createElement('label');
    wrap.className = 'studio-field';
    wrap.textContent = label;
    const inp = document.createElement('input');
    inp.type = type;
    inp.value = val;
    Object.assign(inp, attrs);
    inp.oninput = () => onChange(inp.value);
    wrap.append(inp);
    return wrap;
  }

  function fieldSelect(label, options, val, onChange) {
    const wrap = document.createElement('label');
    wrap.className = 'studio-field';
    wrap.textContent = label;
    const sel = document.createElement('select');
    for (const [value, text] of options) {
      sel.append(Object.assign(document.createElement('option'), { value, textContent: text }));
    }
    sel.value = val;
    sel.onchange = () => onChange(sel.value);
    wrap.append(sel);
    return wrap;
  }

  function fieldSlider(label, val, min, max, step, unit, onChange, disabled = false) {
    const wrap = document.createElement('label');
    wrap.className = 'studio-slider';
    const title = document.createElement('span');
    title.textContent = label;
    const out = document.createElement('output');
    const fmt = (x) => (step >= 1 ? `${Math.round(x)}${unit}` : `${(+x).toFixed(step < 0.01 ? 3 : 2)} ${unit}`);
    out.textContent = fmt(val);
    const inp = document.createElement('input');
    inp.type = 'range';
    inp.min = min; inp.max = max; inp.step = step; inp.value = val;
    inp.disabled = disabled;
    inp.oninput = () => { out.textContent = fmt(+inp.value); onChange(+inp.value); };
    wrap.append(title, out, inp);
    return wrap;
  }

  // ---------------------------------------------------------------- view switching & wiring

  function openStudio(open) {
    $('studio').hidden = !open;
    $('editor').hidden = open;
    $('check').hidden = true;
    $('back').hidden = !open;
    $('show-studio').hidden = open;
    $('show-check').hidden = open;
    $('undo').hidden = open;
    $('redo').hidden = open;
    $('save').hidden = open;
    if (open) {
      $('motion-title').hidden = false;
      scrollTo(0, 0);
      loadStudio();
    } else {
      refresh();
    }
  }

  async function loadStudio() {
    if (!schema) {
      schema = await api('/api/tricks');
      $('studio-approach').replaceChildren(...schema.approaches.map((a) => Object.assign(document.createElement('option'), { value: a, textContent: a })));
      $('studio-arena').replaceChildren(...schema.arenas.map((a) => Object.assign(document.createElement('option'), { value: a, textContent: a })));
      if (schema.tricks.length) selectTrick(schema.tricks[0].id);
      else createNewTrick();
    } else {
      renderAll();
    }
  }

  function wireStudio() {
    $('show-studio').addEventListener('click', () => openStudio(true));
    $('back').addEventListener('click', () => {
      if (!$('studio').hidden) openStudio(false);
    });
    $('studio-new').onclick = createNewTrick;
    $('studio-clone').onclick = cloneCurrentTrick;
    $('studio-delete').onclick = deleteTrick;
    $('studio-autotune').onclick = runAutoTune;
    $('studio-save').onclick = saveTrick;
    $('studio-play').onclick = () => { playing = !playing; $('studio-play').textContent = playing ? 'Pause' : 'Play'; };
    for (const b of $('studio-speeds').children) {
      b.onclick = () => {
        speed = +b.dataset.speed;
        for (const o of $('studio-speeds').children) o.setAttribute('aria-pressed', o === b);
      };
    }
    const VIEW_PRESETS = { side: [90, 8], threeq: [52, 14], front: [0, 10], back: [180, 10] };
    for (const b of $('studio-views').children) {
      b.onclick = () => {
        [camYaw, camDown] = VIEW_PRESETS[b.dataset.view] || [52, 14];
        for (const o of $('studio-views').children) o.setAttribute('aria-pressed', o === b);
        drawStudio();
      };
    }
    $('studio-scrub').oninput = () => {
      playing = false;
      $('studio-play').textContent = 'Play';
      clock = +$('studio-scrub').value * simLength();
      drawStudio();
    };
    $('studio-add-phase').onclick = () => {
      if (!prog) return;
      prog.phases.push({ name: `phase_${prog.phases.length + 1}`, exit: { kind: 'time', height: 0.6, max: 0.25 }, contact: 'none', stiffness: 1, blend: 0.08, pelvis_h: null, push: null, pose: {} });
      selectedPhase = prog.phases.length - 1;
      renderPhaseTabs(); renderPhaseEditor(); scheduleSim(true);
    };
    $('studio-dup-phase').onclick = () => {
      if (!prog) return;
      const copy = JSON.parse(JSON.stringify(prog.phases[selectedPhase]));
      copy.name = `${copy.name}_2`;
      prog.phases.splice(selectedPhase + 1, 0, copy);
      selectedPhase++;
      renderPhaseTabs(); renderPhaseEditor(); scheduleSim(true);
    };
    $('studio-move-left').onclick = () => {
      if (!prog || selectedPhase <= 0) return;
      const tmp = prog.phases[selectedPhase - 1];
      prog.phases[selectedPhase - 1] = prog.phases[selectedPhase];
      prog.phases[selectedPhase] = tmp;
      selectedPhase--;
      renderPhaseTabs(); renderPhaseEditor(); scheduleSim(true);
    };
    $('studio-move-right').onclick = () => {
      if (!prog || selectedPhase >= prog.phases.length - 1) return;
      const tmp = prog.phases[selectedPhase + 1];
      prog.phases[selectedPhase + 1] = prog.phases[selectedPhase];
      prog.phases[selectedPhase] = tmp;
      selectedPhase++;
      renderPhaseTabs(); renderPhaseEditor(); scheduleSim(true);
    };
    $('studio-del-phase').onclick = () => {
      if (!prog || prog.phases.length <= 1) return;
      prog.phases.splice(selectedPhase, 1);
      selectedPhase = Math.max(0, selectedPhase - 1);
      renderPhaseTabs(); renderPhaseEditor(); scheduleSim(true);
    };

    $('studio-id').oninput = () => { prog.id = $('studio-id').value; renderList(); scheduleSim(); };
    $('studio-title').oninput = () => { prog.title = $('studio-title').value; renderList(); $('motion-title').textContent = `Trick Studio · ${prog.title}`; scheduleSim(); };
    $('studio-desc').oninput = () => { prog.description = $('studio-desc').value; scheduleSim(); };
    $('studio-approach').onchange = () => { prog.approach.kind = $('studio-approach').value; scheduleSim(true); };
    $('studio-approach-dur').onchange = () => { prog.approach.duration = Math.max(0.1, Math.min(3, +$('studio-approach-dur').value || 0.85)); scheduleSim(true); };
    $('studio-arena').onchange = () => { prog.approach.arena = $('studio-arena').value; scheduleSim(true); };
    $('studio-apply-source').onclick = () => {
      try {
        prog = parseTrick($('studio-source').value);
        selectedPhase = Math.min(selectedPhase, prog.phases.length - 1);
        renderAll();
        scheduleSim(true);
      } catch (e) {
        $('studio-status').textContent = `Parse error: ${e.message}`;
      }
    };

    const stg = $('studio-stage');
    stg.onpointerdown = (e) => { stg.setPointerCapture(e.pointerId); orbitDrag = { x: e.clientX, y: e.clientY, yaw: camYaw, down: camDown }; };
    stg.onpointermove = (e) => {
      if (!orbitDrag) return;
      camYaw = orbitDrag.yaw - (e.clientX - orbitDrag.x) * 0.5;
      camDown = Math.max(0, Math.min(75, orbitDrag.down + (e.clientY - orbitDrag.y) * 0.35));
      drawStudio();
    };
    stg.onpointerup = stg.onpointercancel = () => { orbitDrag = null; };

    function loop(ts) {
      const dt = Math.min(0.1, (ts - lastTs) / 1000);
      lastTs = ts;
      if (!$('studio').hidden && playing && sim && sim.frames.length) {
        clock = (clock + dt * speed) % simLength();
        drawStudio();
      }
      requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);
  }

  window.addEventListener('load', () => {
    wireStudio();
    if (location.hash === '#studio') openStudio(true);
  });
})();
