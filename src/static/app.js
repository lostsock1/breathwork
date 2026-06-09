/* Breathwork session viewer — vanilla JS single-page app.
 *
 * Two views: session index (#/) and session detail (#/session/N).
 * On the session detail view, an <audio> element drives all real-time
 * state. The timeline + now-panel update from `requestAnimationFrame`
 * while playing, falling back to `timeupdate` while paused.
 */

"use strict";

// ── Constants ────────────────────────────────────────────────────────

const SECTION_TYPES = [
  "intro",
  "technique_description",
  "round_active",
  "round_retention",
  "round_exhale",
  "post_hold_rest",
  "round_recovery_breath",
  "transition",
  "closing",
];

const SECTION_LABEL = {
  intro: "Intro",
  technique_description: "Technique",
  round_active: "Active",
  round_retention: "Retention",
  round_exhale: "Sigh",
  post_hold_rest: "Rest",
  round_recovery_breath: "Recovery",
  transition: "Transition",
  closing: "Closing",
};

const SECTION_COLOR = {
  intro: "#06b6d4",
  technique_description: "#0ea5e9",
  round_active: "#f97316",
  round_retention: "#6366f1",
  round_exhale: "#facc15",
  post_hold_rest: "#94a3b8",
  round_recovery_breath: "#10b981",
  transition: "#64748b",
  closing: "#14b8a6",
};

const FLAG_COLOR = {
  match: "#10b981",
  marginal: "#facc15",
  mismatch: "#ef4444",
  no_audio_evidence: "#64748b",
};

const TIMELINE_VB_WIDTH = 1000;

// ── Bootstrap ────────────────────────────────────────────────────────

document.addEventListener("DOMContentLoaded", () => {
  const root = document.getElementById("app");
  const app = new App(root);
  app.route();
  window.addEventListener("hashchange", () => app.route());
});

// ── App router ──────────────────────────────────────────────────────

class App {
  constructor(root) {
    this.root = root;
    this.view = null;
  }

  async route() {
    if (this.view && this.view.destroy) this.view.destroy();
    this.view = null;

    const hash = window.location.hash || "#/";
    const m = hash.match(/^#\/session\/(\d+)/);
    try {
      if (m) {
        this.view = new SessionView(this.root, parseInt(m[1], 10));
      } else {
        this.view = new IndexView(this.root);
      }
      await this.view.mount();
    } catch (err) {
      console.error(err);
      this.root.innerHTML = `<div class="error">${escapeHTML(err.message || String(err))}</div>`;
    }
  }
}

// ── Index view ──────────────────────────────────────────────────────

class IndexView {
  constructor(root) {
    this.root = root;
    this.progress = null;
    this.pollTimer = null;
  }

  async mount() {
    await this.loadSessions();
    this.pollIngestStatus(); // check if ingest is already running
  }

  destroy() {
    if (this.pollTimer) clearTimeout(this.pollTimer);
    this.pollTimer = null;
  }

  async loadSessions() {
    const res = await fetch("/api/sessions");
    if (!res.ok) throw new Error("could not load sessions");
    const sessions = await res.json();
    this.render(sessions);
  }

  render(sessions) {
    let items;
    if (!sessions.length) {
      items = `<div class="index__empty">
        No sessions yet. Drop <code>.mp3</code> + <code>.vtt</code> files into <code>clips/</code> and click Import.
      </div>`;
    } else {
      items = `<ul class="index__list">${sessions.map((s) => `
        <li class="index__item" id="session-${s.id}">
          <a href="#/session/${s.id}" class="index__item-link">
            <span class="index__item-name">${escapeHTML(s.technique_name || s.basename)}</span>
            <span class="index__item-sub">
              <span>${escapeHTML(s.basename)}</span>
              <span>${escapeHTML(s.technique_family || "")}</span>
              <span>${escapeHTML(s.intent || "")}</span>
              <span>${formatDuration(s.duration_seconds || 0)}</span>
              <span>${Math.round((s.llm_confidence || 0) * 100)}% confident</span>
            </span>
          </a>
          <div class="index__actions-session">
            <button class="btn btn--sm btn--reanalyze" data-sid="${s.id}" data-basename="${escapeHTML(s.basename)}" title="Re-analyze">&#x21bb; Re-analyze</button>
            <button class="btn btn--sm btn--delete" data-sid="${s.id}" title="Delete session">&times;</button>
          </div>
        </li>
      `).join("")}</ul>`;
    }

    this.root.innerHTML = `
      <div class="index">
<div class="index__toolbar">
           <div class="index__title">Breathwork — ${sessions.length} session${sessions.length === 1 ? "" : "s"}</div>
           <div class="index__actions">
             <label class="index__workers-label">Workers
               <input type="range" id="workersSlider" min="1" max="8" value="4" class="index__workers-slider">
               <span id="workersValue" class="index__workers-value">4</span>
             </label>
             <button class="btn btn--primary" id="importBtn">Import clips</button>
             <button class="btn" id="forceImportBtn">Force re-import</button>
           </div>
         </div>
        ${items}
        <div class="progress" id="progressPanel" style="display:none"></div>
      </div>`;

    // Bind import buttons + workers slider
    const importBtn = this.root.querySelector("#importBtn");
    const forceBtn = this.root.querySelector("#forceImportBtn");
    const slider = this.root.querySelector("#workersSlider");
    const sliderVal = this.root.querySelector("#workersValue");
    if (slider) slider.addEventListener("input", () => {
      if (sliderVal) sliderVal.textContent = slider.value;
    });
    if (importBtn) importBtn.addEventListener("click", () => this.startIngest(false));
    if (forceBtn) forceBtn.addEventListener("click", () => this.startIngest(true));

    // Bind action buttons per session
    this.root.querySelectorAll(".btn--reanalyze").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.reanalyzeSession(parseInt(btn.dataset.sid, 10), btn.dataset.basename);
      });
    });
    this.root.querySelectorAll(".btn--delete").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        this.deleteSession(parseInt(btn.dataset.sid, 10));
      });
    });
  }

  // ── Ingest ─────────────────────────────────────────────────

  async startIngest(force) {
    const importBtn = this.root.querySelector("#importBtn");
    const forceBtn = this.root.querySelector("#forceImportBtn");
    const slider = this.root.querySelector("#workersSlider");
    const maxWorkers = slider ? parseInt(slider.value, 10) : 4;
    this._enableButtons(false);

    try {
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force, max_workers: maxWorkers }),
      });
      const data = await res.json();
      if (!data.ok) {
        alert(data.error || "Could not start ingest");
        this._enableButtons(true);
        return;
      }
      this.showProgress();
      this.pollIngestStatus();
    } catch (err) {
      alert("Ingest request failed: " + (err.message || String(err)));
      this._enableButtons(true);
    }
  }

  pollIngestStatus() {
    if (this.pollTimer) clearTimeout(this.pollTimer);
    fetch("/api/ingest/status")
      .then(r => r.json())
      .then(status => {
        if (status.running || status.stage === "done" || status.stage === "error") {
          this.showProgress();
        }
        this.renderProgress(status);
        if (status.running) {
          this.pollTimer = setTimeout(() => this.pollIngestStatus(), 800);
        } else if (status.stage === "done" || status.stage === "error") {
          // Refresh session list after a short delay
          setTimeout(() => {
            this.loadSessions();
            this.hideProgress();
            this._enableButtons(true);
          }, 500);
        }
      })
      .catch(() => {
        // Server may not support ingest — just ignore
        this.hideProgress();
      });
  }

  showProgress() {
    const panel = this.root.querySelector("#progressPanel");
    if (panel) panel.style.display = "block";
  }

  hideProgress() {
    const panel = this.root.querySelector("#progressPanel");
    if (panel) panel.style.display = "none";
  }

  _enableButtons(enabled) {
    const importBtn = this.root.querySelector("#importBtn");
    const forceBtn = this.root.querySelector("#forceImportBtn");
    const slider = this.root.querySelector("#workersSlider");
    if (importBtn) importBtn.disabled = !enabled;
    if (forceBtn) forceBtn.disabled = !enabled;
    if (slider) slider.disabled = !enabled;
  }

  async abortIngest() {
    try {
      const res = await fetch("/api/ingest/abort", { method: "POST" });
      const data = await res.json();
      if (!data.ok) alert(data.error || "Could not abort");
    } catch (err) {
      alert("Abort request failed: " + (err.message || String(err)));
    }
  }

  renderProgress(s) {
    const panel = this.root.querySelector("#progressPanel");
    if (!panel) return;

    const stageLabel = {
      scanning: "Scanning",
      loading: "Reading transcript",
      audio: "Decoding audio",
      llm: "LLM analysis",
      cycles: "Breath detection",
      validate: "Cross-validation",
      persist: "Writing DB",
      rhythm: "Rhythm metrics",
      done: "Done ✓",
      error: "Error ✗",
      idle: "",
      starting: "Starting",
    };

    const pairStageIcon = {
      pending:   "⏳",
      audio:     "🔊",
      llm:       "🤖",
      analyze:   "🔍",
      persist:   "💾",
      done:      "✅",
      failed:    "❌",
      skipped:   "⏭️",
    };

    const total = s.total_pairs || 0;
    const done = s.processed + s.skipped + s.failed;
    const pct = total > 0 ? Math.round((done / total) * 100) : 0;
    const isRunning = s.running || ["scanning","loading","audio","llm","cycles","validate","persist","rhythm","starting"].includes(s.stage);
    const barClass = isRunning ? "progress__bar--active" : (s.stage === "error" ? "progress__bar--error" : "progress__bar--done");

    // Per-pair progress rows
    const pairsHTML = (s.pairs && s.pairs.length > 0)
      ? `<div class="progress__pairs">
           ${s.pairs.map(p => {
             const icon = pairStageIcon[p.stage] || "⏳";
             const cls = p.stage === "done" ? "progress__pair--done"
               : p.stage === "failed" ? "progress__pair--failed"
               : p.stage === "skipped" ? "progress__pair--skipped"
               : "progress__pair--active";
             const shortName = p.basename.length > 50 ? p.basename.slice(0, 47) + "…" : p.basename;
             return `<div class="progress__pair ${cls}">
               <span class="progress__pair-icon">${icon}</span>
               <span class="progress__pair-name">${escapeHTML(shortName)}</span>
               <span class="progress__pair-stage">${p.stage}</span>
               ${p.error ? `<span class="progress__pair-error">${escapeHTML(p.error.length > 60 ? p.error.slice(0,57)+"…" : p.error)}</span>` : ""}
             </div>`;
           }).join("")}
         </div>`
      : "";

    // Summary counts
    const countsHTML = total > 0
      ? `<span class="progress__count progress__count--ok">${s.processed} done</span>
         <span class="progress__count progress__count--skip">${s.skipped} skip</span>
         ${s.failed > 0 ? `<span class="progress__count progress__count--fail">${s.failed} fail</span>` : ""}`
      : "";

    panel.style.display = "block";
    panel.innerHTML = `
      <div class="progress__header">
        <span class="progress__stage ${isRunning ? "progress__stage--active" : ""}">
          ${stageLabel[s.stage] || s.stage}
        </span>
        <span class="progress__counts">
          ${countsHTML}
          ${s.elapsed_seconds ? `<span class="progress__eta">${fmtElapsed(s.elapsed_seconds)}</span>` : ""}
          ${s.max_workers ? `<span class="progress__workers">×${s.max_workers}</span>` : ""}
        </span>
        ${!s.running && s.stage !== "idle"
          ? `<button class="progress__close" id="progressClose">&times;</button>`
          : ""}
        ${s.running
          ? `<button class="btn btn--sm btn--abort" id="abortBtn">Abort</button>`
          : ""}
      </div>
      <div class="progress__track">
        <div class="progress__bar ${barClass}"
             style="width:${total > 0 ? pct : (isRunning ? '30%' : '0%')}">
          ${total > 0 ? `<span class="progress__bar-label">${done}/${total} · ${pct}%</span>` : ""}
        </div>
      </div>
      ${pairsHTML}
      ${s.errors.length
        ? `<div class="progress__errors">${s.errors.map(e =>
            `<div class="progress__error">⚠ ${escapeHTML(e.basename || e.stage)}: ${escapeHTML(e.error)}</div>`
          ).join("")}</div>`
        : ""}
    `;

    const closeBtn = panel.querySelector("#progressClose");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => this.hideProgress());
    }
    const abortBtn = panel.querySelector("#abortBtn");
    if (abortBtn) {
      abortBtn.addEventListener("click", () => this.abortIngest());
    }
  }

  // ── Delete ─────────────────────────────────────────────────

  async deleteSession(sid) {
    if (!confirm(`Delete this session? This cannot be undone.`)) return;
    try {
      const res = await fetch(`/api/session/${sid}`, { method: "DELETE" });
      const data = await res.json();
      if (data.ok) {
        const el = this.root.querySelector(`#session-${sid}`);
        if (el) el.remove();
        // Update count in title
        const remaining = this.root.querySelectorAll(".index__item").length;
        const title = this.root.querySelector(".index__title");
        if (title) title.textContent = `Breathwork — ${remaining} session${remaining === 1 ? "" : "s"}`;
        if (remaining === 0) {
          this.root.querySelector(".index__list")?.remove();
          const empty = document.createElement("div");
          empty.className = "index__empty";
          empty.textContent = "No sessions yet. Drop .mp3 + .vtt files into clips/ and click Import.";
          this.root.querySelector(".index")?.appendChild(empty);
        }
      } else {
        alert("Delete failed: " + (data.error || "unknown error"));
      }
    } catch (err) {
      alert("Delete request failed: " + (err.message || String(err)));
    }
  }

  // ── Re-analyze ─────────────────────────────────────────────

  async reanalyzeSession(sid, basename) {
    if (!confirm(`Re-analyze "${basename || "session " + sid}"? This deletes the current analysis and runs a new LLM pass.`)) return;
    // Delete first, then force-ingest
    try {
      const delRes = await fetch(`/api/session/${sid}`, { method: "DELETE" });
      const delData = await delRes.json();
      if (!delData.ok) {
        alert("Could not delete session: " + (delData.error || "unknown error"));
        return;
      }
      // Remove from list immediately
      const el = this.root.querySelector(`#session-${sid}`);
      if (el) el.remove();

      // Start force ingest
      this._enableButtons(false);

      const slider = this.root.querySelector("#workersSlider");
      const maxWorkers = slider ? parseInt(slider.value, 10) : 4;
      const res = await fetch("/api/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force: true, max_workers: maxWorkers }),
      });
      const data = await res.json();
      if (data.ok) {
        this.showProgress();
        this.pollIngestStatus();
      } else {
        alert("Could not start re-analysis: " + (data.error || "unknown error"));
        this._enableButtons(true);
      }
    } catch (err) {
      alert("Re-analyze failed: " + (err.message || String(err)));
      this._enableButtons(true);
    }
  }
}

// ── Session view ────────────────────────────────────────────────────

class SessionView {
  constructor(root, sessionId) {
    this.root = root;
    this.sessionId = sessionId;
    this.bundle = null;
    this.waveform = null;
    this.audio = null;
    this.rafHandle = null;
    this.currentSectionIdx = -1;
    this.validationsBySection = new Map();
  }

  async mount() {
    const [bundleRes, waveRes] = await Promise.all([
      fetch(`/api/session/${this.sessionId}`),
      fetch(`/api/session/${this.sessionId}/waveform?buckets=600`),
    ]);
    if (!bundleRes.ok) throw new Error(`session ${this.sessionId} not found`);
    this.bundle = await bundleRes.json();
    this.waveform = waveRes.ok ? await waveRes.json() : { rms: [], buckets: 0 };

    for (const v of this.bundle.validations || []) {
      if (!this.validationsBySection.has(v.section_index)) {
        this.validationsBySection.set(v.section_index, []);
      }
      this.validationsBySection.get(v.section_index).push(v);
    }

    this.render();
    this.bindAudio();
    this.tick(true);
  }

  destroy() {
    if (this.rafHandle) cancelAnimationFrame(this.rafHandle);
    this.rafHandle = null;
    if (this.audio) {
      this.audio.pause();
      this.audio = null;
    }
  }

  // ── Render ────────────────────────────────────────────────

  render() {
    const { session, sections, round_pattern, terms, rhythm } = this.bundle;
    const duration = session.duration_seconds || 1;

    const heroChips = [
      session.technique_family && chip(session.technique_family, "strong"),
      session.intent && chip(session.intent),
      `${chip(`Rounds: ${session.intended_rounds}`)}`,
      `${chip(`Conf ${Math.round((session.llm_confidence || 0) * 100)}%`)}`,
      session.llm_model && chip(`Model: ${truncate(session.llm_model, 40)}`),
    ].filter(Boolean).join("");

    const phaseList = (round_pattern || []).map((p) => {
      const detail = (p.modifiers || []).map(m => escapeHTML(m)).join(" · ") || "—";
      const count = formatPhaseCount(p);
      return `
        <li class="phase">
          <div class="phase__name">${escapeHTML(p.phase)}</div>
          <div class="phase__detail">${detail}</div>
          <div class="phase__count">${count}</div>
        </li>`;
    }).join("");

    const postureList = (session.posture_cues || []).map(s => `<li>${escapeHTML(s)}</li>`).join("");
    const safetyList = (session.safety_notes || []).map(s => `<li>${escapeHTML(s)}</li>`).join("");
    const contraList = (session.contraindications || []).map(s => `<li>${escapeHTML(s)}</li>`).join("");

    const glossary = (terms || []).map(t => `
      <div class="glossary__row">
        <div class="glossary__term">
          <span>${escapeHTML(t.term)}</span>
          ${t.symbol ? `<span class="glossary__symbol">${escapeHTML(t.symbol)}</span>` : ""}
        </div>
        ${t.definition ? `<div class="glossary__def">${escapeHTML(t.definition)}</div>` : ""}
      </div>
    `).join("");

    const roundRhythms = (rhythm && rhythm.round_rhythms) || [];
    const roundsHTML = roundRhythms.map(r => roundRow(r)).join("") || `<div class="phase__detail">No round data</div>`;

    const closingMsg = session.closing_message
      ? `<div class="card"><div class="card__title">Closing</div><div class="phase__detail">${escapeHTML(session.closing_message)}</div></div>`
      : "";

    const contraCard = contraList
      ? `<div class="card"><div class="card__title">Contraindications</div><ul class="bullet-list">${contraList}</ul></div>`
      : "";

    this.root.innerHTML = `
      <div class="session">
        <header class="hero">
          <div class="hero__crumb"><a href="#/">← Sessions</a> &nbsp;·&nbsp; ${escapeHTML(session.basename || "")}</div>
          <h1 class="hero__title">${escapeHTML(session.technique_name || "Untitled")}</h1>
          <div class="hero__notation">${escapeHTML(session.canonical_notation || "")}</div>
          <div class="hero__meta">${heroChips}</div>
        </header>

        <main class="main">
          <section class="now" id="now"></section>

          <aside class="side">
            <section class="card">
              <div class="card__title">Round pattern</div>
              <ol class="phase-list">${phaseList || `<div class="phase__detail">No pattern data</div>`}</ol>
            </section>

            ${postureList ? `<section class="card"><div class="card__title">Posture cues</div><ul class="bullet-list">${postureList}</ul></section>` : ""}
            ${safetyList ? `<section class="card"><div class="card__title">Safety / benefits</div><ul class="bullet-list">${safetyList}</ul></section>` : ""}
            ${contraCard}

            ${glossary ? `<section class="card"><div class="card__title">Terms</div><div class="glossary">${glossary}</div></section>` : ""}

            <section class="card">
              <div class="card__title">Per-round detail</div>
              <div class="rounds">${roundsHTML}</div>
            </section>

            ${closingMsg}
          </aside>
        </main>

        <footer class="player">
          <div class="player__controls">
            <button class="player__btn" id="playBtn" title="Play / pause">▶</button>
            <div class="player__time" id="timeLabel">0:00 / ${formatDuration(duration)}</div>
            <div class="player__title">${escapeHTML(session.basename || "")}</div>
            <button class="player__rate" id="rateBtn" title="Playback rate">1.0×</button>
          </div>

          <div class="timeline" id="timeline">
            <svg class="timeline__rounds" id="tlRounds" viewBox="0 0 ${TIMELINE_VB_WIDTH} 14" preserveAspectRatio="none"></svg>
            <svg class="timeline__sections" id="tlSections" viewBox="0 0 ${TIMELINE_VB_WIDTH} 38" preserveAspectRatio="none"></svg>
            <svg class="timeline__wave" id="tlWave" viewBox="0 0 ${TIMELINE_VB_WIDTH} 36" preserveAspectRatio="none"></svg>
            <svg class="timeline__validations" id="tlValid" viewBox="0 0 ${TIMELINE_VB_WIDTH} 12" preserveAspectRatio="none"></svg>
            <div class="timeline__cursor" id="cursor"></div>
            <div class="timeline__tooltip" id="tlTooltip"></div>
          </div>

          <audio id="audio" preload="auto" src="/api/audio/${session.file_pair_id}"></audio>
        </footer>
      </div>
    `;

    this.renderTimeline();
    this.renderNowPanel(sections[0] || null);
  }

  renderTimeline() {
    const { sections } = this.bundle;
    const duration = this.bundle.session.duration_seconds || 1;

    // 1. Sections band
    const sectionSvg = this.$("#tlSections");
    sectionSvg.innerHTML = sections.map((s) => {
      const x = (s.start_time / duration) * TIMELINE_VB_WIDTH;
      const w = Math.max(0.4, (s.duration_seconds / duration) * TIMELINE_VB_WIDTH);
      const color = SECTION_COLOR[s.section_type] || "#475569";
      const label = SECTION_LABEL[s.section_type] || s.section_type;
      const title = `${label}${s.round_index ? " · R" + s.round_index : ""} — ${s.narrative_summary || ""}`;
      return `<rect class="tl-section" data-idx="${s.sort_order}"
                    x="${x.toFixed(2)}" y="0"
                    width="${w.toFixed(2)}" height="38"
                    fill="${color}" opacity="0.85">
                <title>${escapeHTML(title)}</title>
              </rect>`;
    }).join("");

    // 2. Rounds band — span each round across its sections
    const roundsSvg = this.$("#tlRounds");
    const rounds = roundExtents(sections);
    roundsSvg.innerHTML = rounds.map(r => {
      const x = (r.start / duration) * TIMELINE_VB_WIDTH;
      const w = ((r.end - r.start) / duration) * TIMELINE_VB_WIDTH;
      return `
        <rect class="tl-round-bar"
              x="${x.toFixed(2)}" y="3"
              width="${w.toFixed(2)}" height="8"
              fill="${SECTION_COLOR.round_active}"
              opacity="0.18" />
        <text class="tl-round-label"
              x="${(x + 4).toFixed(2)}" y="11">R${r.round_index}</text>`;
    }).join("");

    // 3. Waveform band
    const waveSvg = this.$("#tlWave");
    if (this.waveform && this.waveform.rms && this.waveform.rms.length) {
      const buckets = this.waveform.rms.length;
      const w = TIMELINE_VB_WIDTH / buckets;
      const maxRms = Math.max(...this.waveform.rms, 0.001);
      waveSvg.innerHTML = this.waveform.rms.map((v, i) => {
        const h = Math.max(1, (v / maxRms) * 32);
        const y = (36 - h) / 2;
        return `<rect class="tl-wave-bar"
                      x="${(i * w).toFixed(2)}" y="${y.toFixed(2)}"
                      width="${Math.max(0.4, w - 0.2).toFixed(2)}" height="${h.toFixed(2)}" />`;
      }).join("");
    }

    // 4. Validations band — dots positioned at the midpoint of each
    //    validation's section, colored by flag.
    const validSvg = this.$("#tlValid");
    const dots = [];
    for (const v of this.bundle.validations || []) {
      const section = sections.find(s => s.sort_order === v.section_index);
      if (!section) continue;
      const mid = section.start_time + section.duration_seconds / 2;
      const x = (mid / duration) * TIMELINE_VB_WIDTH;
      const flag = (v.flags || ["no_audio_evidence"])[0];
      const color = FLAG_COLOR[flag] || "#64748b";
      dots.push(
        `<circle class="tl-flag"
                 cx="${x.toFixed(2)}" cy="6" r="3"
                 fill="${color}">
            <title>${escapeHTML(`${v.check_kind} → ${flag} (${(v.match_score * 100).toFixed(0)}%)`)}</title>
         </circle>`
      );
    }
    validSvg.innerHTML = dots.join("");

    // Click + hover on the timeline container
    const tl = this.$("#timeline");
    tl.addEventListener("click", (e) => this.onTimelineClick(e));
    tl.addEventListener("mousemove", (e) => this.onTimelineHover(e));
    tl.addEventListener("mouseleave", () => this.$("#tlTooltip").classList.remove("is-visible"));
  }

  renderNowPanel(section) {
    const now = this.$("#now");
    if (!section) {
      now.innerHTML = `<div class="now__title">—</div>`;
      now.style.setProperty("--now-accent", "var(--fg-1)");
      return;
    }
    const accent = SECTION_COLOR[section.section_type] || "var(--fg-1)";
    const t = this.audio ? this.audio.currentTime : section.start_time;
    const elapsed = Math.max(0, t - section.start_time);
    const dur = Math.max(0.1, section.duration_seconds);
    const intendedDur = section.intended_duration;
    const targetDur = intendedDur ?? dur;
    const pct = Math.min(100, (elapsed / dur) * 100);
    const ringPct = Math.min(100, (elapsed / targetDur) * 100);

    const modifierChips = (section.modifiers || []).map(m => chip(m)).join("");
    const quoteHTML = (section.quoted_cues || []).slice(0, 2)
      .map(q => `<span class="now__quote-line">“${escapeHTML(q)}”</span>`).join("");
    const validationsHTML = (this.validationsBySection.get(section.sort_order) || [])
      .map(v => {
        const flag = (v.flags || ["no_audio_evidence"])[0];
        const obs = friendlyObservation(v);
        return `<div class="now__validation">
          <span>${escapeHTML(humanCheck(v.check_kind))}:</span>
          ${obs ? `<b>${escapeHTML(obs)}</b>` : ""}
          <span class="flag flag--${flag}">${flag.replace(/_/g, " ")}</span>
        </div>`;
      }).join("");

    const ringSize = 56;
    const r = 56;
    const c = 2 * Math.PI * r;
    const offset = c - (ringPct / 100) * c;

    now.style.setProperty("--now-accent", accent);
    now.style.setProperty("--now-accent-rgb", accent);

    now.innerHTML = `
      <div class="now__header">
        <span class="now__label">Now playing</span>
        ${section.round_index ? `<span class="now__round">ROUND ${section.round_index}</span>` : ""}
      </div>
      <div class="now__title">
        <span class="now__title-kind">${escapeHTML(SECTION_LABEL[section.section_type] || section.section_type)}</span>
      </div>

      <div class="now__progress-wrap">
        <div class="ring">
          <svg class="ring__svg" viewBox="0 0 130 130">
            <circle class="ring__track" cx="65" cy="65" r="${r}"></circle>
            <circle class="ring__fill" cx="65" cy="65" r="${r}"
                    stroke-dasharray="${c.toFixed(2)}"
                    stroke-dashoffset="${offset.toFixed(2)}"></circle>
          </svg>
          <div class="ring__center">
            <div class="ring__time">${formatDuration(elapsed)}</div>
            <div class="ring__pct">${intendedDur ? `/ ${formatDuration(intendedDur)}` : `${pct.toFixed(0)}%`}</div>
          </div>
        </div>

        <div class="now__meta">
          ${section.narrative_summary ? `<div>${escapeHTML(section.narrative_summary)}</div>` : ""}
          ${modifierChips ? `<div class="now__modifiers">${modifierChips}</div>` : ""}
          ${quoteHTML ? `<div class="now__quote">${quoteHTML}</div>` : ""}
        </div>
      </div>

      ${validationsHTML ? `<div class="now__validations">${validationsHTML}</div>` : ""}
    `;
  }

  // ── Audio + tick loop ────────────────────────────────────

  bindAudio() {
    this.audio = this.$("#audio");
    const playBtn = this.$("#playBtn");
    const rateBtn = this.$("#rateBtn");

    playBtn.addEventListener("click", () => {
      if (this.audio.paused) this.audio.play();
      else this.audio.pause();
    });
    this.audio.addEventListener("play", () => {
      playBtn.textContent = "❚❚";
      this.tickLoop();
    });
    this.audio.addEventListener("pause", () => {
      playBtn.textContent = "▶";
      if (this.rafHandle) cancelAnimationFrame(this.rafHandle);
      this.rafHandle = null;
    });
    this.audio.addEventListener("ended", () => {
      playBtn.textContent = "▶";
    });
    this.audio.addEventListener("timeupdate", () => this.tick(false));
    this.audio.addEventListener("loadedmetadata", () => this.tick(true));

    const rates = [0.75, 1.0, 1.25, 1.5, 2.0];
    let rateIdx = 1;
    rateBtn.addEventListener("click", () => {
      rateIdx = (rateIdx + 1) % rates.length;
      this.audio.playbackRate = rates[rateIdx];
      rateBtn.textContent = `${rates[rateIdx].toFixed(2).replace(/\.?0+$/, "")}×`;
    });
  }

  tickLoop() {
    this.tick(false);
    if (this.audio && !this.audio.paused && !this.audio.ended) {
      this.rafHandle = requestAnimationFrame(() => this.tickLoop());
    }
  }

  tick(force) {
    if (!this.audio) return;
    const t = this.audio.currentTime;
    const duration = this.bundle.session.duration_seconds || 1;

    // Cursor position
    const tlRect = this.$("#timeline").getBoundingClientRect();
    const x = Math.min(tlRect.width, (t / duration) * tlRect.width);
    const cursor = this.$("#cursor");
    cursor.style.left = `${x.toFixed(2)}px`;

    // Time label
    this.$("#timeLabel").textContent = `${formatDuration(t)} / ${formatDuration(duration)}`;

    // Section detection
    const idx = this.findSectionIdx(t);
    if (force || idx !== this.currentSectionIdx) {
      const section = this.bundle.sections[idx] || null;
      this.currentSectionIdx = idx;
      this.renderNowPanel(section);
      // Highlight active section in timeline
      this.$("#tlSections").querySelectorAll(".tl-section").forEach((el) => {
        if (parseInt(el.dataset.idx, 10) === idx) el.classList.add("is-active");
        else el.classList.remove("is-active");
      });
    } else {
      // Same section — only update the ring on rAF ticks.
      this.updateRingOnly(t);
    }
  }

  updateRingOnly(t) {
    const section = this.bundle.sections[this.currentSectionIdx];
    if (!section) return;
    const elapsed = Math.max(0, t - section.start_time);
    const dur = Math.max(0.1, section.duration_seconds);
    const targetDur = section.intended_duration ?? dur;
    const ringPct = Math.min(100, (elapsed / targetDur) * 100);

    const r = 56;
    const c = 2 * Math.PI * r;
    const offset = c - (ringPct / 100) * c;
    const fill = this.root.querySelector(".ring__fill");
    if (fill) fill.setAttribute("stroke-dashoffset", offset.toFixed(2));

    const timeEl = this.root.querySelector(".ring__time");
    if (timeEl) timeEl.textContent = formatDuration(elapsed);

    if (!section.intended_duration) {
      const pctEl = this.root.querySelector(".ring__pct");
      const pct = Math.min(100, (elapsed / dur) * 100);
      if (pctEl) pctEl.textContent = `${pct.toFixed(0)}%`;
    }
  }

  findSectionIdx(t) {
    const sections = this.bundle.sections;
    let lo = 0, hi = sections.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const s = sections[mid];
      if (t < s.start_time) hi = mid - 1;
      else if (t >= s.end_time) lo = mid + 1;
      else return mid;
    }
    return Math.max(0, Math.min(sections.length - 1, lo));
  }

  // ── Timeline interactions ────────────────────────────────

  onTimelineClick(e) {
    if (!this.audio) return;
    const rect = this.$("#timeline").getBoundingClientRect();
    const x = e.clientX - rect.left;
    const ratio = Math.max(0, Math.min(1, x / rect.width));
    const duration = this.bundle.session.duration_seconds || 1;
    this.audio.currentTime = ratio * duration;
    this.tick(true);
  }

  onTimelineHover(e) {
    const tooltip = this.$("#tlTooltip");
    const rect = this.$("#timeline").getBoundingClientRect();
    const x = e.clientX - rect.left;
    const ratio = Math.max(0, Math.min(1, x / rect.width));
    const duration = this.bundle.session.duration_seconds || 1;
    const t = ratio * duration;
    const idx = this.findSectionIdx(t);
    const section = this.bundle.sections[idx];
    if (!section) {
      tooltip.classList.remove("is-visible");
      return;
    }
    const label = SECTION_LABEL[section.section_type] || section.section_type;
    const round = section.round_index ? ` · R${section.round_index}` : "";
    tooltip.innerHTML = `${escapeHTML(label + round)} <span class="timeline__tooltip-time">${formatDuration(t)}</span>`;
    tooltip.style.left = `${x}px`;
    tooltip.classList.add("is-visible");
  }

  // ── Util ─────────────────────────────────────────────────

  $(sel) {
    return this.root.querySelector(sel);
  }
}

// ── Helpers ─────────────────────────────────────────────────────────

function chip(text, mod = "") {
  return `<span class="chip ${mod ? "chip--" + mod : ""}">${escapeHTML(text)}</span>`;
}

function formatDuration(seconds) {
  if (!isFinite(seconds) || seconds < 0) seconds = 0;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds - m * 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function fmtElapsed(seconds) {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds - m * 60);
  return `${m}m ${s}s`;
}

function formatPhaseCount(p) {
  if (p.duration_seconds != null) return `${p.duration_seconds}s`;
  if (p.breath_count != null) return `~${p.breath_count} br`;
  return "—";
}

function truncate(s, n) {
  if (!s) return "";
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

function escapeHTML(s) {
  if (s == null) return "";
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll("\"", "&quot;")
    .replaceAll("'", "&#39;");
}

function roundExtents(sections) {
  const map = new Map();
  for (const s of sections) {
    if (s.round_index == null) continue;
    const e = map.get(s.round_index) || { round_index: s.round_index, start: Infinity, end: -Infinity };
    e.start = Math.min(e.start, s.start_time);
    e.end = Math.max(e.end, s.end_time);
    map.set(s.round_index, e);
  }
  return Array.from(map.values()).sort((a, b) => a.round_index - b.round_index);
}

function roundRow(r) {
  // r: { round_index, active_duration, retention_duration, recovery_duration, ... }
  const total = (r.active_duration || 0) + (r.retention_duration || 0) + (r.recovery_duration || 0);
  if (total <= 0) {
    return `
      <div class="round">
        <div class="round__num">R${r.round_index}</div>
        <div>
          <div class="round__bar" style="background:var(--bg-3)"></div>
          <div class="round__detail">No durations</div>
        </div>
      </div>`;
  }
  const segs = [
    { label: "active", value: r.active_duration, color: SECTION_COLOR.round_active },
    { label: "hold",   value: r.retention_duration, color: SECTION_COLOR.round_retention },
    { label: "rec",    value: r.recovery_duration, color: SECTION_COLOR.round_recovery_breath },
  ].filter(s => s.value > 0);

  const bar = segs.map(s => {
    const pct = (s.value / total) * 100;
    return `<span class="round__seg" style="flex:${s.value}; background:${s.color}">${pct >= 10 ? `${s.value.toFixed(0)}s` : ""}</span>`;
  }).join("");

  const detail = [
    `${r.breath_count_observed || 0} br obs` + (r.breath_count_intended != null ? ` / ${r.breath_count_intended} int` : ""),
    `${(r.active_bpm || 0).toFixed(1)} bpm active`,
  ].join(" · ");

  return `
    <div class="round">
      <div class="round__num">R${r.round_index}</div>
      <div>
        <div class="round__bar">${bar}</div>
        <div class="round__detail">${detail}</div>
      </div>
    </div>`;
}

function humanCheck(kind) {
  switch (kind) {
    case "retention_duration": return "Retention";
    case "active_breath_count": return "Breath count";
    case "recovery_breath_cycle": return "Recovery breath";
    case "silence_window": return "Quiet ratio";
    case "section_energy": return "Energy";
    default: return kind;
  }
}

function friendlyObservation(v) {
  const o = v.observed || {};
  if (v.check_kind === "retention_duration" && o.longest_no_speech_span_seconds != null) {
    return `${Number(o.longest_no_speech_span_seconds).toFixed(1)}s observed`;
  }
  if (v.check_kind === "active_breath_count") {
    return `${o.detected_inhales || 0} inhales`;
  }
  if (v.check_kind === "recovery_breath_cycle") {
    return `${o.inhales || 0} in · ${o.exhales || 0} out`;
  }
  if (v.check_kind === "silence_window") {
    return `${((o.non_speech_ratio || 0) * 100).toFixed(0)}% quiet`;
  }
  if (v.check_kind === "section_energy") {
    if (o.loud_ratio != null) return `${(o.loud_ratio * 100).toFixed(0)}% loud`;
    if (o.speech_ratio != null) return `${(o.speech_ratio * 100).toFixed(0)}% speech`;
    return "";
  }
  return "";
}
