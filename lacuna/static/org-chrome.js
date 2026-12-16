/* Organization chrome for the Lacuna app, loaded only on /{org}/app.
   Adds the account button (who is signed in, which classroom, how much of the
   token allowance is left), the account panel (past work, instructor feedback,
   join another class, sign out), and co-brands the header. The app itself is
   untouched: this script only reads window.LACUNA_ORG and the DOM. */
(function () {
  "use strict";
  const ORG = window.LACUNA_ORG;
  if (!ORG || !ORG.slug) return;
  const API = `/api/org/${ORG.slug}`;
  const $ = (s, el) => (el || document).querySelector(s);
  const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const compact = n => { n = Number(n || 0); return n >= 1e6 ? (n / 1e6).toFixed(n >= 1e7 ? 0 : 1).replace(/\.0$/, "") + "M" : n >= 1e3 ? (n / 1e3).toFixed(n >= 1e4 ? 0 : 1).replace(/\.0$/, "") + "K" : String(n); };
  const ago = iso => { if (!iso) return ""; const s = (Date.now() - new Date(iso)) / 1000;
    return s < 90 ? "just now" : s < 3600 ? Math.round(s / 60) + " min ago" : s < 86400 ? Math.round(s / 3600) + " h ago" : Math.round(s / 86400) + " d ago"; };
  const initials = n => (n || "?").split(/\s+/).filter(Boolean).slice(0, 2).map(w => w[0].toUpperCase()).join("");
  let ME = null, WORK = null;

  const css = document.createElement("style");
  css.textContent = `
    .brand a .oc-org { letter-spacing: .01em; font-weight: 700; color: var(--tx); font-size: 14px; }
    .brand a .oc-x { letter-spacing: 0; margin: 0 9px; opacity: .55; font-weight: 400; }
    #ocBtn { display: flex; align-items: center; gap: 9px; padding: 5px 12px 5px 6px; font-family: "Inter Tight", sans-serif; }
    #ocBtn .oc-av { width: 30px; height: 30px; border-radius: 50%; background: var(--or); color: var(--or-ink);
      display: inline-flex; align-items: center; justify-content: center; font-size: 11.5px; font-weight: 700; position: relative; }
    #ocBtn .oc-av.new::after { content: ""; position: absolute; top: -1px; right: -1px; width: 9px; height: 9px;
      border-radius: 50%; background: #F87171; border: 2px solid #141313; }
    #ocBtn .oc-t { text-align: left; line-height: 1.15; }
    #ocBtn .oc-n { display: block; font-size: 12px; color: var(--tx); font-weight: 600; max-width: 110px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    #ocBtn .oc-u { display: block; font-size: 10.5px; color: var(--tx3); font-family: "IBM Plex Mono", monospace; }
    #ocBtn .oc-u.low { color: #FBBF24; } #ocBtn .oc-u.out { color: #F87171; }
    #ocPanel { margin: 0 0 0 auto; height: 100vh; max-height: 100vh; width: min(400px, 100vw); border: none;
      border-left: 1px solid var(--gline2); background: rgba(30, 27, 24, 0.88); color: var(--tx); padding: 0;
      backdrop-filter: blur(26px) saturate(1.5); -webkit-backdrop-filter: blur(26px) saturate(1.5);
      box-shadow: -30px 0 80px rgba(0,0,0,.45);
      font: 14.5px/1.5 "Inter Tight", -apple-system, "Segoe UI", sans-serif; }
    body.light #ocPanel { background: rgba(250, 246, 238, 0.94); box-shadow: -30px 0 80px rgba(60,44,26,.18); }
    #ocPanel::backdrop { background: rgba(10, 9, 8, .5); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); }
    #ocPanel .oc-h { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; padding: 20px 20px 16px; border-bottom: 1px solid var(--gline); }
    #ocPanel h2 { font-size: 20px; font-weight: 650; letter-spacing: -.01em; line-height: 1.2; }
    #ocPanel .oc-sub { color: var(--tx3); font-size: 13px; margin-top: 2px; }
    #ocPanel .oc-x { width: 32px; height: 32px; border-radius: 5px; color: var(--tx2); font-size: 18px; }
    #ocPanel .oc-x:hover { background: var(--glass2); color: var(--or); }
    #ocPanel .oc-b { padding: 4px 20px 24px; }
    #ocPanel h3 { font: 500 10px/1.3 "IBM Plex Mono", monospace; letter-spacing: .09em; text-transform: uppercase; color: var(--tx3); margin: 24px 0 10px; }
    #ocPanel .oc-meter { height: 4px; border-radius: 99px; background: var(--line); overflow: hidden; margin-top: 8px; }
    #ocPanel .oc-meter b { display: block; height: 100%; background: var(--or); border-radius: 3px; }
    #ocPanel .oc-meter.low b { background: #FBBF24; } #ocPanel .oc-meter.out b { background: #F87171; }
    #ocPanel .oc-nums { display: flex; justify-content: space-between; font-family: "IBM Plex Mono", monospace; font-size: 12.5px; color: var(--tx2); }
    #ocPanel .oc-hint { font-size: 12.5px; color: var(--tx3); margin-top: 7px; }
    #ocPanel select, #ocPanel input { width: 100%; background: rgba(255, 250, 240, 0.05); border: 1px solid var(--gline); border-radius: 5px; padding: 9px 11px; color: var(--tx); font: inherit; }
    #ocPanel input:focus, #ocPanel select:focus { outline: none; border-color: var(--or); }
    #ocPanel .oc-row { display: flex; gap: 8px; }
    #ocPanel .oc-btn { background: var(--glass); border: 1px solid var(--gline); border-radius: 5px; padding: 9px 14px; font-size: 13.5px; font-weight: 500; white-space: nowrap; color: var(--tx2); text-decoration: none; display: inline-block; transition: border-color .18s, color .18s; }
    #ocPanel .oc-btn:hover { border-color: var(--gline2); color: var(--tx); }
    #ocPanel .oc-link { display: inline-flex; align-items: center; gap: 6px; color: var(--or-tx); font-size: 14px; text-decoration: none; }
    #ocPanel .oc-link:hover { text-decoration: underline; }
    #ocPanel .oc-link svg { width: 14px; height: 14px; flex: none; }
    #ocPanel .oc-run { display: block; width: 100%; text-align: left; padding: 10px 12px; background: var(--glass); border: 1px solid var(--gline); border-radius: 7px; margin-top: 7px; transition: background .18s, border-color .18s; }
    #ocPanel .oc-run:hover { border-color: var(--gline2); background: var(--glass2); }
    #ocPanel .oc-run b { display: block; font-weight: 500; font-size: 14px; line-height: 1.35; }
    #ocPanel .oc-run span { display: block; font-size: 12px; color: var(--tx3); margin-top: 2px; }
    #ocPanel .oc-fb { border-left: 2px solid var(--or); padding: 1px 0 1px 10px; margin-top: 8px; }
    #ocPanel .oc-fb i { font-style: normal; font-size: 11.5px; color: var(--tx3); display: block; }
    #ocPanel .oc-fb p { font-size: 13.5px; color: var(--tx); white-space: pre-wrap; }
    #ocPanel .oc-msg { font-size: 13px; margin-top: 8px; min-height: 18px; color: var(--tx3); }
    #ocPanel .oc-msg.bad { color: #F87171; } #ocPanel .oc-msg.ok { color: var(--or); }
    #ocPanel .oc-run { padding: 0; }
    #ocPanel .oc-open { display: block; width: 100%; text-align: left; padding: 10px 12px 4px; }
    #ocPanel .oc-open:hover b { text-decoration: underline; text-underline-offset: 3px; }
    #ocPanel .oc-rv { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 4px 12px 10px; flex-wrap: wrap; }
    #ocPanel .oc-rv .oc-st { font: 500 10px/1.3 "IBM Plex Mono", monospace; letter-spacing: .08em; text-transform: uppercase; color: var(--tx3); }
    #ocPanel .oc-rv .oc-st.wait { color: #FBBF24; } #ocPanel .oc-rv .oc-st.done { color: #4ADE80; }
    #ocPanel .oc-rv .oc-btn { padding: 5px 10px; font-size: 12.5px; }
    #ocPanel .oc-run .oc-fb { margin: 0 12px 10px; }
    #ocPanel .oc-ann { border-left: 2px solid var(--or); background: var(--glass); padding: 9px 12px; margin-top: 8px; border-radius: 0 5px 5px 0; }
    #ocPanel .oc-ann p { font-size: 14px; white-space: pre-wrap; overflow-wrap: anywhere; }
    #ocPanel .oc-ann i { font-style: normal; font-size: 11.5px; color: var(--tx3); display: block; margin-top: 4px; }
    #ocPanel .oc-ann.new { border-left-color: #FBBF24; }
    #ocPanel form.oc-stack { display: grid; gap: 8px; margin-top: 4px; }
    #ocPanel .oc-acts { display: flex; gap: 8px; flex-wrap: wrap; }
    #ocPanel details.oc-more { margin-top: 10px; border: 1px solid var(--gline); border-radius: 5px; padding: 0 12px; background: var(--glass); }
    #ocPanel details.oc-more summary { padding: 9px 0; cursor: pointer; font-size: 13.5px; color: var(--tx2); }
    #ocPanel details.oc-more[open] { padding-bottom: 12px; }
    @media (max-width: 760px) { #ocBtn .oc-t { display: none; } #ocBtn { padding: 5px 6px; } .brand a .oc-org, .brand a .oc-x { display: none; } .brand { text-align: left; padding-left: max(20px, env(safe-area-inset-left)); } }
  `;
  document.head.appendChild(css);

  async function call(path, body, method) {
    const r = await _fetch(API + path, body === undefined ? { method: method || "GET" } : { method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    let data = {}; try { data = await r.json(); } catch {}
    if (r.status === 401) { location.assign(`/${ORG.slug}`); throw new Error("Signed out"); }
    if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Something went wrong.");
    return data;
  }

  /* Watch the app's own requests: a 401 means the session ended (send them to
     sign in), and a finished stage means the token meter is out of date. */
  const _fetch = window.fetch.bind(window);
  let refreshTimer = null;
  window.fetch = async function (input, init) {
    const res = await _fetch(input, init);
    const url = typeof input === "string" ? input : (input && input.url) || "";
    if (url.startsWith("/api/runs")) {
      if (res.status === 401) location.assign(`/${ORG.slug}`);
      else if (init && init.method && init.method !== "GET") { clearTimeout(refreshTimer); refreshTimer = setTimeout(refreshMe, 1200); }
    }
    return res;
  };

  /* ---- header ---- */
  const brand = $(".brand a");
  if (brand) {
    brand.href = `/${ORG.slug}/app`;
    brand.setAttribute("aria-label", `${ORG.name} on Lacuna`);
    brand.innerHTML = `<span class="oc-org">${esc(ORG.name)}</span><span class="oc-x" aria-hidden="true">×</span>LACUNA<b>.</b>`;
  }
  document.title = `${ORG.name} — Lacuna`;
  const fab = $("#fab");
  if (fab && ORG.support_email) fab.href = `mailto:${ORG.support_email}?subject=${encodeURIComponent("Lacuna feedback")}`;

  const btn = document.createElement("button");
  btn.type = "button"; btn.id = "ocBtn"; btn.setAttribute("aria-haspopup", "dialog");
  btn.innerHTML = `<span class="oc-av">${esc(initials(ORG.user && ORG.user.name))}</span><span class="oc-t"><span class="oc-n">${esc(((ORG.user && ORG.user.name) || "").split(" ")[0])}</span><span class="oc-u">&nbsp;</span></span>`;
  btn.setAttribute("aria-label", "Your account");
  const tray = $(".chrome-tr");
  if (tray) tray.appendChild(btn); else document.body.appendChild(btn);

  const panel = document.createElement("dialog");
  panel.id = "ocPanel"; panel.setAttribute("aria-labelledby", "ocTitle");
  document.body.appendChild(panel);
  panel.addEventListener("click", e => { if (e.target === panel) panel.close(); });
  btn.addEventListener("click", openPanel);

  function setClassCookie(cid) {
    document.cookie = `lac_class=${encodeURIComponent(cid || "")}; path=/; max-age=${180 * 86400}; samesite=lax`;
    try { localStorage.setItem("lac-class", cid || ""); } catch {}
  }
  function activeClass() {
    let saved = ""; try { saved = localStorage.getItem("lac-class") || ""; } catch {}
    const ids = (ME ? ME.classes : []).map(c => c.cid);
    return ids.includes(saved) ? saved : ids[0] || "";
  }
  function usageState() {
    const used = ME.usage.in + ME.usage.out, budget = ME.usage.budget;
    const pct = budget ? Math.min(100, used / budget * 100) : 0;
    return { used, budget, pct, tone: budget && used >= budget ? "out" : budget && pct >= 80 ? "low" : "" };
  }
  function paintButton() {
    if (!ME) return;
    $(".oc-av", btn).textContent = initials(ME.user.name);
    $(".oc-n", btn).textContent = (ME.user.name || "").split(" ")[0];
    const u = usageState(), el = $(".oc-u", btn);
    el.className = "oc-u " + u.tone;
    el.textContent = u.budget ? `${compact(Math.max(0, u.budget - u.used))} tokens left` : `${compact(u.used)} tokens used`;
  }
  async function refreshMe() {
    try { ME = await call("/me"); setClassCookie(activeClass()); paintButton(); paintDot(); if (panel.open) paintPanel(); } catch {}
  }
  /* Unread: the newest feedback note or announcement the person hasn't opened the panel since. */
  function seenStamp() { try { return localStorage.getItem("lac-fb-seen") || ""; } catch { return ""; } }
  function newestFeedback() {
    return [...(WORK || []).flatMap(r => r.feedback.map(f => f.at)), ...((ME && ME.announcements) || []).map(a => a.at)].sort().pop() || "";
  }
  function paintDot() { $(".oc-av", btn).classList.toggle("new", newestFeedback() > seenStamp()); }
  let SEEN_AT_OPEN = "";
  async function refreshWork() {
    try { WORK = (await call("/me/work")).runs; } catch { WORK = WORK || []; }
    paintDot();
    if (panel.open) paintPanel();
  }

  function paintPanel() {
    if (!ME) { panel.innerHTML = '<div class="oc-b"><p class="oc-hint" style="margin-top:20px">Loading…</p></div>'; return; }
    const u = usageState(), staff = ME.user.role !== "student", cur = activeClass();
    const runs = (WORK || []).slice(0, 25);
    panel.innerHTML = `<div class="oc-h"><div><h2 id="ocTitle">${esc(ME.user.name)}</h2><div class="oc-sub">${esc(ME.user.email)} · ${esc(ORG.name)}</div></div>
        <button type="button" class="oc-x" data-oc="close" aria-label="Close">×</button></div>
      <div class="oc-b">
        <a class="oc-link" href="/${ORG.slug}/announcements">Announcements <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 5h6v6M19 5l-9 9"/><path d="M19 13v5a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/></svg></a>
        ${staff ? `<h3>Staff</h3><a class="oc-btn" href="/${ORG.slug}/admin">Open the dashboard</a>` : ""}
        ${(ME.announcements || []).length ? `<h3>From your instructors</h3>${ME.announcements.slice(0, 5).map(a => `<div class="oc-ann ${a.at > SEEN_AT_OPEN ? "new" : ""}"><p>${esc(a.text)}</p><i>${esc(a.name)}${a.class ? " · " + esc(a.class) : ""} · ${esc(ago(a.at))}</i></div>`).join("")}` : ""}
        <h3>Token allowance</h3>
        <div class="oc-nums"><span>${compact(u.used)} used</span><span>${u.budget ? compact(u.budget) + " total" : "no limit"}</span></div>
        ${u.budget ? `<div class="oc-meter ${u.tone}"><b style="width:${Math.max(u.pct, u.used ? 2 : 0)}%"></b></div>` : ""}
        <p class="oc-hint">${u.tone === "out" ? "You've used your whole allowance. Ask your instructor to raise it to keep going."
          : u.budget ? `About ${Math.max(0, Math.floor((u.budget - u.used) / 100000))} full runs left. Each step of a run uses tokens.` : "Each step of a run uses tokens."}${ME.runs_per_day && !staff ? ` Up to ${ME.runs_per_day} new questions a day.` : ""}</p>
        ${staff ? "" : `<h3>Classroom</h3>
          ${ME.classes.length > 1 ? `<select id="ocClass" aria-label="Classroom new questions are filed under">${ME.classes.map(c => `<option value="${esc(c.cid)}" ${c.cid === cur ? "selected" : ""}>${esc(c.name)}</option>`).join("")}</select><p class="oc-hint">New questions are filed under this classroom.</p>`
            : ME.classes.length ? `<p>${esc(ME.classes[0].name)}</p>` : '<p class="oc-hint" style="margin-top:0">You are not in a classroom yet. Enter a class code below.</p>'}
          <form id="ocJoin" class="oc-row" style="margin-top:10px"><input name="code" maxlength="7" placeholder="Class code" aria-label="Join another class with a code" autocomplete="off" style="text-transform:uppercase;font-family:'IBM Plex Mono',monospace;letter-spacing:.14em"><button class="oc-btn" type="submit">Join</button></form>
          <div class="oc-msg" id="ocJoinMsg" aria-live="polite"></div>`}
        ${staff ? "" : teamBlock()}
        <h3>Your work</h3>
        ${WORK === null ? '<p class="oc-hint" style="margin-top:0">Loading…</p>' : runs.length ? runs.map(r => `<div class="oc-run">
            <button type="button" class="oc-open" data-oc="run" data-run="${esc(r.run_id)}"><b>${esc(r.idea)}</b><span>${r.by ? esc(r.by) + " · " : ""}${esc(ago(r.created_at))}${(r.proposals || []).length ? " · proposal drafted" : ""}</span></button>
            ${staff ? "" : reviewRow(r)}
            ${r.feedback.map(f => `<div class="oc-fb"><i>${esc(f.name)} · ${esc(ago(f.at))}</i><p>${esc(f.text)}</p></div>`).join("")}</div>`).join("")
          : '<p class="oc-hint" style="margin-top:0">Questions you run are saved here, on any device you sign in from.</p>'}
        <h3>Account</h3>
        <div class="oc-acts"><button type="button" class="oc-btn" data-oc="logout">Sign out</button><button type="button" class="oc-btn" data-oc="others">Sign out other devices</button></div>
        <div class="oc-msg" id="ocAcctMsg" aria-live="polite"></div>
        <details class="oc-more"><summary>Change your name</summary>
          <form id="ocName" class="oc-row"><input name="name" maxlength="80" value="${esc(ME.user.name)}" aria-label="Your name" autocomplete="name"><button class="oc-btn" type="submit">Save</button></form></details>
        <details class="oc-more"><summary>Change your password</summary>
          <form id="ocPw" class="oc-stack"><input name="current" type="password" placeholder="Current password" aria-label="Current password" autocomplete="current-password">
            <input name="new" type="password" minlength="8" placeholder="New password, at least 8 characters" aria-label="New password" autocomplete="new-password">
            <button class="oc-btn" type="submit">Change password</button><p class="oc-hint" style="margin-top:0">Other devices are signed out when you change it.</p></form></details>
        <p class="oc-hint">Your instructors can see the questions you run, your proposals and your token use.</p>
      </div>`;
  }
  function teamBlock() {
    const t = ME.team;
    if (t) return `<h3>Your team</h3>
      <p><b>${esc(t.name)}</b> <span class="oc-hint">· ${esc(t.class)}</span></p>
      <p class="oc-hint" style="margin-top:4px">${t.members.map(m => esc(m.name)).join(", ")}</p>
      <p class="oc-hint">You and your teammates (up to ${t.max}) can all open, run and turn in each other's questions, and you all see the same feedback. Share this code to add someone: <b style="font-family:'IBM Plex Mono',monospace;letter-spacing:.14em;color:var(--tx)">${esc(t.code)}</b></p>
      <div class="oc-acts" style="margin-top:8px"><button type="button" class="oc-btn" data-oc="copyteam">Copy code</button><button type="button" class="oc-btn" data-oc="leaveteam">Leave team</button></div>
      <div class="oc-msg" id="ocTeamMsg" aria-live="polite"></div>`;
    if (!ME.classes.length) return "";
    return `<h3>Team</h3>
      <p class="oc-hint" style="margin-top:0">Working with others? Teams of up to 5 share their questions and feedback.</p>
      <form id="ocTeamJoin" class="oc-row" style="margin-top:8px"><input name="code" maxlength="7" placeholder="Team code" aria-label="Join a team with its code" autocomplete="off" style="text-transform:uppercase;font-family:'IBM Plex Mono',monospace;letter-spacing:.14em"><button class="oc-btn" type="submit">Join</button></form>
      <form id="ocTeamNew" class="oc-row" style="margin-top:8px"><input name="name" maxlength="60" placeholder="Or start a team: its name" aria-label="Name for a new team" autocomplete="off"><button class="oc-btn" type="submit">Create</button></form>
      <div class="oc-msg" id="ocTeamMsg" aria-live="polite"></div>`;
  }
  function reviewRow(r) {
    const st = (r.review || {}).state;
    if (st === "reviewed") return `<div class="oc-rv"><span class="oc-st done">Reviewed${r.review.name ? " by " + esc(r.review.name) : ""}</span></div>`;
    if (st === "submitted") return `<div class="oc-rv"><span class="oc-st wait">Turned in · waiting for feedback</span><button type="button" class="oc-btn" data-oc="unsubmit" data-run="${esc(r.run_id)}">Undo</button></div>`;
    if (!(r.proposals || []).length) return "";
    return `<div class="oc-rv"><span class="oc-st">Not turned in</span><button type="button" class="oc-btn" data-oc="submit" data-run="${esc(r.run_id)}">Turn in for feedback</button></div>`;
  }
  function openPanel() {
    SEEN_AT_OPEN = seenStamp();
    paintPanel();
    if (!panel.open) panel.showModal();
    const stamp = newestFeedback();
    if (stamp) { try { localStorage.setItem("lac-fb-seen", stamp); } catch {} $(".oc-av", btn).classList.remove("new"); }
    refreshMe(); refreshWork();
  }
  panel.addEventListener("click", async e => {
    const t = e.target.closest("[data-oc]"); if (!t) return;
    if (t.dataset.oc === "close") panel.close();
    if (t.dataset.oc === "logout") { try { await call("/logout", {}); } catch {} location.assign(`/${ORG.slug}`); }
    if (t.dataset.oc === "run") { location.assign(`/${ORG.slug}/app#${encodeURIComponent(t.dataset.run)}`); }
    if (t.dataset.oc === "submit" || t.dataset.oc === "unsubmit") {
      t.disabled = true;
      try { await call(`/me/runs/${encodeURIComponent(t.dataset.run)}/submit`, t.dataset.oc === "submit" ? {} : undefined, t.dataset.oc === "submit" ? "POST" : "DELETE"); }
      catch (err) { t.disabled = false; const m = $("#ocAcctMsg", panel); if (m) { m.className = "oc-msg bad"; m.textContent = err.message; } return; }
      await refreshWork();
    }
    if (t.dataset.oc === "copyteam" && ME.team) {
      try { await navigator.clipboard.writeText(ME.team.code); const m = $("#ocTeamMsg", panel); m.className = "oc-msg ok"; m.textContent = "Team code copied."; } catch {}
    }
    if (t.dataset.oc === "leaveteam") {
      if (!confirm("Leave this team? You keep your own questions but stop seeing your teammates'.")) return;
      try { await call("/me/team", undefined, "DELETE"); await refreshMe(); await refreshWork(); }
      catch (err) { const m = $("#ocTeamMsg", panel); if (m) { m.className = "oc-msg bad"; m.textContent = err.message; } }
    }
    if (t.dataset.oc === "others") {
      try { await call("/me/signout-others", {}); const m = $("#ocAcctMsg", panel); m.className = "oc-msg ok"; m.textContent = "Signed out everywhere else. You're still signed in here."; }
      catch (err) { const m = $("#ocAcctMsg", panel); m.className = "oc-msg bad"; m.textContent = err.message; }
    }
  });
  panel.addEventListener("change", e => { if (e.target.id === "ocClass") setClassCookie(e.target.value); });
  panel.addEventListener("submit", async e => {
    e.preventDefault();
    const f = e.target, say = (cls, text) => { const m = $("#ocAcctMsg", panel); m.className = "oc-msg " + cls; m.textContent = text; };
    if (f.id === "ocName") {
      try { await call("/me", { name: f.elements.name.value }, "PATCH"); await refreshMe(); say("ok", "Name saved."); } catch (err) { say("bad", err.message); }
      return;
    }
    if (f.id === "ocTeamJoin" || f.id === "ocTeamNew") {
      const join = f.id === "ocTeamJoin", val = f.elements[join ? "code" : "name"].value.trim();
      if (!val) return;
      try { await call(join ? "/me/team/join" : "/me/team", join ? { code: val } : { name: val, cid: activeClass() }); await refreshMe(); await refreshWork(); }
      catch (err) { const m = $("#ocTeamMsg", panel); if (m) { m.className = "oc-msg bad"; m.textContent = err.message; } }
      return;
    }
    if (f.id === "ocPw") {
      try { await call("/me/password", { current: f.elements.current.value, new: f.elements.new.value }); f.reset(); say("ok", "Password changed. Other devices are signed out."); }
      catch (err) { say("bad", err.message); }
      return;
    }
    if (e.target.id !== "ocJoin") return;
    const msg = $("#ocJoinMsg", panel), code = e.target.elements.code.value.trim();
    if (!code) return;
    msg.className = "oc-msg"; msg.textContent = "Checking…";
    try {
      const out = await call("/me/join", { code });
      await refreshMe(); setClassCookie(out.class.cid); paintPanel();
      const m = $("#ocJoinMsg", panel); m.className = "oc-msg ok"; m.textContent = `You're in ${out.class.name}.`;
    } catch (err) { msg.className = "oc-msg bad"; msg.textContent = err.message; }
  });

  refreshMe(); refreshWork();
})();
