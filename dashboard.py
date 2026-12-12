import html
import json
from typing import Any

from agent import SPECIALIZED_PROMPT_MODULES as PROMPT_MODULES, STATIC_CORE_PROMPT, TOOL_SCHEMAS


_SECRET_FACT_KEYS = {
    "_daz_bridge_secret",
    "_trainer_bot_token",
    "_trainer_github_token",
}


def build_dashboard_payload(agent: Any) -> dict[str, Any]:
    memory = agent.memory
    stats = memory.get_training_stats()
    episodes = memory._exec("SELECT id, category, prompt, daz_reply, score, passed, feedback, lesson_topic, created_at FROM training_episodes ORDER BY id DESC LIMIT ?", (40,), fetch="all")
    learnings = memory.get_learnings(limit=100)
    raw_facts = memory.recall() or {}

    safe_facts: dict[str, Any] = {}
    for k, v in raw_facts.items():
        if k in _SECRET_FACT_KEYS or "token" in k.lower() or "secret" in k.lower():
            continue
        if k == "_trainer_providers" and isinstance(v, str):
            try:
                provs = json.loads(v)
                if isinstance(provs, list):
                    safe_facts[k] = [
                        {pk: pv for pk, pv in p.items() if pk != "api_key"}
                        for p in provs
                        if isinstance(p, dict)
                    ]
                    continue
            except Exception:
                pass
        safe_facts[k] = v

    active_prov = memory.get_active_provider() or {}
    safe_provider = {
        "name": active_prov.get("name", "none"),
        "model": active_prov.get("model", "none"),
        "base_url": active_prov.get("base_url", ""),
        "provider_type": active_prov.get("provider_type", ""),
    }

    trainer_status = {
        "enabled": str(raw_facts.get("_training_enabled", "0")) == "1",
        "target_interval_sec": raw_facts.get("_trainer_target_interval", "15"),
        "training_chat_id": raw_facts.get("_training_chat_id", ""),
        "trainer_bot_username": raw_facts.get("_trainer_bot_username", ""),
        "daz_bot_username": raw_facts.get("_daz_bot_username", ""),
        "random_reply_chance": memory.get_random_reply_chance(),
        "wake_words": memory.get_wake_words(),
    }

    return {
        "stats": stats,
        "episodes": episodes,
        "learnings": learnings,
        "facts": safe_facts,
        "active_provider": safe_provider,
        "trainer_status": trainer_status,
        "prompts": {
            "core_prompt": STATIC_CORE_PROMPT,
            "modules": PROMPT_MODULES,
            "tools": [{"name": t.get("name"), "description": t.get("description")} for t in TOOL_SCHEMAS],
        },
        "last_trace": agent.last_trace or [],
    }


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Daz &amp; Trainer — Live Console</title>
  <style>
    :root {
      --bg: #0b0f17;
      --card: #121826;
      --card2: #182032;
      --border: #253047;
      --text: #e6edf7;
      --muted: #93a4bd;
      --accent: #5b8cff;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(11,15,23,0.92);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
      padding: 14px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 18px; }
    .pill {
      font-size: 12px;
      padding: 3px 9px;
      border-radius: 999px;
      background: var(--card2);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .pill.ok { color: var(--green); border-color: rgba(34,197,94,.4); }
    .pill.warn { color: var(--amber); border-color: rgba(245,158,11,.4); }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding: 14px 20px 0;
      max-width: 1240px;
      margin: 0 auto;
    }
    .tab-btn {
      background: var(--card);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 8px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 14px;
      font-weight: 500;
    }
    .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    main { max-width: 1240px; margin: 0 auto; padding: 16px 20px 48px; }
    .panel { display: none; }
    .panel.active { display: block; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      margin-bottom: 14px;
    }
    .kpi-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
    .kpi-val { font-size: 26px; font-weight: 700; margin-top: 4px; }
    .bar-bg { height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 8px; }
    .bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }
    pre {
      background: #080b11;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      overflow-x: auto;
      font-size: 12.5px;
      white-space: pre-wrap;
      word-break: break-word;
      margin: 8px 0 0;
    }
    input, textarea, select {
      width: 100%;
      background: #090d14;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
      font-size: 14px;
      font-family: inherit;
    }
    button.btn {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 9px 14px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }
    button.btn.secondary { background: var(--card2); border: 1px solid var(--border); color: var(--text); }
    button.btn.danger { background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.4); color: #fca5a5; padding: 4px 9px; font-size: 12px; }
    .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .chat-box { max-height: 420px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; margin-bottom: 12px; }
    .msg { padding: 10px 13px; border-radius: 10px; max-width: 85%; white-space: pre-wrap; font-size: 14px; }
    .msg.user { align-self: flex-end; background: #1d3b7a; }
    .msg.bot { align-self: flex-start; background: var(--card2); border: 1px solid var(--border); }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .badge.pass { background: rgba(34,197,94,.16); color: #86efac; }
    .badge.fail { background: rgba(239,68,68,.16); color: #fca5a5; }
    .muted { color: var(--muted); font-size: 13px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>⚡ Daz &amp; Trainer Console</span>
      <span id="hdr-trainer" class="pill">Loading...</span>
      <span id="hdr-prov" class="pill">...</span>
    </div>
    <div class="row">
      <button class="btn secondary" onclick="loadData()">↻ Refresh</button>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('overview', this)">Progress &amp; Stats</button>
    <button class="tab-btn" onclick="showTab('episodes', this)">Trainer Episodes</button>
    <button class="tab-btn" onclick="showTab('learnings', this)">Saved Lessons &amp; Facts</button>
    <button class="tab-btn" onclick="showTab('prompts', this)">Daz Instructions &amp; Prompts</button>
    <button class="tab-btn" onclick="showTab('chat', this)">Interact with Daz</button>
  </div>

  <main>
    <section id="tab-overview" class="panel active">
      <div class="grid" id="kpis"></div>
      <div class="card">
        <h3 style="margin-top:0">Category Progress</h3>
        <div class="grid" id="cat-cards"></div>
      </div>
      <div class="card">
        <h3 style="margin-top:0">Runtime Settings &amp; Last Tool Trace</h3>
        <div id="runtime-info" class="muted"></div>
        <pre id="last-trace">[]</pre>
      </div>
    </section>

    <section id="tab-episodes" class="panel">
      <div class="card">
        <h3 style="margin-top:0">Recent Trainer Episodes</h3>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Category</th>
                <th>Score</th>
                <th>Trainer Prompt</th>
                <th>Daz Reply</th>
                <th>Feedback / Lesson</th>
              </tr>
            </thead>
            <tbody id="episodes-body"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section id="tab-learnings" class="panel">
      <div class="card">
        <h3 style="margin-top:0">Teach Daz a New Rule</h3>
        <div class="row">
          <div style="flex:1;min-width:180px"><input id="new-topic" placeholder="Topic slug (e.g. concise_math)" /></div>
          <div style="flex:2;min-width:260px"><input id="new-lesson" placeholder="Rule/lesson for Daz to follow..." /></div>
          <button class="btn" onclick="addLesson()">Save Rule</button>
        </div>
      </div>
      <div class="card">
        <h3 style="margin-top:0">What Trainer &amp; Owner Saved (Learnings)</h3>
        <table>
          <thead><tr><th>Topic</th><th>Category</th><th>Lesson</th><th>Action</th></tr></thead>
          <tbody id="learnings-body"></tbody>
        </table>
      </div>
      <div class="card">
        <h3 style="margin-top:0">Shared Memory Facts</h3>
        <pre id="facts-pre">{}</pre>
      </div>
    </section>

    <section id="tab-prompts" class="panel">
      <div class="card">
        <h3 style="margin-top:0">Core System Prompt</h3>
        <pre id="core-prompt"></pre>
      </div>
      <div class="card">
        <h3 style="margin-top:0">Dynamic Instruction Modules</h3>
        <div id="modules-list"></div>
      </div>
      <div class="card">
        <h3 style="margin-top:0">Available Tools</h3>
        <div id="tools-list"></div>
      </div>
    </section>

    <section id="tab-chat" class="panel">
      <div class="card">
        <h3 style="margin-top:0">Chat Directly with Daz</h3>
        <div class="chat-box" id="chat-box">
          <div class="msg bot">Hey! Send a message here to test Daz live from the web console.</div>
        </div>
        <div class="row">
          <div style="flex:1"><input id="chat-input" placeholder="Ask Daz anything..." onkeydown="if(event.key==='Enter')sendChat()" /></div>
          <button class="btn" id="chat-send-btn" onclick="sendChat()">Send</button>
        </div>
      </div>
    </section>
  </main>

<script>
let DATA = null;

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}

async function loadData() {
  try {
    const res = await fetch('/api/dashboard');
    const data = await res.json();
    if (!res.ok || data.error) {
      document.getElementById('hdr-trainer').textContent = 'Error: ' + (data.error || res.status);
      document.getElementById('hdr-trainer').className = 'pill warn';
      return;
    }
    DATA = data;
    render();
  } catch (e) {
    document.getElementById('hdr-trainer').textContent = 'Load failed: ' + e;
    document.getElementById('hdr-trainer').className = 'pill warn';
  }
}

function render() {
  if (!DATA) return;
  const st = DATA.stats || {};
  const ts = DATA.trainer_status || {};
  const prov = DATA.active_provider || {};

  const hdrT = document.getElementById('hdr-trainer');
  hdrT.textContent = ts.enabled ? `Trainer: ON (~${ts.target_interval_sec}s)` : 'Trainer: PAUSED';
  hdrT.className = 'pill ' + (ts.enabled ? 'ok' : 'warn');
  document.getElementById('hdr-prov').textContent = `Daz LLM: ${prov.name || 'none'} (${prov.model || 'none'})`;

  const total = st.total_episodes || 0;
  const passed = st.total_passed || 0;
  const passRate = total ? Math.round((passed / total) * 100) : 0;

  document.getElementById('kpis').innerHTML = `
    <div class="card"><div class="kpi-label">Overall Avg Score</div><div class="kpi-val">${st.overall_avg_score || 0} / 10</div></div>
    <div class="card"><div class="kpi-label">Training Episodes</div><div class="kpi-val">${total}</div></div>
    <div class="card"><div class="kpi-label">Pass Rate (≥7/10)</div><div class="kpi-val">${passRate}% <span class="muted">(${passed}/${total})</span></div></div>
    <div class="card"><div class="kpi-label">Saved Lessons</div><div class="kpi-val">${(DATA.learnings || []).length}</div></div>
  `;

  const cats = st.by_category || {};
  document.getElementById('cat-cards').innerHTML = Object.entries(cats).map(([cat, info]) => {
    const avg = info.avg_score || 0;
    return `
      <div class="card" style="margin:0;background:var(--card2)">
        <div class="kpi-label">${esc(cat)}</div>
        <div style="font-size:20px;font-weight:700;margin-top:4px">${avg} / 10</div>
        <div class="muted">${info.passed || 0}/${info.total || 0} passed</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, avg * 10)}%"></div></div>
      </div>
    `;
  }).join('') || '<div class="muted">No training episodes recorded yet.</div>';

  document.getElementById('runtime-info').innerHTML =
    `Training Chat ID: <b>${esc(ts.training_chat_id || 'unset')}</b> · ` +
    `Random Group Reply: <b>${esc(ts.random_reply_chance)}%</b> · ` +
    `Wake Words: <b>${esc((ts.wake_words || []).join(', '))}</b>`;
  document.getElementById('last-trace').textContent = JSON.stringify(DATA.last_trace || [], null, 2);

  document.getElementById('episodes-body').innerHTML = (DATA.episodes || []).map(ep => `
    <tr>
      <td class="muted">${esc(String(ep.created_at || '').slice(0, 19))}</td>
      <td><b>${esc(ep.category)}</b></td>
      <td><span class="badge ${ep.passed ? 'pass' : 'fail'}">${ep.score}/10</span></td>
      <td>${esc(ep.prompt)}</td>
      <td>${esc(ep.daz_reply || '')}</td>
      <td>${esc(ep.feedback)}${ep.lesson_topic ? `<div class="muted">Lesson: ${esc(ep.lesson_topic)}</div>` : ''}</td>
    </tr>
  `).join('') || '<tr><td colspan="6" class="muted">No episodes yet.</td></tr>';

  document.getElementById('learnings-body').innerHTML = (DATA.learnings || []).map(l => `
    <tr>
      <td><b>${esc(l.topic)}</b></td>
      <td><span class="pill">${esc(l.category)}</span></td>
      <td>${esc(l.lesson)}</td>
      <td><button class="btn danger" onclick="deleteLesson('${esc(l.topic)}')">Delete</button></td>
    </tr>
  `).join('') || '<tr><td colspan="4" class="muted">No saved lessons yet.</td></tr>';

  document.getElementById('facts-pre').textContent = JSON.stringify(DATA.facts || {}, null, 2);

  const pr = DATA.prompts || {};
  document.getElementById('core-prompt').textContent = pr.core_prompt || '';
  document.getElementById('modules-list').innerHTML = (pr.modules || []).map(m => `
    <div style="margin-bottom:12px">
      <b>${esc(m.title)}</b> <span class="pill">${esc(m.module_key)} · ${esc(m.category)}</span>
      <pre>${esc(m.content)}</pre>
    </div>
  `).join('');
  document.getElementById('tools-list').innerHTML = (pr.tools || []).map(t => `
    <div style="padding:8px 0;border-bottom:1px solid var(--border)">
      <b>${esc(t.name)}</b> — <span class="muted">${esc(t.description)}</span>
    </div>
  `).join('');
}

async function addLesson() {
  const topic = document.getElementById('new-topic').value.trim();
  const lesson = document.getElementById('new-lesson').value.trim();
  if (!topic || !lesson) return alert('Enter both topic and lesson');
  await fetch('/api/learn', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({topic, lesson})
  });
  document.getElementById('new-topic').value = '';
  document.getElementById('new-lesson').value = '';
  loadData();
}

async function deleteLesson(topic) {
  await fetch('/api/forget_learning', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({topic})
  });
  loadData();
}

async function sendChat() {
  const inp = document.getElementById('chat-input');
  const btn = document.getElementById('chat-send-btn');
  const text = inp.value.trim();
  if (!text) return;
  const box = document.getElementById('chat-box');
  box.innerHTML += `<div class="msg user">${esc(text)}</div>`;
  inp.value = '';
  btn.disabled = true;
  box.scrollTop = box.scrollHeight;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({prompt: text})
    });
    const data = await res.json();
    box.innerHTML += `<div class="msg bot">${esc(data.text || data.error || 'No response')}</div>`;
  } catch (e) {
    box.innerHTML += `<div class="msg bot">Error: ${esc(e)}</div>`;
  } finally {
    btn.disabled = false;
    box.scrollTop = box.scrollHeight;
    loadData();
  }
}

loadData();
</script>
</body>
</html>
"""
