const NOTICE_INFO_MS = 6000;
const NOTICE_WARNING_MS = 7000;
const PROVIDER_LABELS = {
  openrouter: "OpenRouter API Key",
  openai: "OpenAI API Key",
  anthropic: "Anthropic API Key",
  bedrock: "AWS Bedrock API Key",
  custom: "API Key",
};

const PROVIDER_NAMES = {
  openrouter: "OpenRouter",
  openai: "OpenAI",
  anthropic: "Anthropic",
  bedrock: "AWS Bedrock",
  custom: "Custom",
};

const EXPECTED_ENV_VARS = {
  openrouter: "OPENROUTER_API_KEY",
  openai: "OPENAI_API_KEY",
  anthropic: "ANTHROPIC_API_KEY",
  bedrock: "AWS_BEARER_TOKEN_BEDROCK",
};

const MEMORY_STATUSES = ["current", "historical", "superseded", "archived"];
// User-selectable statuses. "superseded" is engine-managed (it implies a
// replacement chain) so it's never offered as a manual choice in the GUI.
const MEMORY_USER_STATUSES = ["current", "historical", "archived"];
const MEMORY_CONFIDENCES = ["high", "medium", "low"];
const MEMORY_SOURCES = ["user_defined", "model_extracted", "imported", "system"];
// Sane API-context default when switching to a cloud provider (local uses its
// own much smaller Local Server context). Only applied if the user hasn't set
// a deliberately larger value.
const CLOUD_DEFAULT_CONTEXT = 128000;
const LOCALISH_CONTEXT_CEILING = 32768;
const JOURNAL_ENTRY_TYPES = ["event", "preference", "topic", "tone", "open_thread", "follow_up", "reflection"];
const IMPORT_DETAIL_WINDOW = 160;

const state = {
  personas: [],
  current: null,
  prefs: {},
  pendingTransition: null,
  dirty: false,
  canUndo: false,
  originalEditable: null,
  currentTraits: [],
  secretsRows: new Map(),
  currentLantern: null,
  lanternBaseline: null,
  avatarModal: null,
  currentCoreAnchor: null,
  coreBaseline: {},
  memoryBrowse: { view: "active", kind: "fact", scope: "all", page: 0, pageSize: 25, total: 0, hasMore: false, items: [], shared: false },
  memoryDetailId: "",
  memoryBaselines: {},
  memoryUndoStamp: "",
  journalBrowse: { view: "active", type: "open_thread", page: 0, pageSize: 25, total: 0, hasMore: false, items: [] },
  journalDetailId: "",
  journalBaseline: {},
  journalUndoStamp: "",
  importPreview: {
    previewId: "",
    path: "",
    batch: null,
    selectedId: "",
    choices: {},
    continuationId: "",
    exchangeChoices: {},
    issueCursors: {},
    pendingIssueId: "",
    detail: null,
    staged: false,
    batchId: "",
    stagedAt: "",
    archiveConfirm: null,
    continuationPreflight: null,
    archiveStatus: {},
    checkingSavedImport: false,
  },
  importEnrichment: {
    job: null,
    loading: false,
    error: "",
  },
  taskBaselines: {},
  taskDrafts: [],
  taskOriginals: [],
  taskUndoStamp: "",
  scheduleDrafts: [],
  scheduleOriginals: [],
  scheduleUndoStamp: "",
  scheduleEditingKey: "",
  scheduleEditorBaseline: null,
  currentSkill: "",
};

let importEnrichmentPollTimer = null;

const fallbackApi = {
  async list_personas() {
    return [
      { name: "__base__", display_name: "Base Config", provider: "local", model: "base", is_base: true, running: false },
      { name: "kai", display_name: "Kai", provider: "openrouter", model: "Grok 4.2", running: false },
    ];
  },
  async load_persona(name) {
    return {
      name,
      display_name: name === "__base__" ? "Base Config" : "Kai",
      identity: {
        name: name === "__base__" ? "Pulse" : "Kai",
        user_name: "Lena",
        model: name === "__base__" ? "" : "Grok 4.2",
        system_prompt: "pywebview is not connected. Run python pulse_gui.py for live project data.",
        traits: ["read-only", "mock data"],
        relationship_context: "",
        voice_notes: "",
      },
      summary: {
        display_name: name === "__base__" ? "Base Config" : "Kai",
        user_name: "Lena",
        model_display: name === "__base__" ? "base" : "Grok 4.2",
        provider_model: "",
        provider_type: name === "__base__" ? "local" : "openrouter",
        base_url: "",
        max_context: "",
        provider_max_context: "",
        local_max_context: "16384",
        model_file: "",
        mmproj_file: "",
        server: {
          llama_cpp_dir: "C:\\llama-cpp",
          models_dir: "C:\\llama-cpp\\models",
          host: "127.0.0.1",
          port: 8012,
          gpu_layers: -1,
          flash_attention: true,
          parallel: 1,
        },
        temperature: 0.7,
        max_response_tokens: 2048,
        frequency_penalty: 0.4,
        presence_penalty: 0.2,
        top_p: 1.0,
        reasoning: true,
        reasoning_effort: "high",
        show_reasoning: false,
        max_tool_rounds: 8,
        context_budget: {
          recent_tail_exchanges: 2,
        },
        heartbeat: {
          interval_minutes: 30,
          randomize: true,
          interval_min_minutes: 30,
          interval_max_minutes: 60,
          quiet_hours_start: 23,
          quiet_hours_end: 8,
          debug: false,
        },
        tts: {},
      },
      skills: [
        { name: "lor", label: "Lor", icon: "LR", enabled: true },
        { name: "memory", label: "Memory", icon: "ME", enabled: true },
        { name: "tts", label: "Tts", icon: "TT", enabled: true },
        { name: "documents", label: "Documents", icon: "DO", enabled: true },
      ],
      channels: [
        { name: "lor", label: "Lor", enabled: true },
        { name: "telegram", label: "Telegram", enabled: true },
        { name: "toast", label: "Toast", enabled: true },
      ],
      key_status: {
        provider_type: name === "__base__" ? "local" : "openrouter",
        api_key_env: "API_KEY",
        expected_api_key_env: "OPENROUTER_API_KEY",
        api_key_set: false,
        provider_key_status: { openrouter: false, openai: false, anthropic: false },
        provider_key_sources: { openrouter: "missing", openai: "missing", anthropic: "missing" },
        api_key_source: "missing",
        telegram_key: "TELEGRAM_BOT_TOKEN",
        telegram_set: false,
        telegram_source: "missing",
        telegram_enabled: true,
      },
      config: {
        paths: { lor_data: "data/lor" },
        channels: {
          lor: { author_name: "Kai", model_name: "Grok 4.2", context_initial_lookback_hours: 72 },
        },
        context: { inject_skills: ["lantern"] },
        dev_tick: {
          enabled: false,
          interval_minutes: 720,
          schedule_time: "",
          max_rounds: 16,
        },
      },
      status: {
        running: false,
        phase: "browser fallback",
        uptime_seconds: 3723,
        telegram_connected: null,
        tts_ready: true,
        llm_available: true,
        next_heartbeat_in: 1234,
        scheduled_tasks: 2,
        last_tick_action: "silent",
      },
      paths: { config: "", persona_dir: "", avatar: "" },
    };
  },
  async get_prefs() { return {}; },
  async save_prefs() { return { ok: true }; },
  async create_persona(fields) {
    return {
      ok: true,
      name: fields?.slug || "new_persona",
      display_name: fields?.display_name || "New Persona",
      persona: {
        name: fields?.slug || "new_persona",
        display_name: fields?.display_name || "New Persona",
        provider: "local",
        model: "fallback",
        is_base: false,
        running: false,
      },
    };
  },
  // Writing desk demo data, so the window can be previewed without pywebview.
  async desk_overview() {
    return {
      ok: true,
      drafts: [{
        id: 1, title: "The Lighthouse", kind: "article", status: "with_human", word_count: 412,
        updated_at: "2026-11-29 21:10:00", version_count: 3, last_shared: { number: 3, created_at: "2026-11-29 21:10:00" },
        last_note: { author: "self", text: "next: the ending drags, tighten the last two paragraphs", created_at: "2026-11-29 21:12:00" },
        human_notes: { count: 1, last_at: "2026-11-29 22:00:00", revised_since: false },
      }],
      library: [{
        id: 2, title: "On Tea", kind: "essay", status: "finished", word_count: 1830, updated_at: "2026-03-02 12:00:00",
        finished_at: "2026-03-02 12:00:00", summary: "A short piece about the ritual of tea and slowing down in the afternoon.",
        published: true, venue: "Substack", version_count: 2, last_note: null, last_shared: null,
      }],
      archived: [],
    };
  },
  async desk_detail(_persona, docId) {
    const overview = await fallbackApi.desk_overview();
    const doc = [...overview.drafts, ...overview.library].find((d) => d.id === Number(docId));
    if (!doc) return { ok: false, error: "Not in the demo desk." };
    return {
      ok: true,
      doc: { ...doc, body: "# The Lighthouse\n\nThe keeper climbed the spiral stairs every night.\nNinety-two steps; he counted them anyway.\n\nThe sea was grey. The sea was loud and close." },
      notes: [
        { id: 2, author: "human", text: "Opening is lovely! The ending drags a bit.", created_at: "2026-11-29 22:00:00", version: 3 },
        { id: 1, author: "self", text: "next: the ending drags, tighten the last two paragraphs", created_at: "2026-11-29 21:12:00", version: null },
      ],
      versions: [
        { id: 3, number: 3, kind: "shared", label: null, word_count: 412, author: "self", created_at: "2026-11-29 21:10:00" },
        { id: 2, number: 2, kind: "named", label: "the quiet ending", word_count: 398, author: "self", created_at: "2026-11-29 20:40:00" },
        { id: 1, number: 1, kind: "autosave", label: null, word_count: 120, author: "self", created_at: "2026-11-29 19:02:00" },
      ],
      editing: null,
    };
  },
  async desk_diff(_persona, _docId, a) {
    return {
      ok: true, from: `v${a}`, to: "current text", same: false, truncated: false,
      stats: { lines_added: 1, lines_removed: 1, words_before: 398, words_after: 412 },
      diff: `--- v${a}\n+++ current text\n@@ -3,2 +3,2 @@\n The keeper climbed the spiral stairs every night.\n-The sea was grey.\n+The sea was grey. The sea was loud and close.`,
    };
  },
  async desk_add_note() { return { ok: false, error: "Run through pywebview to add notes." }; },
  async desk_delete_note() { return { ok: false, error: "Run through pywebview to delete notes." }; },
  async desk_restore_note() { return { ok: false, error: "Run through pywebview to restore notes." }; },
  async desk_edit_status() { return { ok: true, editing: null }; },
  async desk_edit_open() { return { ok: false, error: "Run through pywebview to edit in your editor." }; },
  async desk_edit_import() { return { ok: false, error: "Run through pywebview to bring edits in." }; },
  async desk_edit_discard() { return { ok: true }; },
  async import_openrouter_chat() { return { ok: false, error: "Run through pywebview to import OpenRouter chats." }; },
  async preview_conversation_import() { return { ok: false, error: "Run through pywebview to preview imports." }; },
  async get_import_preview_conversation() { return { ok: false, error: "Run through pywebview to inspect import previews." }; },
  async stage_import() { return { ok: false, error: "Run through pywebview to stage imports." }; },
  async list_import_batches() { return { ok: true, batches: [] }; },
  async resume_import_batch() { return { ok: false, error: "Run through pywebview to resume staged imports." }; },
  async update_import_curation() { return { ok: false, error: "Run through pywebview to save import choices." }; },
  async delete_import_batch() { return { ok: false, error: "Run through pywebview to manage staged imports." }; },
  async prepare_import_archive() { return { ok: false, error: "Run through pywebview to review archive additions." }; },
  async archive_import_batch() { return { ok: false, error: "Run through pywebview to add chats to the archive." }; },
  async prepare_import_continuation() { return { ok: false, error: "Run through pywebview to review a live continuation." }; },
  async get_import_enrichment_status() { return { ok: true, job: null, recovered_jobs: [] }; },
  async plan_import_enrichment() { return { ok: false, error: "Run through pywebview to plan enrichment." }; },
  async pause_import_enrichment() { return { ok: false, error: "Run through pywebview to pause enrichment." }; },
  async resume_import_enrichment() { return { ok: false, error: "Run through pywebview to resume enrichment." }; },
  // Browser-fallback archive notes: a Wren-sized sample so the Enrichment
  // window can be previewed outside pywebview. Nothing here touches disk.
  _enrSettings: { mode: "off", provider: "", endpoint: "", model: "", api_key_env: "", consent: "", token_cap: 0 },
  _enrPublic(s) {
    const named = ["openrouter", "openai", "anthropic"].includes(s.provider);
    let origin = "";
    try { origin = s.endpoint ? new URL(s.endpoint).origin : ""; } catch (_) { origin = ""; }
    const required = s.mode === "api" ? (named ? s.provider : origin) : "";
    const keyEnv = s.mode === "api" ? (s.api_key_env || ({ openrouter: "OPENROUTER_API_KEY", openai: "OPENAI_API_KEY", anthropic: "ANTHROPIC_API_KEY" })[s.provider] || "") : "";
    return {
      ...s, api_key_env: keyEnv, key: s.mode !== "api" ? "not_needed" : (s.provider === "openrouter" ? "present" : "missing"),
      required_consent: required, destination: s.mode === "api" ? required : origin,
      generation_spec: `archive-notes-v5|${s.mode}|${s.provider}|${s.endpoint}|${s.model}`,
    };
  },
  async get_archive_enrichment_overview() {
    const settings = this._enrPublic(this._enrSettings);
    const status = settings.mode === "off" ? "off" : "waiting";
    return {
      ok: true,
      overview: {
        source: "local-db", remote: false, remote_error: "", unsynced: [], running: false, settings,
        archive: { conversations: 32, messages: 1044, first_date: "2025-09-26T15:34:27+00:00", last_date: "2026-07-19T00:00:21+00:00" },
        tier1: { job_id: "enrich_demo", status: "completed", completed_chunks: 514, total_chunks: 514, failed_chunks: 0, progress_percent: 100, archive_changed: false },
        tier2: {
          status, job_id: "",
          detail: status === "off" ? "Archive notes are off. Keyword and semantic search still work." : "Not started for these settings yet. Runs when the companion is idle.",
          token_cap: settings.token_cap, model: settings.model, provider: settings.provider, destination: settings.destination,
        },
      },
    };
  },
  async preview_archive_enrichment(_persona, draft) {
    const s = { ...this._enrSettings, ...(draft || {}) };
    const settings = this._enrPublic(s);
    let gate = "";
    if (s.mode === "local" && !s.model) gate = "Name the model that writes the notes.";
    if (s.mode === "api") {
      if (!s.model) gate = "Name the model that writes the notes.";
      else if (s.consent !== settings.required_consent) gate = `API summaries need consent: set consent: "${settings.required_consent}".`;
    }
    const part = (conversations, chunks, rollups, low, high) => ({
      conversations, chunks, rollups, calls: chunks + rollups, transcript_tokens: 0,
      input_tokens_low: Math.round(low * 0.9), input_tokens_high: Math.round(high * 0.88),
      output_tokens_low: Math.round(low * 0.1), output_tokens_high: Math.round(high * 0.12),
      tokens_low: low, tokens_high: high, allowance: Math.round(high * 1.1) + 20000,
    });
    const estimate = s.mode === "off" ? null : {
      has_archive: true, order: "balanced", margin: 0.1, max_call_reserve: 20000, generation_spec: settings.generation_spec,
      total: part(32, 161, 29, 460128, 696384), remaining: part(32, 161, 29, 460128, 696384), pilot: part(5, 37, 8, 109750, 166700),
    };
    const rates = { "anthropic/claude-haiku-5.5": [0.1, 0.5], "anthropic/claude-sonnet-4.5": [3, 15] }[s.model];
    const cost = (p) => (rates ? {
      usd_low: (p.input_tokens_low * rates[0] + p.output_tokens_low * rates[1]) / 1e6,
      usd_high: (p.input_tokens_high * rates[0] + p.output_tokens_high * rates[1]) / 1e6,
    } : null);
    let pricing = { status: "off", costs: {}, detail: "" };
    if (s.mode === "local") pricing = { status: "free", costs: { pilot: { usd_low: 0, usd_high: 0 }, remaining: { usd_low: 0, usd_high: 0 } }, detail: "Runs on your own hardware: no API cost." };
    if (s.mode === "api") {
      pricing = s.provider === "openrouter" && rates
        ? { status: "priced", checked_at: new Date().toISOString(), detail: "", costs: { pilot: cost(estimate.pilot), remaining: cost(estimate.remaining), total: cost(estimate.total) } }
        : { status: "unavailable", costs: { pilot: null, remaining: null, total: null }, detail: s.provider === "openrouter" ? `OpenRouter doesn't list a fixed price for ${s.model || "this model"}.` : `Price unavailable for ${s.provider}: only token counts can be estimated.` };
    }
    return { ok: true, source: "local-db", preview: { settings, gate, estimate, pricing } };
  },
  async save_archive_enrichment_settings(_persona, draft) {
    const next = { ...this._enrSettings, ...(draft || {}) };
    const settings = this._enrPublic(next);
    if (next.mode === "api" && next.consent !== settings.required_consent) {
      return { ok: false, error: `Archive notes can't be saved yet: API summaries need consent: set consent: "${settings.required_consent}".` };
    }
    const changed = JSON.stringify(next) !== JSON.stringify(this._enrSettings);
    this._enrSettings = next;
    return { ok: true, changed, notice: changed ? "Saved. The new settings apply the next time this companion starts." : "No changes to save." };
  },
  async pause_tier2_enrichment() { return { ok: false, error: "Run through pywebview to pause archive notes." }; },
  async resume_tier2_enrichment() { return { ok: false, error: "Run through pywebview to resume archive notes." }; },
  async refresh_archive_enrichment_prices() { return { ok: true, checked_at: new Date().toISOString(), models: 0, error: "" }; },
  async get_import_archive_status() { return { ok: false, error: "Run through pywebview to inspect the archive." }; },
  async remove_import_archive_conversation() { return { ok: false, error: "Run through pywebview to correct the archive." }; },
  async list_reminders() { return { ok: false, error: "Run through pywebview to manage reminders." }; },
  async add_reminder() { return { ok: false, error: "Run through pywebview to manage reminders." }; },
  async delete_reminder() { return { ok: false, error: "Run through pywebview to manage reminders." }; },
  async save_reminders() { return { ok: false, error: "Run through pywebview to manage reminders." }; },
  async pick_openrouter_export() { return { ok: false, error: "Run through pywebview to pick files." }; },
  async pick_conversation_export() { return { ok: false, error: "Run through pywebview to pick files." }; },
  async preview_persona_save() { return { ok: false, error: "Run through pywebview to save." }; },
  async save_persona() { return { ok: false, error: "Run through pywebview to save." }; },
  async get_secrets() { return { ok: false, error: "Run through pywebview to edit secrets." }; },
  async save_secrets() { return { ok: false, error: "Run through pywebview to edit secrets." }; },
  async reveal_secret() { return { ok: false, error: "Run through pywebview to edit secrets." }; },
  async list_backups() {
    return {
      ok: true,
      backups: [
        {
          path: "gui_data/backups/kai/20260525_120000",
          created_at: "2026-05-25T12:00:00Z",
          reason: "pre-edit",
          files: ["config.yaml", "persona.yaml"],
        },
      ],
    };
  },
  async restore_backup() { return { ok: false, error: "Run through pywebview to restore backups." }; },
  async restore_last_backup() { return { ok: false, error: "Run through pywebview to undo." }; },
  async get_lantern() { return { ok: false, error: "Run through pywebview to read lantern." }; },
  async set_lantern() { return { ok: false, error: "Run through pywebview to update lantern." }; },
  async dim_lantern() { return { ok: false, error: "Run through pywebview to dim lantern." }; },
  async get_garden_summary() {
    const grid = Array.from({ length: 8 }, (_, y) => (
      Array.from({ length: 12 }, (_, x) => ({ x, y, emoji: ".", empty: true, tooltip: `Empty plot (${x}, ${y})` }))
    ));
    return { ok: true, width: 12, height: 8, plant_count: 0, wilted_count: 0, needs_water_count: 0, plants: [], grid };
  },
  async get_paint_gallery() { return { ok: true, total: 0, items: [], paintings_dir: "" }; },
  async get_web_search_status() {
    return {
      ok: true,
      ddgs_available: false,
      requests_available: false,
      tools: [
        { label: "Web search", status: "pywebview only", description: "Searches DuckDuckGo for current web results." },
        { label: "Image search", status: "pywebview only", description: "Finds image results." },
        { label: "Fetch URL", status: "pywebview only", description: "Reads a page through Jina Reader." },
      ],
    };
  },
  async get_sticker_summary() { return { ok: true, ready: false, count: 0, with_embeddings: 0, packs: [] }; },
  async get_tasks_summary() { return { ok: true, pending: 0, completed: 0, recent: [] }; },
  async list_tasks() { return { ok: true, tasks: [] }; },
  async add_task() { return { ok: false, error: "Run through pywebview to add tasks." }; },
  async update_task() { return { ok: false, error: "Run through pywebview to edit tasks." }; },
  async delete_task() { return { ok: false, error: "Run through pywebview to delete tasks." }; },
  async save_tasks() { return { ok: false, error: "Run through pywebview to save tasks." }; },
  async list_memories() { return { ok: false, error: "Run through pywebview to browse memories." }; },
  async get_memory_detail() { return { ok: false, error: "Run through pywebview to inspect memories." }; },
  async add_memory() { return { ok: false, error: "Run through pywebview to add memories." }; },
  async update_memory() { return { ok: false, error: "Run through pywebview to edit memories." }; },
  async delete_memory() { return { ok: false, error: "Run through pywebview to delete memories." }; },
  async list_journal_entries() { return { ok: false, error: "Run through pywebview to browse journal entries." }; },
  async get_journal_entry() { return { ok: false, error: "Run through pywebview to inspect journal entries." }; },
  async update_journal_entry() { return { ok: false, error: "Run through pywebview to edit journal entries." }; },
  async delete_journal_entry() { return { ok: false, error: "Run through pywebview to delete journal entries." }; },
  async restore_db_before_image() { return { ok: false, error: "Run through pywebview to undo database edits." }; },
  async get_core_anchor() { return { ok: false, error: "Run through pywebview to inspect core anchors." }; },
  async set_core_anchor() { return { ok: false, error: "Run through pywebview to edit core anchors." }; },
  async pick_voice_sample() { return { ok: false, error: "Run through pywebview to pick files." }; },
  async pick_folder() { return { ok: false, error: "Run through pywebview to pick folders." }; },
  async pick_model_file() { return { ok: false, error: "Run through pywebview to pick model files." }; },
  async get_log_tail() { return "Run through pywebview to read logs."; },
  async start_pulse() { return { ok: false, error: "Run through pywebview to start Pulse." }; },
  async stop_pulse() { return { ok: false, error: "Run through pywebview to stop Pulse." }; },
  async open_folder() { return { ok: false, error: "Run through pywebview to open folders." }; },
  async remote_unsynced() { return { ok: true, files: [] }; },
  async remote_sync_check() { return { ok: false, error: "Run through pywebview to reach the box." }; },
  async remote_sync_apply() { return { ok: false, error: "Run through pywebview to reach the box." }; },
  async remote_backup_state() { return { ok: false, error: "Run through pywebview to reach the box." }; },
  async remote_pull_backup() { return { ok: false, error: "Run through pywebview to reach the box." }; },
  async remote_restart() { return { ok: false, error: "Run through pywebview to reach the box." }; },
  async stop_all_and_close() { return { ok: false, error: "Run through pywebview." }; },
  async close_keep_running() { return { ok: false, error: "Run through pywebview." }; },
  async check_close_request() { return null; },
};

function api() {
  return window.pywebview?.api || fallbackApi;
}

function el(id) {
  return document.getElementById(id);
}

function fieldValue(id) {
  return el(id)?.value || "";
}

let noticeTimer = null;
let secretsBackdropPointerDown = false;
let lanternBackdropPointerDown = false;
let syncBackdropPointerDown = false;
let memoriesBackdropPointerDown = false;
let deskBackdropPointerDown = false;
let avatarBackdropPointerDown = false;
let journalBackdropPointerDown = false;
let importBackdropPointerDown = false;
let coreBackdropPointerDown = false;
let skillBackdropPointerDown = false;
let confirmBackdropPointerDown = false;
let newPersonaBackdropPointerDown = false;

function setNotice(message, kind = "info", autoHideMs = 0) {
  const box = el("notice");
  if (noticeTimer) { clearTimeout(noticeTimer); noticeTimer = null; }
  if (!message) {
    box.classList.add("hidden");
    return;
  }
  box.textContent = message;
  box.dataset.kind = kind;
  box.classList.remove("hidden");
  if (autoHideMs > 0) {
    noticeTimer = setTimeout(() => { box.classList.add("hidden"); noticeTimer = null; }, autoHideMs);
  }
}

function setFooterNotice(message) {
  const box = el("footerNotice");
  if (!box) return;
  if (!message) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = message;
  box.classList.remove("hidden");
}

function setDirty(value) {
  state.dirty = Boolean(value);
  const isBase = state.current?.name === "__base__";
  el("saveBtn").disabled = isBase || !state.dirty;
}

function setCanUndo(value) {
  state.canUndo = Boolean(value);
  const isBase = state.current?.name === "__base__";
  el("undoBtn").disabled = isBase || !state.canUndo;
}

function setBackupState() {
  const isBase = state.current?.name === "__base__";
  el("backupsBtn").disabled = !state.current || isBase;
}

function text(value, fallback = "") {
  return value === undefined || value === null || value === "" ? fallback : String(value);
}

function firstLetter(name) {
  return (name || "P").trim().slice(0, 1).toUpperCase();
}

function renderPersonaMenu() {
  const menu = el("personaMenu");
  menu.innerHTML = "";
  state.personas.forEach((persona) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.innerHTML = `<span>${persona.display_name}</span><small>${persona.provider || ""} ${persona.model || ""}${persona.remote ? " · on the box" : ""}</small>`;
    btn.addEventListener("click", () => {
      menu.classList.add("hidden");
      el("personaPicker").classList.remove("open");
      loadPersona(persona.name);
    });
    menu.appendChild(btn);
  });
  // Nudge brand-new users toward their first companion: glow the "+ New"
  // button while no real (non-base) persona exists yet.
  const hasRealPersona = state.personas.some((persona) => !persona.is_base);
  el("newPersonaBtn").classList.toggle("attention", !hasRealPersona);
}

function renderTuning(summary) {
  const s = summary || {};
  const sliders = [
    { label: "Temperature", key: "temperature", min: 0, max: 2, fmt: 2, tip: "How creative vs predictable. 0.7-0.85 is the sweet spot. Above 1.0 gets chaotic fast" },
    { label: "Max Response", key: "max_response_tokens", min: 256, max: 32768, fmt: 0, tip: "Max reply length in tokens. 2048-4096 is a good range; too high and replies can get rambly" },
    { label: "Freq Penalty", key: "frequency_penalty", min: 0, max: 2, fmt: 2, tip: "Discourages repeating the same words. 0.3-0.5 works well; above 1.0 can sound awkward" },
    { label: "Pres Penalty", key: "presence_penalty", min: 0, max: 2, fmt: 2, tip: "Encourages new topics. 0.1-0.3 is natural; too high and the companion jumps topics" },
    { label: "Top P", key: "top_p", min: 0, max: 1, fmt: 2, tip: "Word choice diversity. 0.95-1.0 is good. Lower values make responses safer but can feel flat" },
  ];

  let html = "";
  for (const sl of sliders) {
    const raw = s[sl.key];
    const val = parseFloat(raw);
    const ok = !isNaN(val);
    const pct = ok ? Math.min(100, Math.max(0, ((val - sl.min) / (sl.max - sl.min)) * 100)) : 0;
    const display = ok ? val.toFixed(sl.fmt) : "default";
    html += `<div class="slider-row" data-key="${sl.key}" data-min="${sl.min}" data-max="${sl.max}" data-fmt="${sl.fmt}" title="${escapeHtml(sl.tip)}">
      <span class="slider-label">${escapeHtml(sl.label)}</span>
      <div class="slider-track">
        <div class="slider-fill" style="width:${pct}%"></div>
        <div class="slider-handle" style="left:${ok ? pct : 0}%"></div>
      </div>
      <span class="slider-value${ok ? "" : " default"}">${escapeHtml(display)}</span>
    </div>`;
  }

  const reasoning = s.reasoning;
  const effort = text(s.reasoning_effort, "");
  const showR = s.show_reasoning;
  const rounds = text(s.max_tool_rounds, "default");
  const tail = text(s.context_budget?.recent_tail_exchanges, "2");
  const topK = text(s.top_k, "");

  html += `<div class="slider-row tuning-number-row" title="Top-K sampler. Local/OpenRouter/Anthropic can use it; OpenAI ignores it. Leave blank to use the provider default. 40 is common; Gemma recommends 64">
    <span class="slider-label">Top K</span>
    <input id="tuningTopK" class="tuning-inline-input" type="number" min="0" max="1000" placeholder="default" value="${escapeHtml(topK)}">
    <span class="tuning-number-spacer" aria-hidden="true"></span>
  </div>
  <div class="tuning-extras">
    <label class="check-label-inline" title="Let the model think step-by-step before answering. Uses more tokens but improves quality on complex tasks">
      <input id="tuningReasoning" type="checkbox" ${reasoning ? "checked" : ""}>
      Reasoning
    </label>
    <select id="tuningEffort" class="tuning-select" title="How hard the model thinks. High gives better answers but is slower and costs more. Some cheap models need this bumped up">
      <option value="" ${effort === "" ? "selected" : ""}>Default</option>
      <option value="low" ${effort === "low" ? "selected" : ""}>Low</option>
      <option value="medium" ${effort === "medium" ? "selected" : ""}>Medium</option>
      <option value="high" ${effort === "high" ? "selected" : ""}>High</option>
    </select>
    <label class="check-label-inline" title="Show the model's inner monologue in Telegram as an expandable blockquote. Fun for thinking models">
      <input id="tuningShowReasoning" type="checkbox" ${showR ? "checked" : ""}>
      Show Reasoning
    </label>
  </div>
  <div class="tuning-extras tuning-context-row">
    <label class="tuning-inline-label" title="Message pairs kept word-for-word after summarization. 2-4 is good; keeps continuity without eating up context">
      Recent Tail Exchanges
      <input id="tuningTailExchanges" class="tuning-inline-input" type="number" min="1" max="10" value="${escapeHtml(tail)}">
    </label>
    <label class="tuning-inline-label" title="How many tool calls the model can chain per turn. Default 8 is good; higher lets it do more autonomously but takes longer">
      Max Tool Rounds
      <input id="tuningMaxRounds" class="tuning-inline-input" type="number" min="1" max="32" value="${escapeHtml(rounds)}">
    </label>
  </div>`;

  el("tuningGrid").innerHTML = html;
  syncTuningProviderHints();
  wireTuningControls();
}

function syncTuningProviderHints() {
  const providerType = selectedProviderType(state.current?.key_status || {});
  const reasoningLabel = el("tuningReasoning")?.closest("label");
  const effortField = el("tuningEffort");
  const showLabel = el("tuningShowReasoning")?.closest("label");

  if (providerType === "anthropic" || providerType === "bedrock") {
    const hint = "Anthropic thinking summaries are not currently requested or displayed by Pulse. This setting is saved for future support, but Claude API reasoning will not appear yet.";
    if (reasoningLabel) reasoningLabel.title = hint;
    if (effortField) effortField.title = "Saved for future Anthropic thinking support. Pulse currently does not send Anthropic adaptive thinking or effort parameters.";
    if (showLabel) showLabel.title = "Anthropic thinking summaries are not currently displayed by Pulse. For now, Show Reasoning only works with local/OpenRouter/OpenAI paths that expose reasoning.";
    return;
  }

  if (reasoningLabel) {
    reasoningLabel.title = "Let the model think step-by-step before answering. Uses more tokens but improves quality on complex tasks";
  }
  if (effortField) {
    effortField.title = "How hard the model thinks. High gives better answers but is slower and costs more. Some cheap models need this bumped up";
  }
  if (showLabel) {
    showLabel.title = "Show the model's inner monologue in Telegram as an expandable blockquote. Fun for thinking models";
  }
}

function renderStatus(status) {
  const pill = el("statusPill");
  const label = pill.querySelector("span");
  const pulse = document.querySelector(".brand-pulse");
  pill.classList.remove("running", "warning", "stopped");
  if (status?.remote) {
    renderRemoteStatus(status, pill, label, pulse);
  } else if (status?.phase === "stopping") {
    pill.classList.add("warning");
    label.textContent = "Stopping...";
    pulse?.classList.remove("flatline");
  } else if (status?.running) {
    pill.classList.add(status.stale ? "warning" : "running");
    label.textContent = status.stale
      ? "Unresponsive"
      : status.source === "status-file" ? "Running (external)" : "Running";
    pulse?.classList.remove("flatline");
  } else {
    pill.classList.add("stopped");
    label.textContent = text(status?.phase, "Stopped");
    pulse?.classList.add("flatline");
  }
}

// A persona that lives on the home server: status, Start/Stop and the log come
// from the box; settings are edited here and sent over with Sync (⇅).
function isRemotePersona(data = state.current) {
  return Boolean(data?.remote);
}

function renderRemoteStatus(status, pill, label, pulse) {
  const phase = text(status.phase, "stopped");
  if (status.unknown || status.remote_error) {
    pill.classList.add(status.unknown ? "stopped" : "warning");
    label.textContent = status.remote_error ? "Box unreachable" : "Checking box...";
    pill.title = status.remote_error || "";
  } else if (phase === "starting" || phase === "stopping") {
    pill.classList.add("warning");
    label.textContent = `${phase === "starting" ? "Starting" : "Stopping"}... · box`;
    pill.title = "";
  } else if (status.running) {
    pill.classList.add("running");
    label.textContent = "Running · box";
    pill.title = "";
  } else {
    pill.classList.add("stopped");
    label.textContent = "Stopped · box";
    pill.title = "";
  }
  pulse?.classList.toggle("flatline", !status.running);
}

function renderRemoteChrome(data) {
  const remote = isRemotePersona(data);
  el("openFolderBtn").classList.toggle("hidden", remote);
  el("syncBtn").classList.toggle("hidden", !remote);
  el("statusPill").title = "";
  setSyncDot(remote ? data.remote.unsynced || [] : []);
}

function setSyncDot(files) {
  const btn = el("syncBtn");
  const pending = Array.isArray(files) && files.length > 0;
  btn.classList.toggle("has-changes", pending);
  btn.title = pending
    ? `Saved on the PC but not on the box yet: ${files.join(", ")}. Click to sync.`
    : "Sync with the box: settings both ways, and pull the latest backup";
}

function selectedProviderType(status = {}) {
  const field = el("providerType");
  return field?.value || status.provider_type || state.current?.summary?.provider_type || "local";
}

function normalizeKeyStatus(status = {}) {
  const providerType = selectedProviderType(status);
  const providerChanged = Boolean(status.provider_type) && status.provider_type !== providerType;
  const expected = status.provider_type === providerType
    ? status.expected_api_key_env || EXPECTED_ENV_VARS[providerType] || ""
    : EXPECTED_ENV_VARS[providerType] || "";
  const telegramChannel = state.current?.channels?.find((item) => item.name === "telegram");
  const apiKeyEnv = providerChanged ? "" : status.api_key_env || "";
  const configuredKeyMatches = Boolean(apiKeyEnv && apiKeyEnv === expected);
  const providerKeyStatus = status.provider_key_status || {};
  const providerKeySet = providerKeyStatus[providerType];
  const knownProviderKeys = new Set(Object.values(EXPECTED_ENV_VARS));
  const apiKeyMismatch = (
    !providerChanged
    && Boolean(apiKeyEnv)
    && Boolean(expected)
    && knownProviderKeys.has(apiKeyEnv)
    && apiKeyEnv !== expected
  );
  return {
    provider_type: providerType,
    api_key_env: apiKeyEnv,
    expected_api_key_env: expected,
    api_key_mismatch: apiKeyMismatch,
    api_key_set: !providerChanged && Boolean(apiKeyEnv)
      ? Boolean(status.api_key_set)
      : providerKeySet !== undefined
      ? Boolean(providerKeySet)
      : providerChanged && providerType !== "local" && !configuredKeyMatches
        ? false
        : Boolean(status.api_key_set),
    provider_key_status: providerKeyStatus,
    provider_key_sources: status.provider_key_sources || {},
    api_key_source: status.api_key_source || "missing",
    telegram_key: status.telegram_key || "TELEGRAM_BOT_TOKEN",
    telegram_set: Boolean(status.telegram_set),
    telegram_source: status.telegram_source || "missing",
    telegram_enabled: telegramChannel ? Boolean(telegramChannel.enabled) : Boolean(status.telegram_enabled),
  };
}

function currentKeyStatus() {
  return normalizeKeyStatus(state.current?.key_status || {});
}

function providerKeyEnv(status) {
  return status.api_key_env || status.expected_api_key_env || "";
}

function providerKeyMissing(status = currentKeyStatus()) {
  return status.provider_type !== "local" && !status.api_key_set;
}

function renderProcessButton(data) {
  const btn = el("pulseToggle");
  const isBase = data?.name === "__base__";
  const status = data?.status || {};
  const active = Boolean(status.running) && !status.stale;
  const stopping = status.phase === "stopping";
  const keyStatus = currentKeyStatus();
  const missingKey = providerKeyMissing(keyStatus);
  const summary = data?.summary || state.current?.summary || {};
  const providerType = summary.provider_type || "local";
  const missingLocalModel = providerType === "local" && !text(summary.model_file).trim();

  if (active || stopping) {
    btn.textContent = stopping ? "Stopping..." : "■ Stop";
    btn.className = "hero-stop-btn";
    btn.disabled = isBase || stopping;
    btn.title = "";
  } else if (status.remote && (status.unknown || status.remote_error)) {
    btn.textContent = "▶ Start";
    btn.className = "hero-start-btn";
    btn.disabled = true;
    btn.title = status.remote_error
      ? `Can't reach the box: ${status.remote_error}`
      : "Checking the box...";
  } else {
    btn.textContent = "▶ Start";
    btn.className = "hero-start-btn";
    btn.disabled = isBase || missingKey || missingLocalModel;
    btn.title = missingKey
      ? `API key missing - set ${providerKeyEnv(keyStatus) || "provider.api_key_env"} in .env to start`
      : missingLocalModel
        ? "No local model file set - choose a .gguf in Local Server settings before starting"
        : "";
  }
}

function formatDuration(value) {
  const seconds = Math.max(0, Number(value) || 0);
  if (seconds < 60) return `${seconds}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  return `${hours}h ${minutes}m`;
}

function formatCountdown(value) {
  const seconds = Math.max(0, Number(value) || 0);
  if (seconds <= 0) return "now";
  if (seconds < 60) return "<1m";
  if (seconds < 3600) return `${Math.ceil(seconds / 60)}m`;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.ceil((seconds % 3600) / 60);
  return minutes >= 60 ? `${hours + 1}h` : `${hours}h ${minutes}m`;
}

function formatTimeAgo(iso) {
  if (!iso) return "never";
  const when = new Date(iso).getTime();
  if (Number.isNaN(when)) return "unknown";
  const diff = Math.max(0, Math.floor((Date.now() - when) / 1000));
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  return `${Math.floor(diff / 3600)}h ${Math.floor((diff % 3600) / 60)}m ago`;
}

function formatBackupTime(iso) {
  if (!iso) return "Unknown time";
  const when = new Date(iso);
  if (Number.isNaN(when.getTime())) return iso;
  return when.toLocaleString([], {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function humanizeReason(reason) {
  const map = { "pre-edit": "Before save", "pre-restore": "Before restore" };
  if (!reason) return "Backup";
  return map[reason] || reason.replace(/[-_]/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

function runtimeState(value, labels) {
  if (value === true) return labels.true;
  if (value === false) return labels.false;
  return labels.nullish;
}

function runtimeRows(status, summary) {
  const telegram = runtimeState(status?.telegram_connected, {
    true: "Connected",
    false: "Disconnected",
    nullish: "Not configured",
  });
  const tts = runtimeState(status?.tts_ready, {
    true: "Ready",
    false: "Warming up",
    nullish: "Not configured",
  });
  const llm = runtimeState(status?.llm_available, {
    true: "Available",
    false: "Unavailable",
    nullish: "Unknown",
  });
  return [
    ["Phase", text(status?.phase, status?.running ? "running" : "stopped")],
    ["PID", text(status?.pid, "none")],
    ["Uptime", status?.uptime_seconds != null ? formatDuration(status.uptime_seconds) : "-"],
    ["Provider", text(summary.provider_type, "unknown")],
    ["Model", text(summary.provider_model || summary.model_display, "not set")],
    ["Telegram", telegram],
    ["TTS", tts],
    ["LLM", llm],
    ["Next heartbeat", status?.next_heartbeat_in != null ? formatCountdown(status.next_heartbeat_in) : "-"],
    ["Tasks scheduled", text(status?.scheduled_tasks, "0")],
    ["Last activity", formatTimeAgo(status?.last_activity_at || status?.last_heartbeat)],
    ["Last tick", formatTimeAgo(status?.last_tick_at)],
    ["Last action", text(status?.last_tick_action, "none")],
    ["Last error", text(status?.last_error, "none")],
  ];
}

function renderRuntime(status, summary) {
  el("runtimeGrid").innerHTML = runtimeRows(status || {}, summary || {}).map(([k, v]) => (
    `<div class="runtime-item"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`
  )).join("");
}

function renderSkills(skills) {
  const grid = el("skillsGrid");
  if (!skills?.length) {
    grid.innerHTML = `<div class="runtime-item"><span>No skills discovered</span><strong></strong></div>`;
    return;
  }
  const editable = state.current?.name && state.current.name !== "__base__";
  grid.innerHTML = skills.map((skill) => `
    <div class="skill-card ${skill.enabled ? "on" : ""} ${editable ? "" : "disabled"}"
      data-skill="${escapeHtml(skill.name)}" role="button"
      aria-disabled="${editable ? "false" : "true"}" tabindex="${editable ? "0" : "-1"}">
      <div class="skill-icon">${escapeHtml(skill.icon)}</div>
      <div class="skill-info">
        <div class="skill-name">${escapeHtml(skill.label)}</div>
        <div class="skill-state">${skill.enabled ? "Enabled" : "Disabled"}</div>
      </div>
      <button class="skill-toggle" type="button"
        data-skill-toggle="${escapeHtml(skill.name)}"
        aria-label="${skill.enabled ? "Disable" : "Enable"} ${escapeHtml(skill.label)}"
        aria-pressed="${skill.enabled ? "true" : "false"}" ${editable ? "" : "disabled"}></button>
    </div>
  `).join("");
  grid.querySelectorAll(".skill-card").forEach((card) => {
    card.addEventListener("click", () => {
      if (!editable) return;
      openSkillDialog(card.dataset.skill);
    });
    card.addEventListener("keydown", (event) => {
      if (!editable || (event.key !== "Enter" && event.key !== " ")) return;
      event.preventDefault();
      openSkillDialog(card.dataset.skill);
    });
  });
  grid.querySelectorAll(".skill-toggle").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      if (!editable) return;
      const skill = currentSkill(button.dataset.skillToggle);
      if (!skill) return;
      skill.enabled = !skill.enabled;
      renderSkills(state.current.skills);
      setDirty(hasEditableChanges());
    });
  });
}

function currentSkill(name) {
  return state.current?.skills?.find((item) => item.name === name) || null;
}

function skillLabel(skill) {
  return skill?.label || (skill?.name || "Skill").replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
}

function lorDataPath() {
  return text(state.current?.config?.paths?.lor_data);
}

function setLorDataPath(value) {
  state.current.config = state.current.config || {};
  state.current.config.paths = state.current.config.paths || {};
  state.current.config.paths.lor_data = value;
}

function lorConfig() {
  state.current.config = state.current.config || {};
  state.current.config.channels = state.current.config.channels || {};
  state.current.config.channels.lor = state.current.config.channels.lor || {};
  return state.current.config.channels.lor;
}

function lorAuthorValue() {
  const lor = state.current?.config?.channels?.lor || {};
  return text(lor.author_name);
}

function lorAuthorFallback() {
  return text(state.current?.identity?.name || state.current?.display_name || state.current?.name, "Companion");
}

function lorModelValue() {
  const lor = state.current?.config?.channels?.lor || {};
  return text(lor.model_name);
}

function lorModelFallback() {
  return text(state.current?.summary?.provider_model || state.current?.summary?.model_display, "not set");
}

function lorLookbackHours() {
  const lor = state.current?.config?.channels?.lor || {};
  return lor.context_initial_lookback_hours ?? 72;
}

function setLorChannelField(key, value) {
  const lor = lorConfig();
  lor[key] = value;
}

function contextInjectSkills() {
  const skills = state.current?.config?.context?.inject_skills;
  return Array.isArray(skills) ? [...skills] : [];
}

function skillContextInjected(skillName) {
  return contextInjectSkills().includes(skillName);
}

function setSkillContextInjected(skillName, enabled) {
  state.current.config = state.current.config || {};
  state.current.config.context = state.current.config.context || {};
  const current = contextInjectSkills().filter((name) => name !== skillName);
  if (enabled) current.push(skillName);
  state.current.config.context.inject_skills = current;
}

function devTickConfig() {
  state.current.config = state.current.config || {};
  state.current.config.dev_tick = state.current.config.dev_tick || {};
  return state.current.config.dev_tick;
}

function devTickValue(key, fallback = "") {
  const devTick = state.current?.config?.dev_tick || {};
  return devTick[key] ?? fallback;
}

function setDevTickField(key, value) {
  devTickConfig()[key] = value;
}

function recallConfig() {
  state.current.config = state.current.config || {};
  state.current.config.context = state.current.config.context || {};
  state.current.config.context.recall = state.current.config.context.recall || {};
  return state.current.config.context.recall;
}

// Fallbacks mirror config.yaml's base recall defaults, so an untouched dialog
// shows real values whether or not the persona overrides them.
function recallValue(key, fallback) {
  const recall = state.current?.config?.context?.recall || {};
  return recall[key] ?? fallback;
}

function setRecallField(key, value) {
  recallConfig()[key] = value;
}

function mcpServersValue() {
  const list = state.current?.config?.skills?.mcp?.servers;
  return Array.isArray(list) ? list : [];
}

function stagedMcpServers() {
  state.current.config = state.current.config || {};
  state.current.config.skills = state.current.config.skills || {};
  state.current.config.skills.mcp = state.current.config.skills.mcp || {};
  if (!Array.isArray(state.current.config.skills.mcp.servers)) {
    state.current.config.skills.mcp.servers = [];
  }
  return state.current.config.skills.mcp.servers;
}

function ttsConfig() {
  state.current.config = state.current.config || {};
  state.current.config.tts = state.current.config.tts || {};
  return state.current.config.tts;
}

function ttsRuntimeValue(key, fallback) {
  const tts = state.current?.config?.tts || {};
  return tts[key] ?? fallback;
}

function setTtsRuntimeField(key, value) {
  ttsConfig()[key] = value;
}

function ttsSkillMode() {
  const tts = state.current?.config?.tts || {};
  const hasDescription = Boolean(text(tts.voice_description).trim());
  const hasSample = Boolean(text(tts.voice_sample).trim());
  const hasSampleText = Boolean(text(tts.voice_sample_text).trim());
  if (hasSample && hasSampleText) return "Clone mode";
  if (hasDescription) return "Design mode";
  return "Not configured";
}

function ttsSkillModel() {
  const engine = state.current?.summary?.tts_engine || {};
  const mode = ttsSkillMode();
  if (mode === "Clone mode") return engine.clone_model || "Qwen3-TTS clone model";
  if (mode === "Design mode") return engine.design_model || "Qwen3-TTS VoiceDesign";
  return engine.design_model || "Qwen3-TTS VoiceDesign";
}

function ttsSkillBackend() {
  const engine = state.current?.summary?.tts_engine || {};
  return engine.engine || "Qwen3-TTS";
}

function ttsSkillBackendNote() {
  const engine = state.current?.summary?.tts_engine || {};
  return engine.backend_note || "Uses faster-qwen3-tts when installed; otherwise falls back to upstream qwen_tts.";
}

function ttsSkillDescription() {
  const mode = ttsSkillMode();
  if (mode === "Clone mode") return "Reference audio and transcript are set.";
  if (mode === "Design mode") return "Voice description is set; samples will vary slightly.";
  return "Add a voice description, or choose a reference sample in the TTS section.";
}

function renderSkillDialogBody(skill) {
  if (skill?.name === "dev") {
    return `
      <div class="skill-setting-stack">
        <label class="check-row skill-setting-check" title="Let this companion periodically inspect Pulse code and suggest improvements. Changes still require human review.">
          <span>Autonomous dev tick</span>
          <input id="skillDevTickEnabled" type="checkbox" ${devTickValue("enabled", false) ? "checked" : ""}>
        </label>
        <p class="field-hint">Runs only when the persona is restarted with Dev Tick enabled.</p>
      </div>
      <div class="skill-setting-grid">
        <label class="sample-path-label" title="Minutes between autonomous dev checks when no daily schedule time is set.">Interval Minutes
          <input id="skillDevTickInterval" type="number" min="1" max="10080" step="1" value="${escapeHtml(String(devTickValue("interval_minutes", 720)))}">
        </label>
        <label class="sample-path-label" title="Optional local 24-hour time for one daily dev check. Leave blank to use the interval.">Daily Schedule Time
          <input id="skillDevTickSchedule" type="time" value="${escapeHtml(text(devTickValue("schedule_time", "")))}">
        </label>
      </div>
      <div class="skill-setting-stack">
        <label class="sample-path-label" title="Maximum tool-calling rounds for one autonomous dev session.">Max Rounds
          <input id="skillDevTickMaxRounds" type="number" min="1" max="32" step="1" value="${escapeHtml(String(devTickValue("max_rounds", 16)))}">
        </label>
      </div>
    `;
  }

  if (skill?.name === "mcp") {
    return `
      <div class="skill-setting-stack">
        <div id="skillMcpRows">${renderMcpServerRows()}</div>
        <button id="skillMcpAdd" class="subtle-wide-btn" type="button">Add MCP Server</button>
        <p class="field-hint">Fill either a local command or a remote URL per server, not both. Env vars can be added by hand in config.yaml. Servers connect when the persona starts.</p>
      </div>
    `;
  }

  if (skill?.name === "lantern") {
    return `
      <div class="skill-setting-stack">
        <label class="check-row skill-setting-check" title="Injects the current lantern state into model context on each turn. Takes effect after restart.">
          <span>Inject lantern into context</span>
          <input id="skillLanternContextInject" type="checkbox" ${skillContextInjected("lantern") ? "checked" : ""}>
        </label>
        <div class="skill-empty-settings">
          <strong>Lantern content lives in Continuity</strong>
          <span>Use the Continuity section to view, dim, clear, or update the lantern itself.</span>
        </div>
      </div>
    `;
  }

  if (skill?.name === "garden") {
    return `
      <div class="skill-setting-stack">
        <label class="check-row skill-setting-check" title="Injects a compact garden status into model context on each turn. Takes effect after restart.">
          <span>Inject garden into context</span>
          <input id="skillGardenContextInject" type="checkbox" ${skillContextInjected("garden") ? "checked" : ""}>
        </label>
        <div id="skillGardenPreview" class="skill-garden-preview">
          <div class="skill-empty-settings">
            <strong>Loading garden</strong>
            <span>Reading the current garden grid...</span>
          </div>
        </div>
        <div class="skill-empty-settings">
          <strong>Companion-tended for now</strong>
          <span>Planting, watering, and pruning are still companion tool actions.</span>
        </div>
      </div>
    `;
  }

  if (skill?.name === "paint") {
    return `
      <div class="skill-setting-stack">
        <div id="skillPaintGallery" class="skill-paint-gallery">
          <div class="skill-empty-settings">
            <strong>Loading gallery</strong>
            <span>Reading recent paintings...</span>
          </div>
        </div>
        <div class="skill-empty-settings">
          <strong>Companion-painted for now</strong>
          <span>Starting, editing, and finishing paintings are still companion tool actions.</span>
        </div>
      </div>
    `;
  }

  if (skill?.name === "web_search") {
    return `
      <div class="skill-setting-stack">
        <div id="skillWebStatus" class="skill-tool-panel">
          <div class="skill-empty-settings">
            <strong>Loading web tools</strong>
            <span>Checking local dependencies...</span>
          </div>
        </div>
      </div>
    `;
  }

  if (skill?.name === "memory") {
    return `
      <div class="skill-setting-stack">
        <label class="check-row skill-setting-check" title="Automatically surface memories relevant to the current message, without the companion having to search. Takes effect after restart.">
          <span>Passive recall</span>
          <input id="skillRecallEnabled" type="checkbox" ${recallValue("enabled", true) ? "checked" : ""}>
        </label>
        <label class="sample-path-label" title="How many similarity-matched memories to surface per message (the 'Possibly relevant' hints). Default 6.">Recall Top-K
          <input id="skillRecallTopK" type="number" min="1" max="50" step="1" value="${escapeHtml(String(recallValue("top_k", 6)))}">
        </label>
        <p class="field-hint">Passive recall pulls in memories similar to what the human just said. Top-K caps how many hints appear each turn. Other tuning (similarity threshold, recency) lives in config.yaml.</p>
      </div>
      <div class="skill-setting-stack">
        <div class="skill-empty-settings">
          <strong>Memory browsing lives in Continuity</strong>
          <span>Use Continuity to browse, add, edit, archive, or restore memories. This skill controls whether the companion can use memory tools.</span>
        </div>
        <button id="skillOpenMemories" class="subtle-wide-btn" type="button">Open Memories</button>
      </div>
    `;
  }

  if (skill?.name === "journal") {
    return `
      <div class="skill-setting-stack">
        <div class="skill-empty-settings">
          <strong>Journal browsing lives in Continuity</strong>
          <span>Use Continuity to browse, edit, resolve, or delete journal entries. This skill controls whether the companion can use journal tools.</span>
        </div>
        <button id="skillOpenJournal" class="subtle-wide-btn" type="button">Open Journal</button>
      </div>
    `;
  }

  if (skill?.name === "tts") {
    return `
      <div class="skill-setting-stack">
        <div class="skill-setting-stack">
          <label class="check-row skill-setting-check" title="Load the voice model during Pulse startup instead of waiting for the first voice request.">
            <span>Preload voice model at startup</span>
            <input id="skillTtsPreload" type="checkbox" ${ttsRuntimeValue("preload", false) === true ? "checked" : ""}>
          </label>
          <p class="field-hint">Off (recommended) loads the model on the first voice request. On loads it during Pulse startup for faster first speech and higher idle RAM use.</p>
        </div>
        <div class="skill-setting-stack">
          <label class="sample-path-label" title="Release the voice model and CUDA graphs after this many minutes without voice generation. Set to 0 to keep them resident.">Idle Unload (minutes)
            <input id="skillTtsIdleUnload" type="number" min="0" max="1440" step="1" value="${escapeHtml(String(ttsRuntimeValue("idle_unload_minutes", 5)))}">
          </label>
          <p class="field-hint">Releases the voice model after this many unused minutes. 0 keeps it loaded until Pulse stops.</p>
        </div>
        <div class="skill-setting-summary">
          <div><span>Mode</span><strong>${escapeHtml(ttsSkillMode())}</strong></div>
          <div><span>Tool</span><strong>speak</strong></div>
        </div>
        <div class="skill-setting-summary">
          <div><span>Active model</span><strong>${escapeHtml(ttsSkillModel())}</strong></div>
          <div><span>Backend</span><strong>${escapeHtml(ttsSkillBackend())}</strong></div>
        </div>
        <div class="skill-empty-settings">
          <strong>${escapeHtml(ttsSkillDescription())}</strong>
          <span>${escapeHtml(ttsSkillBackendNote())} Model choice is fixed for now; future versions may expose more TTS backends here.</span>
        </div>
        <button id="skillOpenTtsSection" class="subtle-wide-btn" type="button">Edit Voice Identity</button>
      </div>
    `;
  }

  if (skill?.name === "sticker") {
    return `
      <div class="skill-setting-stack">
        <div id="skillStickerSummary" class="skill-tool-panel">
          <div class="skill-empty-settings">
            <strong>Loading stickers</strong>
            <span>Checking the sticker database...</span>
          </div>
        </div>
        <div class="skill-empty-settings">
          <strong>Companion-sent for now</strong>
          <span>Stickers are selected by mood or situation through companion tools.</span>
        </div>
      </div>
    `;
  }

  if (skill?.name === "tasks") {
    return `
      <div class="skill-setting-stack">
        <label class="check-row skill-setting-check" title="Injects a compact numbered pending-task list into model context on each turn. Save from the main footer; takes effect after restart.">
          <span>Inject pending tasks into context</span>
          <input id="skillTasksContextInject" type="checkbox" ${skillContextInjected("tasks") ? "checked" : ""}>
        </label>
        <div id="skillTasksSummary" class="skill-tool-panel">
          <div class="skill-empty-settings">
            <strong>Loading tasks</strong>
            <span>Reading the current task list...</span>
          </div>
        </div>
        <div id="skillTasksEditor" class="skill-tool-panel">
          <div class="skill-empty-settings">
            <strong>Loading task editor</strong>
            <span>Preparing editable checklist...</span>
          </div>
        </div>
      </div>
    `;
  }

  if (skill?.name === "schedule") {
    return `
      <div class="skill-setting-stack">
        <div id="skillScheduleSummary" class="skill-tool-panel">
          <div class="skill-empty-settings">
            <strong>Loading reminders</strong>
            <span>Reading active scheduled reminders...</span>
          </div>
        </div>
        <div class="skill-tool-card task-editor-card">
          <div class="skill-garden-head schedule-add-head">
            <span id="scheduleEditorTitle">Add reminder</span>
            <div class="schedule-head-actions">
              <strong id="scheduleEditorStageLabel">Staged until Save</strong>
              <button id="scheduleCancelEditBtn" class="schedule-cancel-edit hidden" type="button">Cancel edit</button>
            </div>
          </div>
          <div id="skillScheduleNotice" class="schedule-local-status hidden"></div>
          <div class="task-add-row schedule-add-row">
            <label class="task-editor-field wide" title="What should this persona remind you about or follow up on?">
              <span>Reminder</span>
              <input id="scheduleTaskText" type="text" placeholder="What should happen later?">
            </label>
            <label class="task-editor-field" title="Choose whether this is a one-time reminder or a recurring schedule.">
              <span>Type</span>
              <select id="scheduleMode">
                <option value="once">One-time</option>
                <option value="daily">Daily</option>
                <option value="weekly">Weekly</option>
                <option value="monthly">Monthly</option>
                <option value="yearly">Yearly</option>
              </select>
            </label>
            <label class="task-editor-field" title="Priority shown to the companion when the reminder is due.">
              <span>Priority</span>
              <select id="schedulePriority">
                <option value="routine">Routine</option>
                <option value="urgent">Urgent</option>
                <option value="creative">Creative</option>
              </select>
            </label>
            <div class="schedule-detail-block">
              <div id="scheduleOnceFields" class="schedule-detail-grid">
                <label class="task-editor-field" title="Local time for the one-time reminder.">
                  <span>Time</span>
                  <input id="scheduleOnceTime" type="time">
                </label>
                <label class="task-editor-field" title="Local calendar date for the one-time reminder.">
                  <span>Date</span>
                  <input id="scheduleDate" type="date">
                </label>
              </div>
              <div id="scheduleRecurringFields" class="schedule-detail-grid hidden">
                <label class="task-editor-field schedule-time-field" title="Local 24-hour time for the recurring reminder.">
                  <span>Time</span>
                  <input id="scheduleTime" type="time">
                </label>
                <label id="scheduleWeekdayField" class="task-editor-field hidden" title="Weekly reminder day.">
                  <span>Day</span>
                  <select id="scheduleWeekday">
                    <option value="monday">Monday</option>
                    <option value="tuesday">Tuesday</option>
                    <option value="wednesday">Wednesday</option>
                    <option value="thursday">Thursday</option>
                    <option value="friday">Friday</option>
                    <option value="saturday">Saturday</option>
                    <option value="sunday">Sunday</option>
                  </select>
                </label>
                <label id="scheduleMonthdayField" class="task-editor-field hidden" title="Monthly reminder day.">
                  <span>Day</span>
                  <input id="scheduleMonthday" type="number" min="1" max="31" step="1" value="1">
                </label>
                <label id="scheduleYearDateField" class="task-editor-field hidden" title="Pick the yearly month and day. The year is ignored.">
                  <span>Date</span>
                  <input id="scheduleYearDate" type="date">
                </label>
              </div>
              <p id="schedulePreview" class="schedule-preview">Choose a date and time for this one-time reminder.</p>
            </div>
            <button id="scheduleAddBtn" class="subtle-wide-btn task-add-btn schedule-add-btn" type="button">Add Reminder</button>
          </div>
          <p class="task-editor-hint">One-time reminders use a calendar date and local time. Recurring reminders repeat daily, weekly, monthly, or yearly.</p>
        </div>
      </div>
    `;
  }

  if (skill?.name === "documents") {
    return `
      <div class="skill-setting-stack">
        <label class="check-row skill-setting-check" title="Shows the companion a short line about the drafts on their writing desk (what's in progress, what's with the human) and how many finished pieces are in their library. Adds nothing while the desk is empty. Save from the main footer; takes effect after restart.">
          <span>Inject writing desk into context</span>
          <input id="skillDocumentsContextInject" type="checkbox" ${skillContextInjected("documents") ? "checked" : ""}>
        </label>
        <p class="field-hint">Helps the companion remember unfinished drafts between conversations. Costs nothing until they start writing.</p>
        <div class="skill-empty-settings">
          <strong>Inbox, desk, and library</strong>
          <span>Files the human sends land in the inbox. The companion's own drafts, versions, and finished pieces live in their database — read them, leave notes, or edit a draft from the Writing Desk.</span>
        </div>
        <button id="skillOpenDesk" class="subtle-wide-btn" type="button">Open Writing Desk</button>
      </div>
    `;
  }

  if (skill?.name !== "lor") {
    return `
      <div class="skill-empty-settings">
        <strong>No extra settings yet.</strong>
        <span>Use the switch on the skill card to enable or disable this skill. More settings can live here later.</span>
      </div>
    `;
  }

  return `
    <div class="skill-setting-block">
      <label class="sample-path-label" title="Shared forum folder for this persona. Use the same folder to share one forum, or a different folder for separate forums.">LoR Data Folder
        <div class="sample-input-row">
          <input id="skillLorDataPath" type="text" value="${escapeHtml(lorDataPath())}" placeholder="D:\\Claude\\LoR\\lor_data">
          <button id="skillLorDataPicker" class="icon-btn sample-picker-btn" type="button" title="Choose LoR data folder">📂</button>
        </div>
      </label>
      <p class="field-hint">Shared forum storage for this persona.</p>
    </div>
    <div class="skill-setting-grid">
      <label class="sample-path-label" title="Shown as this persona's name on LoR posts. Blank falls back to the persona name.">Author Name
        <input id="skillLorAuthor" type="text" value="${escapeHtml(lorAuthorValue())}" placeholder="${escapeHtml(lorAuthorFallback())}">
      </label>
      <label class="sample-path-label" title="Shown beside the author on LoR. Blank falls back to the provider model.">Model Name
        <input id="skillLorModel" type="text" value="${escapeHtml(lorModelValue())}" placeholder="${escapeHtml(lorModelFallback())}">
      </label>
    </div>
    <div class="skill-setting-stack">
      <label class="sample-path-label" title="Hours of recent LoR activity to surface the first time this persona has no saved inbox cursor.">Initial Inbox Lookback
        <input id="skillLorLookback" type="number" min="1" max="8760" step="1" value="${escapeHtml(String(lorLookbackHours()))}">
      </label>
      <label class="check-row skill-setting-check" title="Lets the model see unread LoR posts/replies in prompt context without calling a tool. Takes effect after restart.">
        <span>Inject unread inbox into context</span>
        <input id="skillLorContextInject" type="checkbox" ${skillContextInjected("lor") ? "checked" : ""}>
      </label>
    </div>
    <div class="skill-setting-summary">
      <div><span>Effective author</span><strong>${escapeHtml(lorAuthorValue() || lorAuthorFallback())}</strong></div>
      <div><span>Effective model</span><strong>${escapeHtml(lorModelValue() || lorModelFallback())}</strong></div>
    </div>
  `;
}

function openSkillDialog(skillName) {
  if (!state.current || state.current.name === "__base__") return;
  const skill = currentSkill(skillName);
  if (!skill) return;
  state.currentSkill = skillName;
  resetSkillDialogActions();
  el("skillTitle").textContent = skillLabel(skill);
  el("skillSubtitle").textContent = skill.name === "lor"
    ? "Configure this persona's forum identity and inbox behavior."
    : skill.name === "mcp"
      ? "Connect external MCP tool servers for this persona."
    : skill.name === "dev"
      ? "Configure autonomous development checks for this persona."
      : skill.name === "lantern"
        ? "Configure how Lantern participates in this persona's context."
        : skill.name === "garden"
          ? "Configure garden context and peek at the current grid."
          : skill.name === "paint"
            ? "Browse recent tiny paintings saved by this persona."
            : skill.name === "web_search"
              ? "Check web, image, and page-fetch search tools."
              : skill.name === "memory"
                ? "Jump to the Continuity memory browser."
                : skill.name === "journal"
                  ? "Jump to the Continuity journal browser."
                  : skill.name === "tts"
                    ? "Configure when the voice model loads and unloads, and review voice status."
                    : skill.name === "sticker"
                      ? "Check sticker pack readiness for this persona."
                      : skill.name === "tasks"
                        ? "Manage DB-backed checklist tasks."
                        : skill.name === "schedule"
                          ? "Manage DB-backed reminders and scheduled follow-ups."
                        : "Configure this skill for this persona. Save from the main footer when you're done.";
  el("skillNotice").textContent = skill.name === "mcp"
    ? "Only add servers you trust — they run as programs on this computer. Changes are staged until the main Save and connect on the persona's next restart."
    : skill.name === "paint"
    ? "Gallery is read-only here; painting still happens through companion tools."
    : skill.name === "web_search"
      ? "These tools use the network only when the companion calls them."
      : skill.name === "memory"
        ? "Memory records are managed in the Continuity section."
        : skill.name === "journal"
          ? "Journal records are managed in the Continuity section."
          : skill.name === "tts"
            ? ""
            : skill.name === "sticker"
              ? "Sticker selection still happens through companion tools."
              : skill.name === "tasks"
                ? "Task edits use this dialog's Save. Context injection is saved from the main footer."
                : skill.name === "schedule"
                  ? "Reminder changes are staged here until you press Save."
    : "Changes here are staged until you use the main Save button.";
  el("skillNotice").classList.toggle("hidden", !el("skillNotice").textContent);
  el("skillBody").innerHTML = renderSkillDialogBody(skill);
  bindSkillDialogControls(skill);

  el("skillDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  if (skill.name === "garden") {
    loadGardenSkillPreview();
  } else if (skill.name === "paint") {
    loadPaintSkillGallery();
  } else if (skill.name === "web_search") {
    loadWebSearchSkillStatus();
  } else if (skill.name === "sticker") {
    loadStickerSkillSummary();
  } else if (skill.name === "tasks") {
    state.taskUndoStamp = "";
    loadTasksSkillSummary();
    loadTasksSkillEditor();
    syncTaskSaveButton();
  } else if (skill.name === "schedule") {
    state.scheduleUndoStamp = "";
    state.scheduleOriginals = [];
    state.scheduleDrafts = [];
    state.scheduleEditingKey = "";
    state.scheduleEditorBaseline = null;
    loadScheduleSkillSummary();
    syncScheduleSaveButton();
  }
}

function renderMcpServerRows() {
  const servers = mcpServersValue();
  if (!servers.length) {
    return `
      <div class="skill-empty-settings">
        <strong>No MCP servers configured</strong>
        <span>Connect this companion to external Model Context Protocol servers — the same servers Claude Desktop uses. Only add servers you trust: they run as programs on this computer.</span>
      </div>`;
  }
  return servers.map((server, index) => `
    <div class="skill-setting-stack mcp-server-row" data-mcp-index="${index}">
      <div class="skill-setting-grid">
        <label class="sample-path-label" title="Short unique name. Prefixes this server's tool names.">Name
          <input data-mcp-field="name" type="text" maxlength="32" value="${escapeHtml(text(server.name))}">
        </label>
        <label class="sample-path-label" title="Optional. Seconds allowed per tool call (1-3600).">Tool Timeout
          <input data-mcp-field="tool_timeout" type="number" min="1" max="3600" step="1" value="${escapeHtml(server.tool_timeout != null ? String(server.tool_timeout) : "")}">
        </label>
      </div>
      <label class="sample-path-label" title="Local server: the command Pulse runs (e.g. python, npx, node).">Command
        <input data-mcp-field="command" type="text" value="${escapeHtml(text(server.command))}">
      </label>
      <label class="sample-path-label" title="Command arguments, one per line.">Arguments (one per line)
        <textarea data-mcp-field="args" rows="2">${escapeHtml((server.args || []).join("\n"))}</textarea>
      </label>
      <label class="sample-path-label" title="Remote server: streamable-HTTP endpoint URL. Leave command empty when using a URL.">URL
        <input data-mcp-field="url" type="text" value="${escapeHtml(text(server.url))}">
      </label>
      <label class="sample-path-label" title="Extra environment variables for local servers, KEY=value, one per line.">Env Vars (KEY=value, one per line)
        <textarea data-mcp-field="env" rows="2">${escapeHtml(Object.entries(server.env || {}).map(([key, value]) => `${key}=${value}`).join("\n"))}</textarea>
      </label>
      <div class="skill-setting-grid">
        <button class="subtle-wide-btn" type="button" data-mcp-test="${index}">Test Connection</button>
        <button class="subtle-wide-btn" type="button" data-mcp-remove="${index}">Remove</button>
      </div>
      <p class="field-hint mcp-test-result" data-mcp-result="${index}"></p>
    </div>
  `).join("");
}

function readMcpRowField(index, field, rawValue) {
  const servers = stagedMcpServers();
  const server = servers[index];
  if (!server) return;
  if (field === "args") {
    const args = rawValue.split("\n").map((line) => line.trim()).filter(Boolean);
    if (args.length) server.args = args;
    else delete server.args;
  } else if (field === "env") {
    const env = {};
    for (const line of rawValue.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const eq = trimmed.indexOf("=");
      if (eq <= 0) continue;
      env[trimmed.slice(0, eq).trim()] = trimmed.slice(eq + 1).trim();
    }
    if (Object.keys(env).length) server.env = env;
    else delete server.env;
  } else if (field === "tool_timeout") {
    if (rawValue === "") delete server.tool_timeout;
    else server.tool_timeout = Number(rawValue);
  } else {
    const value = rawValue.trim();
    if (value) server[field] = value;
    else delete server[field];
  }
}

async function runMcpServerTest(index) {
  const server = mcpServersValue()[index];
  const result = document.querySelector(`[data-mcp-result="${index}"]`);
  const button = document.querySelector(`[data-mcp-test="${index}"]`);
  if (!server || !result) return;
  if (typeof api().test_mcp_server !== "function") {
    result.textContent = "Test is unavailable in this preview environment.";
    return;
  }
  if (button) button.disabled = true;
  result.textContent = "Testing connection...";
  try {
    const response = await api().test_mcp_server(server);
    if (response?.ok) {
      const names = (response.tools || []).map((tool) => tool.name);
      const shown = names.slice(0, 6).join(", ");
      const more = names.length > 6 ? ` +${names.length - 6} more` : "";
      result.textContent = `Connected: ${response.tool_count} tool${response.tool_count === 1 ? "" : "s"}${names.length ? ` — ${shown}${more}` : ""}`;
    } else {
      result.textContent = response?.error || "Connection failed.";
    }
  } catch (error) {
    result.textContent = `Test failed: ${error?.message || error}`;
  } finally {
    if (button) button.disabled = false;
  }
}

function bindMcpDialogControls() {
  const rows = el("skillMcpRows");
  rows?.addEventListener("input", (event) => {
    const field = event.target?.dataset?.mcpField;
    if (!field) return;
    const row = event.target.closest("[data-mcp-index]");
    if (!row) return;
    readMcpRowField(Number(row.dataset.mcpIndex), field, event.target.value);
    setDirty(hasEditableChanges());
  });
  rows?.addEventListener("click", (event) => {
    const testIndex = event.target?.dataset?.mcpTest;
    if (testIndex !== undefined) {
      void runMcpServerTest(Number(testIndex));
      return;
    }
    const removeIndex = event.target?.dataset?.mcpRemove;
    if (removeIndex !== undefined) {
      stagedMcpServers().splice(Number(removeIndex), 1);
      rows.innerHTML = renderMcpServerRows();
      setDirty(hasEditableChanges());
    }
  });
  el("skillMcpAdd")?.addEventListener("click", () => {
    stagedMcpServers().push({ name: "" });
    if (rows) rows.innerHTML = renderMcpServerRows();
    setDirty(hasEditableChanges());
    const added = rows?.querySelector(`[data-mcp-index="${mcpServersValue().length - 1}"] input`);
    added?.focus();
  });
}

function bindSkillDialogControls(skill) {
  if (skill?.name === "mcp") {
    bindMcpDialogControls();
    return;
  }
  if (skill?.name === "dev") {
    el("skillDevTickEnabled")?.addEventListener("change", (event) => {
      setDevTickField("enabled", event.target.checked);
      setDirty(hasEditableChanges());
    });
    el("skillDevTickInterval")?.addEventListener("input", (event) => {
      const raw = event.target.value;
      setDevTickField("interval_minutes", raw === "" ? "" : Number(raw));
      setDirty(hasEditableChanges());
    });
    el("skillDevTickSchedule")?.addEventListener("input", (event) => {
      setDevTickField("schedule_time", event.target.value);
      setDirty(hasEditableChanges());
    });
    el("skillDevTickMaxRounds")?.addEventListener("input", (event) => {
      const raw = event.target.value;
      setDevTickField("max_rounds", raw === "" ? "" : Number(raw));
      setDirty(hasEditableChanges());
    });
    return;
  }

  if (skill?.name === "documents") {
    el("skillDocumentsContextInject")?.addEventListener("change", (event) => {
      setSkillContextInjected("documents", event.target.checked);
      setDirty(hasEditableChanges());
    });
    el("skillOpenDesk")?.addEventListener("click", () => openContinuityTarget("browse-desk"));
    return;
  }

  if (skill?.name === "lantern") {
    el("skillLanternContextInject")?.addEventListener("change", (event) => {
      setSkillContextInjected("lantern", event.target.checked);
      setDirty(hasEditableChanges());
    });
    return;
  }

  if (skill?.name === "garden") {
    el("skillGardenContextInject")?.addEventListener("change", (event) => {
      setSkillContextInjected("garden", event.target.checked);
      setDirty(hasEditableChanges());
    });
    return;
  }

  if (skill?.name === "tasks") {
    el("skillTasksContextInject")?.addEventListener("change", (event) => {
      setSkillContextInjected("tasks", event.target.checked);
      setDirty(hasEditableChanges());
    });
    return;
  }

  if (skill?.name === "tts") {
    el("skillTtsPreload")?.addEventListener("change", (event) => {
      setTtsRuntimeField("preload", event.target.checked);
      setDirty(hasEditableChanges());
    });
    el("skillTtsIdleUnload")?.addEventListener("input", (event) => {
      const raw = event.target.value;
      setTtsRuntimeField("idle_unload_minutes", raw === "" ? "" : Number(raw));
      setDirty(hasEditableChanges());
    });
    el("skillOpenTtsSection")?.addEventListener("click", () => {
      closeSkillDialog();
      openTtsVoiceSection();
    });
    return;
  }

  if (skill?.name === "memory") {
    el("skillRecallEnabled")?.addEventListener("change", (event) => {
      setRecallField("enabled", event.target.checked);
      setDirty(hasEditableChanges());
    });
    el("skillRecallTopK")?.addEventListener("input", (event) => {
      const raw = event.target.value;
      setRecallField("top_k", raw === "" ? "" : Number(raw));
      setDirty(hasEditableChanges());
    });
    el("skillOpenMemories")?.addEventListener("click", () => openContinuityTarget("browse-memories"));
    return;
  }

  if (skill?.name === "journal") {
    el("skillOpenJournal")?.addEventListener("click", () => openContinuityTarget("browse-journal"));
    return;
  }

  if (skill?.name === "schedule") {
    wireScheduleSkillEditor();
    return;
  }

  if (skill?.name !== "lor") return;
  const pathInput = el("skillLorDataPath");
  pathInput?.addEventListener("input", () => {
    setLorDataPath(pathInput.value);
    setDirty(hasEditableChanges());
  });
  el("skillLorAuthor")?.addEventListener("input", (event) => {
    setLorChannelField("author_name", event.target.value);
    setDirty(hasEditableChanges());
  });
  el("skillLorModel")?.addEventListener("input", (event) => {
    setLorChannelField("model_name", event.target.value);
    setDirty(hasEditableChanges());
  });
  el("skillLorLookback")?.addEventListener("input", (event) => {
    const raw = event.target.value;
    setLorChannelField("context_initial_lookback_hours", raw === "" ? "" : Number(raw));
    setDirty(hasEditableChanges());
  });
  el("skillLorContextInject")?.addEventListener("change", (event) => {
    setSkillContextInjected("lor", event.target.checked);
    setDirty(hasEditableChanges());
  });
  el("skillLorDataPicker")?.addEventListener("click", async () => {
    const result = await api().pick_folder(pathInput.value || "");
    if (result?.ok && result.path) {
      pathInput.value = result.path;
      setLorDataPath(result.path);
      setDirty(hasEditableChanges());
    } else if (result && !result.ok && result.error) {
      el("skillNotice").textContent = result.error;
      el("skillNotice").classList.remove("hidden");
    }
  });
}

function closeSkillDialog() {
  el("skillDialog").classList.add("hidden");
  document.body.classList.remove("modal-open");
  state.currentSkill = "";
  resetSkillDialogActions();
}

function resetSkillDialogActions() {
  const done = el("skillDoneBtn");
  if (done) {
    done.textContent = "Done";
    done.disabled = false;
  }
  const close = el("skillCloseBtn");
  if (close) close.textContent = "Close";
}

async function handleSkillDone() {
  if (state.currentSkill === "tasks") {
    await saveTaskDrafts();
    return;
  }
  if (state.currentSkill === "schedule") {
    await saveReminderDrafts();
    return;
  }
  closeSkillDialog();
}

async function handleSkillClose() {
  if (state.currentSkill === "tasks" && taskDraftDirty()) {
    const ok = await showConfirm(
      "Discard task changes?",
      "Task changes are staged in this window. Closing now will discard unsaved edits.",
      "Discard",
      "secondary"
    );
    if (!ok) return;
  }
  if (state.currentSkill === "schedule" && (scheduleDraftDirty() || scheduleEditorDirty())) {
    const ok = await showConfirm(
      "Discard reminder changes?",
      "Reminder changes are staged in this window. Closing now will discard unsaved edits.",
      "Discard",
      "secondary"
    );
    if (!ok) return;
  }
  closeSkillDialog();
}

function openTtsVoiceSection() {
  const field = el("ttsVoice");
  const section = field?.closest(".section");
  if (!section) return;
  section.classList.add("open");
  section.scrollIntoView({ behavior: "smooth", block: "start" });
  setTimeout(() => field.focus({ preventScroll: true }), 250);
}

function openContinuityTarget(action) {
  closeSkillDialog();
  const section = el("continuitySection");
  section?.classList.add("open");
  section?.scrollIntoView({ behavior: "smooth", block: "start" });
  setTimeout(() => handleContinuityAction(action), 220);
}

async function loadGardenSkillPreview() {
  const node = el("skillGardenPreview");
  if (!node || !state.current || state.current.name === "__base__") return;
  node.innerHTML = `
    <div class="skill-empty-settings">
      <strong>Loading garden</strong>
      <span>Reading the current garden grid...</span>
    </div>
  `;
  const result = await api().get_garden_summary(state.current.name);
  if (!node.isConnected || state.currentSkill !== "garden") return;
  if (!result.ok) {
    node.innerHTML = `
      <div class="skill-empty-settings">
        <strong>Garden unavailable</strong>
        <span>${escapeHtml(result.error || "Could not read garden.")}</span>
      </div>
    `;
    return;
  }
  node.innerHTML = renderGardenSkillPreview(result);
}

function renderGardenSkillPreview(data) {
  const rows = data.grid || [];
  const grid = rows.map((row) => `
    <div class="skill-garden-row">
      ${(row || []).map((plot) => `
        <span class="skill-garden-plot ${plot.empty ? "empty" : `planted stage-${escapeHtml(String(plot.stage || "").toLowerCase())}`}"
              title="${escapeHtml(plot.tooltip || "")}"
              aria-label="${escapeHtml(plot.tooltip || "Garden plot")}">${plot.empty ? "" : `<span class="skill-garden-emoji">${escapeHtml(plot.emoji || "")}</span>`}</span>
      `).join("")}
    </div>
  `).join("");
  const count = Number(data.plant_count || 0);
  const needsWater = Number(data.needs_water_count || 0);
  const wilted = Number(data.wilted_count || 0);
  const stats = count
    ? `${count} planted · ${needsWater} can water · ${wilted} wilted`
    : "No plants yet";
  return `
    <div class="skill-garden-card">
      <div class="skill-garden-head">
        <span>Garden preview</span>
        <strong>${escapeHtml(stats)}</strong>
      </div>
      <div class="skill-garden-grid" role="img" aria-label="Read-only memory garden grid">
        ${grid}
      </div>
      <p class="field-hint">Hover a plant to see its linked memory preview.</p>
    </div>
  `;
}

async function loadPaintSkillGallery() {
  const node = el("skillPaintGallery");
  if (!node || !state.current || state.current.name === "__base__") return;
  node.innerHTML = `
    <div class="skill-empty-settings">
      <strong>Loading gallery</strong>
      <span>Reading recent paintings...</span>
    </div>
  `;
  const result = await api().get_paint_gallery(state.current.name, 24);
  if (!node.isConnected || state.currentSkill !== "paint") return;
  if (!result.ok) {
    node.innerHTML = `
      <div class="skill-empty-settings">
        <strong>Gallery unavailable</strong>
        <span>${escapeHtml(result.error || "Could not read paintings.")}</span>
      </div>
    `;
    return;
  }
  node.innerHTML = renderPaintSkillGallery(result);
}

function renderPaintSkillGallery(data) {
  const items = data.items || [];
  if (!items.length) {
    return `
      <div class="skill-empty-settings">
        <strong>No paintings yet</strong>
        <span>When this persona finishes a painting, it will appear here.</span>
      </div>
    `;
  }
  const cards = items.map((item) => `
    <article class="skill-paint-card" title="${escapeHtml(item.tooltip || item.title || "")}">
      <div class="skill-paint-thumb">
        ${item.image
          ? `<img src="${escapeHtml(item.image)}" alt="${escapeHtml(item.title || "Painting")}">`
          : `<span>?</span>`}
      </div>
      <div class="skill-paint-meta">
        <strong>${escapeHtml(item.title || "Untitled")}</strong>
        <span>${escapeHtml((item.date || "").slice(0, 10) || "undated")}</span>
        ${item.caption ? `<p>${escapeHtml(item.caption)}</p>` : ""}
      </div>
    </article>
  `).join("");
  return `
    <div class="skill-paint-panel">
      <div class="skill-garden-head">
        <span>Recent paintings</span>
        <strong>${escapeHtml(String(data.total || items.length))} saved</strong>
      </div>
      <div class="skill-paint-grid">
        ${cards}
      </div>
    </div>
  `;
}

async function loadWebSearchSkillStatus() {
  const node = el("skillWebStatus");
  if (!node || !state.current || state.current.name === "__base__") return;
  node.innerHTML = loadingSkillPanel("Loading web tools", "Checking local dependencies...");
  const result = await api().get_web_search_status(state.current.name);
  if (!node.isConnected || state.currentSkill !== "web_search") return;
  if (!result.ok) {
    node.innerHTML = loadingSkillPanel("Web status unavailable", result.error || "Could not check web tools.");
    return;
  }
  node.innerHTML = renderWebSearchSkillStatus(result);
}

function renderWebSearchSkillStatus(data) {
  const tools = data.tools || [];
  const rows = tools.map((tool) => `
    <div class="skill-tool-row">
      <div>
        <strong>${escapeHtml(tool.label || tool.name || "Tool")}</strong>
        <span>${escapeHtml(tool.description || "")}</span>
      </div>
      <b class="${String(tool.status || "").startsWith("ready") ? "ready" : "warn"}">${escapeHtml(tool.status || "unknown")}</b>
    </div>
  `).join("");
  const overall = data.ddgs_available && data.requests_available
    ? "All web helpers ready"
    : "Some helpers need packages";
  return `
    <div class="skill-tool-card">
      <div class="skill-garden-head">
        <span>Tool status</span>
        <strong>${escapeHtml(overall)}</strong>
      </div>
      <div class="skill-tool-list">${rows}</div>
    </div>
  `;
}

async function loadStickerSkillSummary() {
  const node = el("skillStickerSummary");
  if (!node || !state.current || state.current.name === "__base__") return;
  node.innerHTML = loadingSkillPanel("Loading stickers", "Checking the sticker database...");
  const result = await api().get_sticker_summary(state.current.name);
  if (!node.isConnected || state.currentSkill !== "sticker") return;
  if (!result.ok) {
    node.innerHTML = loadingSkillPanel("Sticker status unavailable", result.error || "Could not read stickers.");
    return;
  }
  node.innerHTML = renderStickerSkillSummary(result);
}

function renderStickerSkillSummary(data) {
  const packText = (data.packs || []).length ? data.packs.join(", ") : "No packs listed";
  return `
    <div class="skill-tool-card">
      <div class="skill-garden-head">
        <span>Sticker database</span>
        <strong>${data.ready ? "Ready" : "Not built"}</strong>
      </div>
      <div class="skill-setting-summary">
        <div><span>Stickers</span><strong>${escapeHtml(String(data.count || 0))}</strong></div>
        <div><span>Embeddings</span><strong>${escapeHtml(String(data.with_embeddings || 0))}</strong></div>
      </div>
      <div class="skill-setting-summary single">
        <div><span>Available packs</span><strong>${escapeHtml(packText)}</strong></div>
      </div>
    </div>
  `;
}

async function loadScheduleSkillSummary() {
  const node = el("skillScheduleSummary");
  if (!node || !state.current || state.current.name === "__base__") return;
  node.innerHTML = loadingSkillPanel("Loading reminders", "Reading active scheduled reminders...");
  const result = await api().list_reminders(state.current.name, true);
  if (!node.isConnected || state.currentSkill !== "schedule") return;
  if (!result.ok) {
    node.innerHTML = loadingSkillPanel("Reminder summary unavailable", result.error || "Could not read reminders.");
    return;
  }
  const reminders = result.items || [];
  state.scheduleOriginals = reminders.map(normalizeScheduleDraft);
  state.scheduleDrafts = reminders.map(normalizeScheduleDraft);
  resetScheduleEditor();
  renderScheduleDraftPanels();
  syncScheduleSaveButton();
}

function renderScheduleSkillSummary(data) {
  const items = data.items || [];
  const active = items.filter((item) => item.enabled && !item.completed);
  const rows = active.length ? active.map((item) => `
    <div class="skill-tool-row schedule-summary-row">
      <div>
        <strong title="${escapeHtml(item.task || "Untitled reminder")}">${escapeHtml(item.task || "Untitled reminder")}</strong>
        <span>${escapeHtml(item.when_label || "")}</span>
      </div>
      <b class="${item.priority === "urgent" ? "warn" : "ready"}">${escapeHtml(item.priority || "routine")}</b>
      <button class="task-delete-mini schedule-edit-mini" type="button" data-schedule-edit="${escapeHtml(scheduleDraftKey(item))}" title="Edit reminder" aria-label="Edit ${escapeHtml(item.task || "reminder")}" ${item.editor?.editable === false ? "disabled" : ""}>✎</button>
      <button class="task-delete-mini" type="button" data-schedule-delete="${escapeHtml(scheduleDraftKey(item))}" title="Delete reminder">×</button>
    </div>
  `).join("") : `
    <div class="skill-empty-settings">
      <strong>No active reminders</strong>
      <span>When this persona schedules reminders, they will appear here.</span>
    </div>
  `;
  return `
    <div class="skill-tool-card">
      <div class="skill-garden-head">
        <span>Reminder list</span>
        <strong>${escapeHtml(String(data.active_count || active.length || 0))} active</strong>
      </div>
      <div class="skill-setting-summary">
        <div><span>Active</span><strong>${escapeHtml(String(data.active_count || active.length || 0))}</strong></div>
        <div><span>Completed</span><strong>${escapeHtml(String(data.completed_count || 0))}</strong></div>
      </div>
      <div class="skill-tool-list task-list-scroll">${rows}</div>
    </div>
  `;
}

function renderScheduleDraftPanels() {
  const node = el("skillScheduleSummary");
  if (!node) return;
  const active = state.scheduleDrafts.filter((item) => item.enabled && !item.completed && !item.deleted);
  const completedCount = state.scheduleDrafts.filter((item) => item.completed && !item.deleted).length;
  node.innerHTML = renderScheduleSkillSummary({
    active_count: active.length,
    completed_count: completedCount,
    items: active,
  });
  wireScheduleSummaryControls(node);
  syncScheduleSaveButton();
}

function normalizeScheduleDraft(item) {
  return {
    id: item.id || "",
    temp_id: item.temp_id || "",
    task: item.task || "",
    short_task: item.short_task || item.task || "",
    priority: item.priority || "routine",
    enabled: item.enabled !== false,
    completed: Boolean(item.completed),
    schedule_type: item.schedule_type || "once",
    cron: item.cron || "",
    run_at: item.run_at || "",
    run_at_local: item.run_at_local || "",
    when_label: item.when_label || "",
    when: item.when || item.editor?.when || "",
    editor: item.editor ? { ...item.editor } : null,
    deleted: Boolean(item.deleted),
  };
}

function scheduleDraftKey(item) {
  return item.id ? `id:${item.id}` : `tmp:${item.temp_id || ""}`;
}

function findScheduleDraft(key) {
  return state.scheduleDrafts.find((item) => scheduleDraftKey(item) === key);
}

function scheduleDraftPayload(items) {
  return items
    .filter((item) => !item.deleted && item.enabled && !item.completed)
    .map((item) => {
      const payload = {
        task: item.task || "",
        priority: item.priority || "routine",
      };
      if (item.id) payload.id = item.id;
      if (item.when) payload.when = item.when;
      return payload;
    });
}

function scheduleDraftDirty() {
  return JSON.stringify(scheduleDraftPayload(state.scheduleDrafts)) !== JSON.stringify(scheduleDraftPayload(state.scheduleOriginals));
}

function scheduleDeletedIds() {
  return state.scheduleDrafts
    .filter((item) => item.id && item.deleted)
    .map((item) => item.id);
}

function syncScheduleSaveButton() {
  const save = el("skillDoneBtn");
  if (!save || state.currentSkill !== "schedule") return;
  save.textContent = "Save";
  save.disabled = !scheduleDraftDirty();
}

function wireScheduleSummaryControls(root) {
  root.querySelectorAll("[data-schedule-edit]").forEach((button) => {
    button.addEventListener("click", () => { void beginScheduleEdit(button.dataset.scheduleEdit); });
  });
  root.querySelectorAll("[data-schedule-delete]").forEach((button) => {
    button.addEventListener("click", () => { void deleteReminderFromSkillEditor(button.dataset.scheduleDelete); });
  });
}

function wireScheduleSkillEditor() {
  el("scheduleMode")?.addEventListener("change", syncScheduleFields);
  el("scheduleCancelEditBtn")?.addEventListener("click", () => { void cancelScheduleEdit(); });
  document.querySelectorAll(".schedule-add-btn").forEach((button) => {
    button.addEventListener("click", () => { void addReminderFromSkillEditor(); });
  });
  [
    "scheduleTaskText",
    "scheduleDate",
    "scheduleOnceTime",
    "scheduleTime",
    "scheduleMonthday",
    "scheduleYearDate",
  ].forEach((id) => {
    el(id)?.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey) return;
      event.preventDefault();
      void addReminderFromSkillEditor();
    });
    el(id)?.addEventListener("input", syncSchedulePreview);
  });
  ["scheduleWeekday"].forEach((id) => {
    el(id)?.addEventListener("change", syncSchedulePreview);
  });
  syncScheduleFields();
}

function scheduleEditorSnapshot() {
  return {
    task: text(el("scheduleTaskText")?.value),
    mode: el("scheduleMode")?.value || "once",
    priority: el("schedulePriority")?.value || "routine",
    date: text(el("scheduleDate")?.value),
    once_time: text(el("scheduleOnceTime")?.value),
    time: text(el("scheduleTime")?.value),
    weekday: el("scheduleWeekday")?.value || "monday",
    monthday: text(el("scheduleMonthday")?.value || "1"),
    year_date: text(el("scheduleYearDate")?.value),
  };
}

function scheduleEditorDirty() {
  if (!state.scheduleEditingKey || !state.scheduleEditorBaseline) return false;
  return JSON.stringify(scheduleEditorSnapshot()) !== JSON.stringify(state.scheduleEditorBaseline);
}

function syncScheduleEditorMode() {
  const editing = Boolean(state.scheduleEditingKey);
  if (el("scheduleEditorTitle")) el("scheduleEditorTitle").textContent = editing ? "Edit reminder" : "Add reminder";
  el("scheduleEditorStageLabel")?.classList.toggle("hidden", editing);
  el("scheduleCancelEditBtn")?.classList.toggle("hidden", !editing);
  if (el("scheduleAddBtn")) el("scheduleAddBtn").textContent = editing ? "Update Reminder" : "Add Reminder";
}

function resetScheduleEditor() {
  state.scheduleEditingKey = "";
  state.scheduleEditorBaseline = null;
  if (el("scheduleTaskText")) el("scheduleTaskText").value = "";
  if (el("scheduleMode")) el("scheduleMode").value = "once";
  if (el("schedulePriority")) el("schedulePriority").value = "routine";
  if (el("scheduleDate")) el("scheduleDate").value = "";
  if (el("scheduleOnceTime")) el("scheduleOnceTime").value = "";
  if (el("scheduleTime")) el("scheduleTime").value = "";
  if (el("scheduleWeekday")) el("scheduleWeekday").value = "monday";
  if (el("scheduleMonthday")) el("scheduleMonthday").value = "1";
  if (el("scheduleYearDate")) el("scheduleYearDate").value = "";
  syncScheduleEditorMode();
  syncScheduleFields();
}

async function beginScheduleEdit(reminderKey) {
  const reminder = findScheduleDraft(reminderKey);
  if (!reminder || reminder.deleted) return;
  if (state.scheduleEditingKey === reminderKey) {
    el("scheduleTaskText")?.focus({ preventScroll: true });
    return;
  }
  if (reminder.editor?.editable === false) {
    setScheduleSkillNotice("This custom schedule cannot be edited with the simple recurrence controls yet.");
    return;
  }
  if (state.scheduleEditingKey && state.scheduleEditingKey !== reminderKey) {
    const canceled = await cancelScheduleEdit();
    if (!canceled) return;
  }
  const editor = reminder.editor || {};
  state.scheduleEditingKey = reminderKey;
  if (el("scheduleTaskText")) el("scheduleTaskText").value = reminder.task || "";
  if (el("scheduleMode")) el("scheduleMode").value = editor.mode || "once";
  if (el("schedulePriority")) el("schedulePriority").value = reminder.priority || "routine";
  if (el("scheduleDate")) el("scheduleDate").value = editor.date || "";
  if (el("scheduleOnceTime")) el("scheduleOnceTime").value = editor.mode === "once" ? editor.time || "" : "";
  if (el("scheduleTime")) el("scheduleTime").value = editor.mode === "once" ? "" : editor.time || "";
  if (el("scheduleWeekday")) el("scheduleWeekday").value = editor.weekday || "monday";
  if (el("scheduleMonthday")) el("scheduleMonthday").value = String(editor.monthday || 1);
  if (el("scheduleYearDate")) el("scheduleYearDate").value = editor.year_date || "";
  syncScheduleEditorMode();
  syncScheduleFields();
  state.scheduleEditorBaseline = scheduleEditorSnapshot();
  setScheduleSkillNotice("");
  el("scheduleTaskText")?.focus({ preventScroll: true });
}

async function cancelScheduleEdit(confirmDirty = true) {
  if (!state.scheduleEditingKey) return true;
  if (confirmDirty && scheduleEditorDirty()) {
    const ok = await showConfirm(
      "Discard reminder edits?",
      "The changes currently shown in the editor have not been applied to the staged reminder.",
      "Discard",
      "secondary"
    );
    if (!ok) return false;
  }
  resetScheduleEditor();
  setScheduleSkillNotice("");
  return true;
}

function syncScheduleFields() {
  const mode = el("scheduleMode")?.value || "once";
  el("scheduleOnceFields")?.classList.toggle("hidden", mode !== "once");
  el("scheduleRecurringFields")?.classList.toggle("hidden", mode === "once");
  el("scheduleWeekdayField")?.classList.toggle("hidden", mode !== "weekly");
  el("scheduleMonthdayField")?.classList.toggle("hidden", mode !== "monthly");
  el("scheduleYearDateField")?.classList.toggle("hidden", mode !== "yearly");
  syncSchedulePreview();
}

function scheduleWhenFromFields() {
  const mode = el("scheduleMode")?.value || "once";
  if (mode === "once") {
    const dateValue = text(el("scheduleDate")?.value).trim();
    const timeValue = text(el("scheduleOnceTime")?.value).trim();
    if (!dateValue || !timeValue) return "";
    return `${dateValue} ${timeValue}`;
  }
  const timeValue = text(el("scheduleTime")?.value).trim();
  if (!timeValue) return "";
  if (mode === "daily") return `daily ${timeValue}`;
  if (mode === "weekly") return `weekly ${el("scheduleWeekday")?.value || "monday"} ${timeValue}`;
  if (mode === "monthly") return `monthly ${Number(el("scheduleMonthday")?.value || 1)} ${timeValue}`;
  if (mode === "yearly") {
    const yearly = scheduleYearMonthDay();
    if (!yearly) return "";
    return `yearly ${yearly.monthName} ${yearly.day} ${timeValue}`;
  }
  return "";
}

function scheduleYearMonthDay() {
  const dateValue = text(el("scheduleYearDate")?.value).trim();
  if (!dateValue) return null;
  const parts = dateValue.split("-");
  if (parts.length < 3) return null;
  const monthIndex = Number(parts[1]) - 1;
  const day = Number(parts[2]);
  const months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
  if (monthIndex < 0 || monthIndex >= months.length || !day) return null;
  return {
    monthName: months[monthIndex],
    monthLabel: titleCase(months[monthIndex]),
    day,
  };
}

function schedulePreviewText() {
  const mode = el("scheduleMode")?.value || "once";
  if (mode === "once") {
    const dateValue = text(el("scheduleDate")?.value).trim();
    const timeValue = text(el("scheduleOnceTime")?.value).trim();
    if (!dateValue && !timeValue) return "Choose a date and time for this one-time reminder.";
    if (!dateValue) return "Choose a calendar date.";
    if (!timeValue) return "Choose a local time.";
    return `Runs once on ${dateValue} at ${timeValue}.`;
  }
  const timeValue = text(el("scheduleTime")?.value).trim();
  if (!timeValue) return "Choose a local time for this recurring reminder.";
  if (mode === "daily") return `Repeats daily at ${timeValue}.`;
  if (mode === "weekly") {
    const day = titleCase(el("scheduleWeekday")?.value || "monday");
    return `Repeats every ${day} at ${timeValue}.`;
  }
  if (mode === "monthly") {
    const day = Number(el("scheduleMonthday")?.value || 1);
    return `Repeats monthly on day ${day} at ${timeValue}.`;
  }
  const yearly = scheduleYearMonthDay();
  if (!yearly) return "Choose the yearly month and day. The year is ignored.";
  return `Repeats every ${yearly.monthLabel} ${yearly.day} at ${timeValue}.`;
}

function scheduleWhenLabelFromFields() {
  const mode = el("scheduleMode")?.value || "once";
  const timeValue = mode === "once"
    ? text(el("scheduleOnceTime")?.value).trim()
    : text(el("scheduleTime")?.value).trim();
  if (mode === "once") return `once on ${text(el("scheduleDate")?.value).trim()} at ${timeValue}`;
  if (mode === "daily") return `daily at ${timeValue}`;
  if (mode === "weekly") return `weekly on ${titleCase(el("scheduleWeekday")?.value || "monday")} at ${timeValue}`;
  if (mode === "monthly") return `monthly on day ${Number(el("scheduleMonthday")?.value || 1)} at ${timeValue}`;
  const yearly = scheduleYearMonthDay();
  return yearly ? `yearly on ${yearly.monthLabel} ${yearly.day} at ${timeValue}` : "yearly";
}

function scheduleEditorFieldsFromControls(when) {
  const mode = el("scheduleMode")?.value || "once";
  return {
    editable: true,
    mode,
    time: mode === "once" ? text(el("scheduleOnceTime")?.value) : text(el("scheduleTime")?.value),
    date: text(el("scheduleDate")?.value),
    weekday: el("scheduleWeekday")?.value || "monday",
    monthday: Number(el("scheduleMonthday")?.value || 1),
    year_date: text(el("scheduleYearDate")?.value),
    when,
  };
}

function titleCase(value) {
  const raw = text(value).trim();
  return raw ? raw.charAt(0).toUpperCase() + raw.slice(1) : "";
}

function syncSchedulePreview() {
  const preview = el("schedulePreview");
  if (preview) preview.textContent = schedulePreviewText();
}

async function addReminderFromSkillEditor() {
  if (!state.current) return;
  const task = text(el("scheduleTaskText")?.value).trim();
  const when = scheduleWhenFromFields();
  const priority = el("schedulePriority")?.value || "routine";
  if (!task) {
    setScheduleSkillNotice("Reminder text is required.");
    return;
  }
  if (!when) {
    const mode = el("scheduleMode")?.value || "once";
    setScheduleSkillNotice(
      mode === "once"
        ? "Reminder date and time are required."
        : mode === "yearly"
          ? "Reminder time and yearly date are required."
        : "Reminder time is required."
    );
    return;
  }
  const editor = scheduleEditorFieldsFromControls(when);
  const staged = state.scheduleEditingKey ? findScheduleDraft(state.scheduleEditingKey) : null;
  if (staged && staged.task === task && staged.priority === priority && staged.when === when) {
    resetScheduleEditor();
    setScheduleSkillNotice("No reminder changes to stage.");
    return;
  }
  if (staged) {
    staged.task = task;
    staged.short_task = task;
    staged.priority = priority;
    staged.schedule_type = editor.mode === "once" ? "once" : "recurring";
    staged.when = when;
    staged.when_label = scheduleWhenLabelFromFields();
    staged.editor = editor;
  } else {
    state.scheduleDrafts.push(normalizeScheduleDraft({
      temp_id: `new-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      task,
      short_task: task,
      priority,
      enabled: true,
      completed: false,
      schedule_type: editor.mode === "once" ? "once" : "recurring",
      when,
      when_label: scheduleWhenLabelFromFields(),
      editor,
    }));
  }
  const wasEditing = Boolean(staged);
  resetScheduleEditor();
  renderScheduleDraftPanels();
  setScheduleSkillNotice(
    wasEditing
      ? "Reminder update staged. Press Save to write it to the database."
      : "Reminder staged. Press Save to write it to the database."
  );
}

async function deleteReminderFromSkillEditor(reminderId) {
  if (!state.current || !reminderId) return;
  const ok = await showConfirm(
    "Delete this reminder?",
    "This removes the reminder from the draft. It will not touch the database until you press Save.",
    "Delete",
    "danger"
  );
  if (!ok) return;
  const reminder = findScheduleDraft(reminderId);
  if (!reminder) return;
  reminder.deleted = true;
  if (state.scheduleEditingKey === reminderId) resetScheduleEditor();
  renderScheduleDraftPanels();
  setScheduleSkillNotice("Reminder removed from draft. Press Save to confirm.");
}

async function saveReminderDrafts() {
  if (!state.current || state.current.name === "__base__") return false;
  if (state.scheduleEditingKey) {
    setScheduleSkillNotice("Update the reminder or cancel edit mode before saving staged changes.");
    return false;
  }
  if (!scheduleDraftDirty()) {
    setScheduleSkillNotice("No reminder changes to save.");
    return false;
  }
  const result = await api().save_reminders(
    state.current.name,
    scheduleDraftPayload(state.scheduleDrafts),
    scheduleDeletedIds()
  );
  if (!result.ok) {
    setScheduleSkillNotice(result.error || "Could not save reminders.", state.scheduleUndoStamp);
    return false;
  }
  state.scheduleUndoStamp = result.undo_stamp || "";
  state.scheduleOriginals = (result.items || []).map(normalizeScheduleDraft);
  state.scheduleDrafts = (result.items || []).map(normalizeScheduleDraft);
  renderScheduleDraftPanels();
  setScheduleSkillNotice(
    result.running
      ? "Reminders saved. Running persona can see them next time it lists reminders."
      : "Reminders saved.",
    state.scheduleUndoStamp
  );
  return true;
}

async function undoScheduleDbEdit() {
  if (!state.current || !state.scheduleUndoStamp) return;
  const stamp = state.scheduleUndoStamp;
  const result = await api().restore_db_before_image(state.current.name, stamp);
  if (!result.ok) {
    setScheduleSkillNotice(result.error || "Could not undo reminder edit.", stamp);
    return;
  }
  state.scheduleUndoStamp = "";
  await loadScheduleSkillSummary();
  setScheduleSkillNotice("Reminder edit undone.");
}

function setScheduleSkillNotice(message, undoStamp = "") {
  const notice = el("skillScheduleNotice");
  if (!notice) return;
  notice.innerHTML = `
    <span>${escapeHtml(message || "")}</span>
    ${undoStamp ? `<button class="notice-undo-btn" type="button">Undo</button>` : ""}`;
  notice.classList.toggle("hidden", !message);
  const button = notice.querySelector(".notice-undo-btn");
  if (button) button.addEventListener("click", () => { void undoScheduleDbEdit(); });
}

async function loadTasksSkillSummary() {
  const node = el("skillTasksSummary");
  if (!node || !state.current || state.current.name === "__base__") return;
  node.innerHTML = loadingSkillPanel("Loading tasks", "Reading the current task list...");
  const result = await api().list_tasks(state.current.name, true);
  if (!node.isConnected || state.currentSkill !== "tasks") return;
  if (!result.ok) {
    node.innerHTML = loadingSkillPanel("Task summary unavailable", result.error || "Could not read tasks.");
    return;
  }
  const tasks = result.tasks || [];
  state.taskOriginals = tasks.map(normalizeTaskDraft);
  state.taskDrafts = tasks.map(normalizeTaskDraft);
  renderTaskDraftPanels();
  syncTaskSaveButton();
}

function renderTasksSkillSummary(data) {
  const recent = data.recent || [];
  const rows = recent.length ? recent.map((task) => `
    <div class="skill-tool-row task-summary-row">
      <label class="task-quick-check" title="Mark complete">
        <input type="checkbox" data-task-quick-toggle="${escapeHtml(taskDraftKey(task))}" data-completed="${task.completed ? "1" : "0"}">
        <span aria-hidden="true"></span>
      </label>
      <div>
        <strong>${escapeHtml(task.list || "Daily")}</strong>
        <span>${escapeHtml(task.short_description || task.description || "")}</span>
      </div>
      <button class="task-delete-mini" type="button" data-task-quick-delete="${escapeHtml(taskDraftKey(task))}" title="Delete task">×</button>
    </div>
  `).join("") : `
    <div class="skill-empty-settings">
      <strong>No pending tasks</strong>
      <span>When this persona tracks tasks, they will appear here.</span>
    </div>
  `;
  return `
    <div class="skill-tool-card">
      <div class="skill-garden-head">
        <span>Task list</span>
        <strong>${escapeHtml(String(data.pending || 0))} pending</strong>
      </div>
      <div class="skill-setting-summary">
        <div><span>Pending</span><strong>${escapeHtml(String(data.pending || 0))}</strong></div>
        <div><span>Completed</span><strong>${escapeHtml(String(data.completed || 0))}</strong></div>
      </div>
      <div class="skill-tool-list task-list-scroll">${rows}</div>
    </div>
  `;
}

function renderTaskDraftPanels() {
  const node = el("skillTasksSummary");
  if (!node) return;
  const pendingTasks = state.taskDrafts.filter((task) => !task.completed && !task.deleted);
  const completedCount = state.taskDrafts.filter((task) => task.completed && !task.deleted).length;
  node.innerHTML = renderTasksSkillSummary({
    pending: pendingTasks.length,
    completed: completedCount,
    recent: pendingTasks,
  });
  wireTasksSkillSummaryControls(node);
  syncTaskSaveButton();
}

function normalizeTaskDraft(task) {
  return {
    id: task.id ?? null,
    temp_id: task.temp_id || "",
    description: task.description || "",
    short_description: task.short_description || task.description || "",
    list: task.list || "Daily",
    completed: Boolean(task.completed),
    deleted: Boolean(task.deleted),
  };
}

function taskDraftKey(task) {
  return task.id !== null && task.id !== undefined && task.id !== ""
    ? `id:${task.id}`
    : `tmp:${task.temp_id || ""}`;
}

function findTaskDraft(key) {
  return state.taskDrafts.find((task) => taskDraftKey(task) === key);
}

function taskDraftPayload(tasks) {
  return tasks
    .filter((task) => !task.deleted)
    .map((task) => {
      const payload = {
        description: task.description || "",
        list: task.list || "Daily",
        completed: Boolean(task.completed),
      };
      if (task.id !== null && task.id !== undefined && task.id !== "") {
        payload.id = Number(task.id);
      }
      return payload;
    });
}

function taskDraftDirty() {
  return JSON.stringify(taskDraftPayload(state.taskDrafts)) !== JSON.stringify(taskDraftPayload(state.taskOriginals));
}

function syncTaskSaveButton() {
  const save = el("skillDoneBtn");
  if (!save || state.currentSkill !== "tasks") return;
  save.textContent = "Save";
  save.disabled = !taskDraftDirty();
}

async function loadTasksSkillEditor() {
  const node = el("skillTasksEditor");
  if (!node || !state.current || state.current.name === "__base__") return;
  node.innerHTML = renderTasksSkillEditor();
  wireTasksSkillEditor(node);
}

function renderTasksSkillEditor() {
  return `
    <div class="skill-tool-card task-editor-card">
      <div class="skill-garden-head">
        <span>Add task</span>
        <strong>Staged until Save</strong>
      </div>
      <div id="skillTaskNotice" class="notice-pill task-local-notice hidden"></div>
      <div class="task-add-row">
        <label class="task-editor-field wide" title="Add a new checklist item for this persona.">
          <span>New Task</span>
          <input id="taskNewDescription" type="text" placeholder="What should this persona track?">
        </label>
        <label class="task-editor-field" title="Optional list name. Daily is the default.">
          <span>List Name</span>
          <input id="taskNewList" type="text" value="Daily">
        </label>
        <button id="taskAddBtn" class="subtle-wide-btn task-add-btn" type="button">Add</button>
      </div>
      <p class="task-editor-hint">List name is a free-text category, not a dropdown. Use names like Daily, Pulse, Home, or leave Daily.</p>
    </div>`;
}

function wireTasksSkillEditor(root) {
  root.querySelector("#taskAddBtn")?.addEventListener("click", () => { void addTaskFromSkillEditor(); });
  ["taskNewDescription", "taskNewList"].forEach((id) => {
    root.querySelector(`#${id}`)?.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey) return;
      event.preventDefault();
      void addTaskFromSkillEditor();
    });
  });
}

function wireTasksSkillSummaryControls(root) {
  root.querySelectorAll("[data-task-quick-toggle]").forEach((button) => {
    button.addEventListener("click", () => {
      void toggleTaskFromSkillEditor(button.dataset.taskQuickToggle, button.dataset.completed === "1");
    });
  });
  root.querySelectorAll("[data-task-quick-delete]").forEach((button) => {
    button.addEventListener("click", () => { void deleteTaskFromSkillEditor(button.dataset.taskQuickDelete); });
  });
}

async function addTaskFromSkillEditor() {
  if (!state.current) return;
  const description = el("taskNewDescription")?.value || "";
  const listName = el("taskNewList")?.value || "Daily";
  if (!text(description).trim()) {
    setTaskSkillNotice("Task description is required.");
    return;
  }
  state.taskDrafts.push(normalizeTaskDraft({
    temp_id: `new-${Date.now()}-${Math.random().toString(16).slice(2)}`,
    description,
    short_description: description,
    list: text(listName).trim() || "Daily",
    completed: false,
  }));
  if (el("taskNewDescription")) el("taskNewDescription").value = "";
  if (el("taskNewList")) el("taskNewList").value = "Daily";
  renderTaskDraftPanels();
  setTaskSkillNotice("Task staged. Press Save to write it to the database.");
}

async function toggleTaskFromSkillEditor(taskKey, completed) {
  if (!state.current || !taskKey) return;
  const task = findTaskDraft(taskKey);
  if (!task) return;
  task.completed = !completed;
  renderTaskDraftPanels();
  setTaskSkillNotice(`Task ${completed ? "reopened" : "completed"} in draft. Press Save to confirm.`);
}

async function deleteTaskFromSkillEditor(taskKey) {
  if (!state.current || !taskKey) return;
  const ok = await showConfirm(
    "Delete this task?",
    "This removes the task from the draft. It will not touch the database until you press Save.",
    "Delete",
    "danger"
  );
  if (!ok) return;
  const task = findTaskDraft(taskKey);
  if (!task) return;
  task.deleted = true;
  renderTaskDraftPanels();
  setTaskSkillNotice("Task removed from draft. Press Save to confirm.");
}

async function saveTaskDrafts() {
  if (!state.current || state.current.name === "__base__") return false;
  if (!taskDraftDirty()) {
    setTaskSkillNotice("No task changes to save.");
    return false;
  }
  const result = await api().save_tasks(state.current.name, taskDraftPayload(state.taskDrafts));
  if (!result.ok) {
    setTaskSkillNotice(result.error || "Could not save tasks.", state.taskUndoStamp);
    return false;
  }
  state.taskUndoStamp = result.undo_stamp || "";
  state.taskOriginals = (result.tasks || []).map(normalizeTaskDraft);
  state.taskDrafts = (result.tasks || []).map(normalizeTaskDraft);
  renderTaskDraftPanels();
  setTaskSkillNotice(
    result.running
      ? "Tasks saved. Running persona can see them next time it lists tasks."
      : "Tasks saved.",
    state.taskUndoStamp
  );
  return true;
}

async function undoTaskDbEdit() {
  if (!state.current || !state.taskUndoStamp) return;
  const stamp = state.taskUndoStamp;
  const result = await api().restore_db_before_image(state.current.name, stamp);
  if (!result.ok) {
    setTaskSkillNotice(result.error || "Could not undo task edit.", stamp);
    return;
  }
  state.taskUndoStamp = "";
  await refreshTaskSkillPanels();
  setTaskSkillNotice("Task edit undone.");
}

async function refreshTaskSkillPanels() {
  await loadTasksSkillSummary();
  await loadTasksSkillEditor();
}

function setTaskSkillNotice(message, undoStamp = "") {
  const notice = el("skillTaskNotice");
  if (!notice) return;
  notice.innerHTML = `
    <span>${escapeHtml(message || "")}</span>
    ${undoStamp ? `<button class="notice-undo-btn" type="button">Undo</button>` : ""}`;
  notice.classList.toggle("hidden", !message);
  const button = notice.querySelector(".notice-undo-btn");
  if (button) button.addEventListener("click", () => { void undoTaskDbEdit(); });
}

function loadingSkillPanel(title, message) {
  return `
    <div class="skill-empty-settings">
      <strong>${escapeHtml(title)}</strong>
      <span>${escapeHtml(message)}</span>
    </div>
  `;
}

function renderChannelsLegacy(channels) {
  const node = el("channels");
  if (!channels?.length) {
    node.innerHTML = `<span class="channel off">No channels configured</span>`;
    return;
  }
  node.innerHTML = channels.map((channel) => (
    `<span class="channel ${channel.enabled ? "" : "off"}">${channel.enabled ? "on" : "off"} · ${escapeHtml(channel.label)}</span>`
  )).join("");
}

function renderChannels(channels) {
  const node = el("channels");
  if (!channels?.length) {
    node.innerHTML = `<span class="channel off">No channels configured</span>`;
    return;
  }
  const editable = state.current?.name && state.current.name !== "__base__";
  const tooltips = {
    telegram: "Bidirectional chat - receives messages and sends notifications via Telegram bot",
    toast: "Windows desktop notifications when the persona has something to say",
    lor: "Posts to the Local Reddit forum. Also requires the LoR skill to be enabled",
  };
  node.innerHTML = channels.map((channel) => (
    `<button class="channel channel-toggle ${channel.enabled ? "on" : ""}" type="button"
      data-channel="${escapeHtml(channel.name)}" title="${escapeHtml(tooltips[channel.name] || "Toggle channel")}"
      ${editable ? "" : "disabled"}>
      <span class="channel-dot" aria-hidden="true"></span>
      <span>${escapeHtml(channel.label)}</span>
    </button>`
  )).join("");
  node.querySelectorAll(".channel-toggle").forEach((button) => {
    button.addEventListener("click", () => {
      if (!editable) return;
      const channel = state.current.channels.find((item) => item.name === button.dataset.channel);
      if (!channel) return;
      channel.enabled = !channel.enabled;
      renderChannels(state.current.channels);
      setDirty(hasEditableChanges());
      renderSecrets(state.current.key_status || {});
    });
  });
}

function renderCoreAnchorIndicators(statuses) {
  document.querySelectorAll("[data-core-anchor]").forEach((button) => {
    const anchor = button.dataset.coreAnchor;
    const status = statuses?.[anchor] || {};
    const hasContent = Boolean(status.has_content);
    button.classList.toggle("has-content", hasContent);
    button.classList.toggle("is-empty", !hasContent);
    if (!button.dataset.baseTitle) {
      button.dataset.baseTitle = button.getAttribute("title") || "View core anchor";
    }
    button.setAttribute(
      "title",
      `${button.dataset.baseTitle} (${hasContent ? "has notes" : "empty"})`
    );
  });
}

function providerKeyLabel(status) {
  if (status.provider_type === "custom") return status.api_key_env || "API Key";
  return PROVIDER_LABELS[status.provider_type] || status.api_key_env || "API Key";
}

function providerDisplayName(status) {
  return PROVIDER_NAMES[status.provider_type] || status.provider_type || "Provider";
}

function secretStatusLabel(source, isSet) {
  if (source === "persona") return "Set";
  if (source === "inherited") return "Inherited";
  return isSet ? "Set" : "Missing";
}

function secretStatusClass(source, isSet) {
  if (source === "persona") return "set";
  if (source === "inherited") return "inherited";
  return isSet ? "set" : "missing";
}

function renderProviderWarnings(status) {
  const box = el("providerWarnings");
  const messages = [];

  if (status.api_key_mismatch) {
    messages.push(`${providerDisplayName(status)} key mismatch — reading from ${status.api_key_env}, expected ${status.expected_api_key_env}. Re-select the provider to reset it.`);
  }

  if (providerKeyMissing(status)) {
    const envVar = providerKeyEnv(status);
    if (status.provider_type === "custom" && !envVar) {
      messages.push("No API key configured - set provider.api_key_env in config.yaml");
    } else {
      messages.push(`${providerDisplayName(status)} API key not found - set ${envVar || "provider.api_key_env"} in your .env file`);
    }
  }

  if (status.telegram_enabled && !status.telegram_set) {
    messages.push("Telegram enabled but TELEGRAM_BOT_TOKEN not found in .env");
  }

  if (!messages.length) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }

  box.innerHTML = messages.map((message) => (
    `<div class="provider-warning">${escapeHtml(message)}</div>`
  )).join("");
  box.classList.remove("hidden");
}

function renderSecrets(status) {
  const normalized = normalizeKeyStatus(status || {});

  const isLocal = normalized.provider_type === "local";
  el("apiKeyRow").classList.toggle("hidden", isLocal);
  if (!isLocal) {
    el("apiKeyName").textContent = providerKeyLabel(normalized);
    el("apiKeyStatus").textContent = secretStatusLabel(normalized.api_key_source, normalized.api_key_set);
    el("apiKeyStatus").className = secretStatusClass(normalized.api_key_source, normalized.api_key_set);
  }

  el("telegramStatus").textContent = secretStatusLabel(normalized.telegram_source, normalized.telegram_set);
  el("telegramStatus").className = secretStatusClass(normalized.telegram_source, normalized.telegram_set);
  el("editSecretsBtn").disabled = !state.current || state.current.name === "__base__";
  renderProviderWarnings(normalized);
  renderProcessButton(state.current);
}

function secretBadgeLabel(source) {
  if (source === "persona") return "Set";
  if (source === "inherited") return "Inherited";
  return "Missing";
}

function secretPlaceholder(key) {
  const placeholders = {
    OPENROUTER_API_KEY: "sk-or-v1-...",
    OPENAI_API_KEY: "sk-proj-...",
    ANTHROPIC_API_KEY: "sk-ant-...",
    TELEGRAM_BOT_TOKEN: "123456:ABC-...",
  };
  return placeholders[key] || "paste key here";
}

function secretInputPlaceholder(secret) {
  if (secret.source === "persona") return "Paste replacement, or use Reveal";
  if (secret.source === "inherited") return "Inherited from root .env";
  return secretPlaceholder(secret.key);
}

function selectedSecretKeys(data) {
  const providerType = selectedProviderType({ provider_type: data.provider_type });
  const keys = ["TELEGRAM_BOT_TOKEN"];
  const configuredKey = text(data.api_key_env).trim();
  const providerKey = configuredKey || EXPECTED_ENV_VARS[providerType];
  if (providerKey) {
    keys.unshift(providerKey);
  } else if (providerType === "custom") {
    const standardKeys = new Set(Object.values(EXPECTED_ENV_VARS).concat("TELEGRAM_BOT_TOKEN"));
    const customSecret = (data.secrets || []).find((secret) => !standardKeys.has(secret.key));
    if (customSecret) keys.unshift(customSecret.key);
  }
  return new Set(keys);
}

function updateSecretsSaveState() {
  const dirty = Array.from(state.secretsRows.values()).some((row) => row.dirty);
  el("secretsSave").disabled = !dirty;
}

async function revealSecret(row, input, button) {
  if (row.dirty) {
    const showing = input.type === "text";
    input.type = showing ? "password" : "text";
    button.textContent = showing ? "Reveal" : "Hide";
    button.title = showing ? "Reveal value" : "Hide value";
    return;
  }
  if (row.revealed) {
    input.type = "password";
    input.value = row.displayValue || "";
    row.revealed = false;
    button.textContent = "Reveal";
    button.title = "Reveal value";
    return;
  }
  if (!row.valueLoaded) {
    const result = await api().reveal_secret(state.current.name, row.key);
    if (!result.ok) {
      setNotice(result.error || "Could not reveal secret.", "warning");
      return;
    }
    row.loadedValue = result.value || "";
    row.valueLoaded = true;
  }
  input.type = "text";
  input.value = row.loadedValue;
  row.revealed = true;
  button.textContent = "Hide";
  button.title = "Hide value";
}

async function copySecretToPersona(row, input) {
  if (!row.valueLoaded) {
    const result = await api().reveal_secret(state.current.name, row.key);
    if (!result.ok) {
      setNotice(result.error || "Could not copy inherited key.", "warning");
      return;
    }
    row.loadedValue = result.value || "";
    row.valueLoaded = true;
  }
  input.value = row.loadedValue;
  input.type = "password";
  row.revealed = false;
  row.dirty = true;
  row.remove = false;
  row.value = row.loadedValue;
  row.displayValue = row.loadedValue ? "********" : "";
  updateSecretsSaveState();
}

function renderSecretsModal(data) {
  const body = el("secretsBody");
  state.secretsRows = new Map();
  const providerType = selectedProviderType({ provider_type: data.provider_type });
  el("secretsTitle").textContent = providerType === "local"
    ? "Persona Keys"
    : `${providerDisplayName({ provider_type: providerType })} Keys`;
  body.innerHTML = "";

  const visibleKeys = selectedSecretKeys(data);
  (data.secrets || []).filter((secret) => visibleKeys.has(secret.key)).forEach((secret) => {
    const rowState = {
      key: secret.key,
      source: secret.source,
      dirty: false,
      remove: false,
      revealed: false,
      valueLoaded: false,
      loadedValue: "",
      value: "",
      displayValue: "",
    };
    state.secretsRows.set(secret.key, rowState);

    const row = document.createElement("div");
    row.className = "secret-edit-row";
    row.dataset.key = secret.key;
    row.innerHTML = `
      <div class="secret-edit-head">
        <span class="secret-edit-label">${escapeHtml(secret.label || secret.key)}</span>
        <span class="secret-badge secret-badge-${escapeHtml(secret.source)}">${escapeHtml(secretBadgeLabel(secret.source))}</span>
      </div>
      <div class="secret-input-row">
        <input class="secret-input" type="password" placeholder="${escapeHtml(secretInputPlaceholder(secret))}">
      </div>
      <div class="secret-row-actions"></div>
      <div class="secret-hint"></div>
    `;
    const input = row.querySelector(".secret-input");
    const actions = row.querySelector(".secret-row-actions");
    const hint = row.querySelector(".secret-hint");

    if (secret.source === "persona") {
      hint.textContent = `Stored in this persona's .env (${secret.masked || "masked"}). Paste a new value to replace it, or remove this persona's copy. Root .env is not touched.`;
    } else if (secret.source === "inherited") {
      hint.textContent = `Inherited from root .env (${secret.masked || "masked"}). Copy to persona if you want this companion to carry its own key.`;
    } else {
      hint.textContent = "Not set. Paste a key here to save it in this persona's .env.";
    }

    input.addEventListener("input", () => {
      rowState.dirty = true;
      rowState.remove = false;
      rowState.value = input.value;
      rowState.displayValue = input.value;
      updateSecretsSaveState();
    });

    if (secret.source !== "missing") {
      const revealBtn = document.createElement("button");
      revealBtn.type = "button";
      revealBtn.className = "secret-mini-btn";
      revealBtn.textContent = "Reveal";
      revealBtn.title = "Reveal value";
      revealBtn.addEventListener("click", () => revealSecret(rowState, input, revealBtn));
      actions.appendChild(revealBtn);
    }

    if (secret.source === "inherited") {
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "secret-mini-btn";
      copyBtn.textContent = "Copy to persona";
      copyBtn.addEventListener("click", () => copySecretToPersona(rowState, input));
      actions.appendChild(copyBtn);
    }

    if (secret.source === "persona") {
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "secret-mini-btn danger";
      removeBtn.textContent = "Remove persona copy";
      removeBtn.title = "Delete this key only from the persona .env. Root .env is not touched.";
      removeBtn.addEventListener("click", () => {
        input.value = "";
        input.type = "password";
        rowState.dirty = true;
        rowState.remove = true;
        rowState.value = "";
        rowState.displayValue = "";
        hint.textContent = "This persona's copy will be removed on save. Root .env is not touched.";
        updateSecretsSaveState();
      });
      actions.appendChild(removeBtn);
    }

    body.appendChild(row);
  });
  updateSecretsSaveState();
}

async function openSecretsModal() {
  const persona = state.current?.name;
  if (!persona || persona === "__base__") return;
  const confirmed = await showConfirm(
    "Edit API Keys",
    "This can reveal sensitive values. Continue?",
    "Open",
    "secondary"
  );
  if (!confirmed) return;
  const result = await api().get_secrets(persona);
  if (!result.ok) {
    setNotice(result.error || "Could not load secrets.", "warning");
    return;
  }
  renderSecretsModal(result);
  el("secretsDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
}

function closeSecretsModal() {
  el("secretsDialog").classList.add("hidden");
  document.body.classList.remove("modal-open");
  state.secretsRows = new Map();
}

async function saveSecrets() {
  const persona = state.current?.name;
  if (!persona || persona === "__base__") return;

  const updates = {};
  state.secretsRows.forEach((row) => {
    if (!row.dirty) return;
    updates[row.key] = row.remove ? null : row.value;
  });
  if (!Object.keys(updates).length) {
    closeSecretsModal();
    return;
  }

  const wasRunning = currentPersonaIsRunning();
  const result = await api().save_secrets(persona, updates);
  if (!result.ok) {
    setNotice(result.error || "Could not save keys.", "warning");
    return;
  }
  const status = await api().get_key_status(persona);
  state.current.key_status = status;
  renderSecrets(status);
  closeSecretsModal();
  if (result.changed && wasRunning) {
    setNotice("Keys saved. Restart the persona for changes to take effect.", "warning", NOTICE_WARNING_MS);
    setFooterNotice("Restart needed: saved keys take effect after restart.");
  } else {
    setNotice(result.changed ? "Keys saved." : "No key changes to save.", "info", NOTICE_INFO_MS);
  }
}

function renderIdentity(data) {
  const identity = data.identity || {};
  const summary = data.summary || {};
  const fields = {
    identityName: text(identity.name),
    identityUser: text(identity.user_name),
    identityModel: text(identity.model || summary.model_display),
    systemPrompt: text(identity.system_prompt),
    relationshipContext: text(identity.relationship_context),
    voiceNotes: text(identity.voice_notes),
  };
  Object.entries(fields).forEach(([id, value]) => {
    const field = el(id);
    if (!field) return;
    field.value = value;
    if (field.tagName === "TEXTAREA") {
      field.scrollTop = 0;
      field.setSelectionRange(0, 0);
    }
  });
  state.currentTraits = Array.isArray(identity.traits) ? [...identity.traits] : [];
  renderTraits();
}

function renderTraits() {
  const container = el("traits");
  const editable = Boolean(state.current?.name && state.current.name !== "__base__");
  container.innerHTML = "";

  if (!state.currentTraits.length && !editable) {
    const empty = document.createElement("span");
    empty.className = "chip";
    empty.textContent = "No traits listed";
    container.appendChild(empty);
    return;
  }

  state.currentTraits.forEach((trait, index) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = trait;
    if (editable) chip.addEventListener("click", () => startTraitEdit(index));
    container.appendChild(chip);
  });

  if (editable) {
    const add = document.createElement("span");
    add.className = "chip-add";
    add.textContent = "+ add";
    add.addEventListener("click", startTraitAdd);
    container.appendChild(add);
  }
}

function markDirtyIfChanged() {
  setDirty(hasEditableChanges());
}

function traitExists(text, ignoreIndex = -1) {
  const normalized = text.trim().toLowerCase();
  return state.currentTraits.some((trait, index) => (
    index !== ignoreIndex && trait.trim().toLowerCase() === normalized
  ));
}

function startTraitEdit(index) {
  if (state.current?.name === "__base__") return;
  const container = el("traits");
  const chip = container.children[index];
  if (!chip) return;

  const wrapper = document.createElement("span");
  wrapper.className = "chip-editing";

  const input = document.createElement("input");
  input.type = "text";
  input.className = "chip-edit";
  input.value = state.currentTraits[index] || "";
  input.maxLength = 200;

  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "chip-cancel";
  cancel.textContent = "×";
  cancel.title = "Cancel edit";
  cancel.addEventListener("click", () => renderTraits());

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "chip-delete";
  remove.textContent = "Delete";
  remove.title = "Delete trait";
  remove.addEventListener("click", () => {
    state.currentTraits.splice(index, 1);
    renderTraits();
    markDirtyIfChanged();
  });

  wrapper.appendChild(input);
  wrapper.appendChild(cancel);
  wrapper.appendChild(remove);
  chip.replaceWith(wrapper);
  input.focus();
  input.select();

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commitTraitEdit(index, input.value);
    }
    if (e.key === "Escape") {
      renderTraits();
    }
  });
  input.addEventListener("blur", (e) => {
    if (e.relatedTarget === cancel || e.relatedTarget === remove) return;
    commitTraitEdit(index, input.value);
  });
}

function startTraitAdd() {
  if (state.current?.name === "__base__") return;
  const container = el("traits");
  const addBtn = container.querySelector(".chip-add");
  if (!addBtn) return;

  const wrapper = document.createElement("span");
  wrapper.className = "chip-editing";

  const input = document.createElement("input");
  input.type = "text";
  input.className = "chip-edit";
  input.placeholder = "new trait";
  input.maxLength = 200;

  wrapper.appendChild(input);
  addBtn.before(wrapper);
  input.focus();

  let committed = false;
  function commit() {
    if (committed) return;
    committed = true;
    const text = input.value.trim();
    if (text && !traitExists(text)) {
      state.currentTraits.push(text);
      markDirtyIfChanged();
    }
    renderTraits();
  }

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      commit();
    }
    if (e.key === "Escape") {
      renderTraits();
    }
  });
  input.addEventListener("blur", commit);
}

function commitTraitEdit(index, value) {
  const text = value.trim();
  if (text && !traitExists(text, index)) {
    state.currentTraits[index] = text;
  } else if (!text) {
    state.currentTraits.splice(index, 1);
  }
  renderTraits();
  markDirtyIfChanged();
}

function renderHero(data) {
  const summary = data.summary || {};
  const displayName = data.display_name || summary.display_name || data.name;
  el("selectedPersonaName").textContent = displayName;
  el("displayName").textContent = displayName;
  el("personaMeta").textContent = [
    summary.model_display,
    summary.provider_type,
    summary.max_context ? `${summary.max_context} context` : "",
    data.status?.pid ? `pid ${data.status.pid}` : "",
    isRemotePersona(data) ? `on ${data.remote.host || "the box"}` : "",
  ].filter(Boolean).join(" · ");
  renderRemoteChrome(data);

  const isBase = data.name === "__base__";
  const avatar = el("avatar");
  avatar.innerHTML = "";
  if (data.paths?.avatar) {
    const img = document.createElement("img");
    img.src = data.paths.avatar;
    img.alt = "";
    avatar.appendChild(img);
  } else {
    avatar.textContent = firstLetter(displayName);
  }
  // The avatar doubles as the "edit avatar & accent" button — but not for the
  // base config, which has no persona to theme.
  avatar.classList.toggle("clickable", !isBase);
  if (isBase) {
    avatar.removeAttribute("role");
    avatar.removeAttribute("tabindex");
    avatar.removeAttribute("title");
  } else {
    avatar.setAttribute("role", "button");
    avatar.setAttribute("tabindex", "0");
    avatar.setAttribute("title", "Set avatar & accent color");
  }

  // Recolor the whole UI to this persona's accent (default orange for base).
  if (isBase) {
    resetAccent();
  } else {
    applyAccent(normalizeAccent(data.config?.accent));
  }
}

const DEFAULT_ACCENT = "#f97316";
const ACCENT_HEX_RE = /^#[0-9a-fA-F]{6}$/;
const ACCENT_VARS = ["--accent", "--accent-hover", "--accent-rgb", "--accent-deep", "--accent-deeper"];

function normalizeAccent(value) {
  return typeof value === "string" && ACCENT_HEX_RE.test(value.trim())
    ? value.trim().toLowerCase()
    : DEFAULT_ACCENT;
}

function hexToRgb(hex) {
  const parts = hex.replace("#", "").match(/.{2}/g) || ["00", "00", "00"];
  return {
    r: parseInt(parts[0], 16),
    g: parseInt(parts[1], 16),
    b: parseInt(parts[2], 16),
  };
}

function clampChannel(value) {
  return Math.max(0, Math.min(255, Math.round(value)));
}

function rgbToHex(r, g, b) {
  return "#" + [r, g, b].map((v) => clampChannel(v).toString(16).padStart(2, "0")).join("");
}

// Mix toward white / black by `amount` (0..1).
function lightenHex(hex, amount) {
  const { r, g, b } = hexToRgb(hex);
  return rgbToHex(r + (255 - r) * amount, g + (255 - g) * amount, b + (255 - b) * amount);
}

function darkenHex(hex, amount) {
  const { r, g, b } = hexToRgb(hex);
  return rgbToHex(r * (1 - amount), g * (1 - amount), b * (1 - amount));
}

// Override the accent CSS custom properties on :root. --accent-dim and
// --accent-line are defined in style.css in terms of --accent-rgb, so setting
// --accent-rgb recolors every rgba(...) glow/tint too.
function applyAccent(hex) {
  const accent = normalizeAccent(hex);
  const { r, g, b } = hexToRgb(accent);
  const root = document.documentElement.style;
  root.setProperty("--accent", accent);
  root.setProperty("--accent-hover", lightenHex(accent, 0.12));
  root.setProperty("--accent-rgb", `${r}, ${g}, ${b}`);
  root.setProperty("--accent-deep", darkenHex(accent, 0.12));
  root.setProperty("--accent-deeper", darkenHex(accent, 0.24));
}

// Drop the inline overrides so the stylesheet's default orange applies.
function resetAccent() {
  const root = document.documentElement.style;
  ACCENT_VARS.forEach((prop) => root.removeProperty(prop));
}

// --- Avatar & accent modal (opened from the header avatar) ---

function setAvatarNotice(message) {
  el("avatarNotice").textContent = message;
}

// Reads the live persona into the modal's working state and repaints the modal.
// Used on open and after a successful save (re-baseline).
function resetAvatarModalFromCurrent() {
  const data = state.current || {};
  const accent = normalizeAccent(data.config?.accent);
  state.avatarModal = {
    baseAccent: accent,
    accent,
    baseAvatar: data.paths?.avatar || "",
    pending: null, // null = unchanged, {path, preview} = new pick, {cleared:true}
  };
  setAvatarAccentInputs(accent);
  renderAvatarPreview();
}

function setAvatarAccentInputs(hex) {
  const accent = normalizeAccent(hex);
  el("avatarAccentColor").value = accent;
  el("avatarAccentHex").value = accent;
}

function renderAvatarPreview() {
  const modal = state.avatarModal;
  const preview = el("avatarPreview");
  preview.innerHTML = "";
  let src = "";
  if (modal.pending && modal.pending.preview) {
    src = modal.pending.preview;
  } else if (!(modal.pending && modal.pending.cleared)) {
    src = modal.baseAvatar;
  }
  if (src) {
    const img = document.createElement("img");
    img.src = src;
    img.alt = "";
    preview.appendChild(img);
  } else {
    preview.textContent = firstLetter(state.current?.display_name || state.current?.name);
  }
  const hasImage = Boolean(src);
  el("avatarRemoveBtn").disabled = !hasImage;
}

function avatarIsDirty() {
  const modal = state.avatarModal;
  if (!modal) return false;
  return modal.pending !== null || modal.accent !== modal.baseAccent;
}

function openAvatarDialog() {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  resetAvatarModalFromCurrent();
  setAvatarNotice("Pick a photo and set this companion's accent color.");
  el("avatarDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
}

function hideAvatarDialog() {
  // Undo any live accent preview back to the persona's saved accent.
  if (state.avatarModal) applyAccent(state.avatarModal.baseAccent);
  el("avatarDialog").classList.add("hidden");
  state.avatarModal = null;
  document.body.classList.remove("modal-open");
}

async function closeAvatarDialog() {
  if (avatarIsDirty()) {
    const ok = await showConfirm(
      "Discard unsaved changes?",
      "You have unsaved avatar or accent changes. Closing now will discard them.",
      "Discard",
      "secondary"
    );
    if (!ok) return;
  }
  hideAvatarDialog();
}

async function chooseAvatarPhoto() {
  if (!state.avatarModal) return;
  const result = await api().pick_avatar(state.current.name, state.avatarModal.baseAvatar);
  if (!result || result.ok === false) {
    if (result && result.error) setAvatarNotice(result.error);
    return;
  }
  state.avatarModal.pending = { path: result.path, preview: result.preview };
  renderAvatarPreview();
  setAvatarNotice("New photo ready — Save to apply.");
}

function removeAvatarPhoto() {
  const modal = state.avatarModal;
  if (!modal) return;
  if (!modal.baseAvatar && !(modal.pending && modal.pending.preview)) {
    setAvatarNotice("No photo to remove.");
    return;
  }
  modal.pending = { cleared: true };
  renderAvatarPreview();
  setAvatarNotice("Photo will be removed on Save — the letter returns.");
}

function onAvatarAccentColorInput() {
  const hex = normalizeAccent(el("avatarAccentColor").value);
  el("avatarAccentHex").value = hex;
  state.avatarModal.accent = hex;
  applyAccent(hex); // live preview
}

function onAvatarAccentHexInput() {
  const raw = el("avatarAccentHex").value.trim();
  if (!ACCENT_HEX_RE.test(raw)) return; // wait for a full valid hex
  const hex = raw.toLowerCase();
  el("avatarAccentColor").value = hex;
  state.avatarModal.accent = hex;
  applyAccent(hex); // live preview
}

function resetAvatarAccent() {
  if (!state.avatarModal) return;
  state.avatarModal.accent = DEFAULT_ACCENT;
  setAvatarAccentInputs(DEFAULT_ACCENT);
  applyAccent(DEFAULT_ACCENT);
}

async function saveAvatarEditor() {
  const modal = state.avatarModal;
  if (!modal) return;
  if (!avatarIsDirty()) {
    setAvatarNotice("No changes to save.");
    return;
  }
  const persona = state.current.name;

  if (modal.pending && modal.pending.path) {
    const res = await api().set_avatar(persona, modal.pending.path);
    if (!res.ok) {
      setAvatarNotice(res.error || "Could not save the avatar.");
      return;
    }
  } else if (modal.pending && modal.pending.cleared) {
    const res = await api().clear_avatar(persona);
    if (!res.ok) {
      setAvatarNotice(res.error || "Could not remove the avatar.");
      return;
    }
  }

  if (modal.accent !== modal.baseAccent) {
    const res = await api().set_accent(persona, modal.accent);
    if (!res.ok) {
      setAvatarNotice(res.error || "Could not save the accent color.");
      return;
    }
  }

  // Reload persona detail so paths.avatar + config.accent refresh and the hero
  // re-renders (image ↔ letter, recolor). Keeps the modal open, then re-baselines.
  await loadPersona(persona);
  resetAvatarModalFromCurrent();
  setAvatarNotice("Saved.");
}

function syncBaseUrlVisibility() {
  const providerType = el("providerType").value;
  const needsBaseUrl = providerType === "custom" || providerType === "bedrock";
  el("baseUrlRow").classList.toggle("hidden", !needsBaseUrl);
}

function syncApiKeyEnvVisibility() {
  const providerType = el("providerType").value;
  const supportsOverride = providerType === "custom" || providerType === "bedrock";
  el("apiKeyEnvRow").classList.toggle("hidden", !supportsOverride);
}

function syncAnthropicCacheVisibility() {
  const providerType = el("providerType").value;
  const isAnthropic = providerType === "anthropic" || providerType === "bedrock";
  el("anthropicCacheRow").classList.toggle("hidden", !isAnthropic);
}

function syncLocalServerVisibility() {
  const isLocal = el("providerType").value === "local";
  el("localServerSection").classList.toggle("hidden", !isLocal);
}

// When the user switches to a cloud provider, nudge the API Context up to a
// sane default — but only if it's blank or still at a small/local-ish value,
// so a deliberately-chosen budget is never overwritten.
function maybeBumpCloudContext() {
  if (el("providerType").value === "local") return;
  const field = el("maxContext");
  const current = parseInt(field.value, 10);
  const uncustomized = !field.value.trim() || (Number.isFinite(current) && current <= LOCALISH_CONTEXT_CEILING);
  if (!uncustomized) return;
  field.value = String(CLOUD_DEFAULT_CONTEXT);
  setNotice(
    "Set API context to 128K for this cloud provider — adjust in the Provider section if you need a different budget.",
    "info",
    NOTICE_INFO_MS
  );
}

function renderProvider(data) {
  const summary = data.summary || {};
  const tts = summary.tts || {};
  el("providerType").value = text(summary.provider_type);
  el("providerModel").value = text(summary.provider_model);
  el("providerBaseUrl").value = text(summary.base_url);
  el("providerApiKeyEnv").value = text(data.key_status?.api_key_env || "");
  el("maxContext").value = text(summary.provider_max_context ?? summary.max_context);
  el("anthropicCacheTtl").value = text(summary.cache_ttl, "5m");
  el("anthropicCacheAutomatic").checked = Boolean(summary.cache_automatic);
  el("anthropicCacheDiagnostics").checked = Boolean(summary.cache_diagnostics);
  syncBaseUrlVisibility();
  syncApiKeyEnvVisibility();
  syncAnthropicCacheVisibility();
  syncLocalServerVisibility();
  el("ttsVoice").value = text(tts.voice_description);
  el("ttsSample").value = text(tts.voice_sample);
  el("ttsSampleText").value = text(tts.voice_sample_text);
  syncTtsMode();
}

function renderLocalServer(data) {
  const summary = data.summary || {};
  const server = summary.server || {};
  el("lsLlamaCppDir").value = text(server.llama_cpp_dir);
  el("lsModelsDir").value = text(server.models_dir);
  el("lsModelFile").value = text(summary.model_file);
  el("lsHost").value = text(server.host, "127.0.0.1");
  el("lsPort").value = text(server.port, 8012);
  el("lsGpuLayers").value = text(server.gpu_layers, -1);
  el("lsMaxContext").value = text(summary.local_max_context, 16384);
  el("lsFlashAttn").checked = server.flash_attention !== false;
  el("lsParallel").value = text(server.parallel, 1);
  el("lsMmproj").value = text(summary.mmproj_file);
}

function toggleLocalServerAdvanced() {
  const panel = el("lsAdvanced");
  const isNowHidden = panel.classList.toggle("hidden");
  el("lsAdvancedChevron").textContent = isNowHidden ? "▶" : "▼";
}

function renderHeartbeat(summary) {
  const hb = summary?.heartbeat || {};
  el("hbInterval").value = text(hb.interval_minutes);
  el("hbMin").value = text(hb.interval_min_minutes);
  el("hbMax").value = text(hb.interval_max_minutes);
  el("hbQuietStart").value = text(hb.quiet_hours_start);
  el("hbQuietEnd").value = text(hb.quiet_hours_end);
  el("hbRandomize").checked = Boolean(hb.randomize);
  el("hbDebug").checked = Boolean(hb.debug);
  const awayMode = ["always", "taper", "once"].includes(hb.away_mode) ? hb.away_mode : "always";
  el("hbAwayMode").value = awayMode;
  syncAwayModeHint();
}

const AWAY_MODE_HINTS = {
  always: "Heartbeats keep their usual rhythm while you're away.",
  taper: "Each unanswered heartbeat waits twice as long: 30m, 1h, 2h, 4h…",
  once: "One heartbeat after you go quiet, then none until you write.",
};

function syncAwayModeHint() {
  el("hbAwayHint").textContent = AWAY_MODE_HINTS[el("hbAwayMode").value] || "";
}

function syncTtsMode() {
  const hasSample = Boolean(el("ttsSample").value);
  const badge = el("ttsModeBadge");
  badge.textContent = hasSample ? "Clone mode" : "Design mode";
  badge.className = "tts-badge " + (hasSample ? "clone" : "design");
  el("ttsVoiceHint").textContent = hasSample
    ? "Used in design mode only."
    : "Describe the voice — pitch, tone, warmth, accent. Each generation sounds slightly different.";
  el("ttsSampleTextGroup").classList.toggle("hidden", !hasSample);
  el("ttsSampleClear").classList.toggle("hidden", !hasSample);
}

function editableSnapshot() {
  const providerType = el("providerType").value;
  const apiKeyEnvValue = el("providerApiKeyEnv").value;
  return {
    identity: {
      name: el("identityName").value,
      user_name: el("identityUser").value,
      model: el("identityModel").value,
      system_prompt: el("systemPrompt").value,
      relationship_context: fieldValue("relationshipContext"),
      voice_notes: el("voiceNotes").value,
      traits: [...state.currentTraits],
    },
    provider: {
      type: providerType,
      model: el("providerModel").value,
      base_url: el("providerBaseUrl").value,
      // Keep empty values in the snapshot so clearing a stale override remains
      // detectable even when the provider field becomes hidden again.
      api_key_env: apiKeyEnvValue,
      max_context: el("maxContext").value,
      cache_ttl: el("anthropicCacheTtl").value,
      cache_automatic: Boolean(el("anthropicCacheAutomatic").checked),
      cache_diagnostics: Boolean(el("anthropicCacheDiagnostics").checked),
    },
    model: {
      model_file: el("lsModelFile").value,
      mmproj_file: el("lsMmproj").value,
      max_context: el("lsMaxContext").value,
      temperature: readSliderValue("temperature"),
      max_response_tokens: readSliderValue("max_response_tokens"),
      frequency_penalty: readSliderValue("frequency_penalty"),
      presence_penalty: readSliderValue("presence_penalty"),
      top_p: readSliderValue("top_p"),
      top_k: el("tuningTopK")?.value || "",
      reasoning: Boolean(el("tuningReasoning")?.checked),
      reasoning_effort: el("tuningEffort")?.value || "",
      show_reasoning: Boolean(el("tuningShowReasoning")?.checked),
      max_tool_rounds: el("tuningMaxRounds")?.value || "",
    },
    server: {
      llama_cpp_dir: el("lsLlamaCppDir").value,
      models_dir: el("lsModelsDir").value,
      host: el("lsHost").value,
      port: el("lsPort").value,
      gpu_layers: el("lsGpuLayers").value,
      flash_attention: el("lsFlashAttn").checked,
      parallel: el("lsParallel").value,
    },
    context_budget: {
      recent_tail_exchanges: el("tuningTailExchanges")?.value || "",
    },
    tts: {
      preload: ttsRuntimeValue("preload", false) === true,
      idle_unload_minutes: ttsRuntimeValue("idle_unload_minutes", 5),
      voice_description: el("ttsVoice").value,
      voice_sample: el("ttsSample").value,
      voice_sample_text: el("ttsSampleText").value,
    },
    skills: Object.fromEntries(
      (state.current?.skills || []).map((skill) => [skill.name, Boolean(skill.enabled)])
    ),
    channels: Object.fromEntries(
      (state.current?.channels || []).map((channel) => {
        if (channel.name !== "lor") {
          return [channel.name, Boolean(channel.enabled)];
        }
        const lor = state.current?.config?.channels?.lor || {};
        return [channel.name, {
          enabled: Boolean(channel.enabled),
          author_name: text(lor.author_name),
          model_name: text(lor.model_name),
          context_initial_lookback_hours: lor.context_initial_lookback_hours ?? 72,
        }];
      })
    ),
    paths: {
      lor_data: lorDataPath(),
    },
    context: {
      inject_skills: contextInjectSkills(),
    },
    recall: {
      enabled: Boolean(recallValue("enabled", true)),
      top_k: recallValue("top_k", 6),
    },
    dev_tick: {
      enabled: Boolean(devTickValue("enabled", false)),
      interval_minutes: devTickValue("interval_minutes", 720),
      schedule_time: text(devTickValue("schedule_time", "")),
      max_rounds: devTickValue("max_rounds", 16),
    },
    mcp_servers: JSON.parse(JSON.stringify(mcpServersValue())),
    heartbeat: {
      interval_minutes: el("hbInterval").value,
      interval_min_minutes: el("hbMin").value,
      interval_max_minutes: el("hbMax").value,
      quiet_hours_start: el("hbQuietStart").value,
      quiet_hours_end: el("hbQuietEnd").value,
      randomize: el("hbRandomize").checked,
      debug: el("hbDebug").checked,
      away_mode: el("hbAwayMode").value,
    },
  };
}

function setEditableState(data) {
  const editable = data?.name && data.name !== "__base__";
  [
    "identityName",
    "identityUser",
    "identityModel",
    "systemPrompt",
    "relationshipContext",
    "voiceNotes",
    "providerModel",
    "providerBaseUrl",
    "providerApiKeyEnv",
    "maxContext",
    "lsLlamaCppDir",
    "lsModelsDir",
    "lsModelFile",
    "lsHost",
    "lsPort",
    "lsGpuLayers",
    "lsMaxContext",
    "lsParallel",
    "lsMmproj",
    "ttsVoice",
    "ttsSampleText",
    "hbInterval",
    "hbMin",
    "hbMax",
    "hbQuietStart",
    "hbQuietEnd",
    "tuningMaxRounds",
    "tuningTailExchanges",
  ].forEach((id) => {
    const field = el(id);
    if (field) field.readOnly = !editable;
  });
  [
    "providerType",
    "anthropicCacheTtl",
    "anthropicCacheAutomatic",
    "anthropicCacheDiagnostics",
    "lsFlashAttn",
    "tuningReasoning",
    "tuningEffort",
    "tuningShowReasoning",
    "hbDebug",
    "hbAwayMode",
  ].forEach((id) => {
    const field = el(id);
    if (field) field.disabled = !editable;
  });
  el("ttsSample").readOnly = true;
  el("hbRandomize").disabled = !editable;
  el("ttsSamplePicker").disabled = !editable;
  el("ttsSampleClear").disabled = !editable;
  el("lsLlamaCppDirPicker").disabled = !editable;
  el("lsModelsDirPicker").disabled = !editable;
  el("lsModelFilePicker").disabled = !editable;
  el("lsMmprojPicker").disabled = !editable;
  el("lsMmprojClear").disabled = !editable;
  state.originalEditable = editableSnapshot();
  setDirty(false);
  setCanUndo(false);
}

function parseHeartbeatNumber(value) {
  return value === "" ? "" : Number(value);
}

function readSliderValue(key) {
  const row = document.querySelector(`.slider-row[data-key="${key}"]`);
  if (!row) return "";
  const raw = row.querySelector(".slider-value")?.textContent || "";
  const value = Number(raw);
  if (Number.isNaN(value)) return "";
  return row.dataset.fmt === "0" ? String(Math.round(value)) : value.toFixed(2);
}

function numberOrEmpty(value) {
  return value === "" ? "" : Number(value);
}

function collectEditableChanges() {
  const current = editableSnapshot();
  const original = state.originalEditable || { identity: {}, provider: {}, server: {}, model: {}, context_budget: {}, tts: {}, skills: {}, channels: {}, paths: {}, context: {}, recall: {}, dev_tick: {}, heartbeat: {} };
  const changes = { identity: {}, provider: {}, server: {}, model: {}, context_budget: {}, tts: {}, skills: {}, channels: {}, paths: {}, context: {}, recall: {}, dev_tick: {}, heartbeat: {} };

  for (const [key, value] of Object.entries(current.identity)) {
    if (key === "traits") {
      if (JSON.stringify(value) !== JSON.stringify(original.identity?.traits || [])) {
        changes.identity.traits = value;
      }
    } else if (value !== original.identity?.[key]) {
      changes.identity[key] = value;
    }
  }

  for (const [key, value] of Object.entries(current.provider)) {
    if (value !== original.provider?.[key]) {
      changes.provider[key] = key === "max_context" ? numberOrEmpty(value) : value;
    }
  }

  for (const [key, value] of Object.entries(current.server)) {
    if (value !== original.server?.[key]) {
      changes.server[key] = key === "flash_attention"
        ? value
        : ["llama_cpp_dir", "models_dir", "host"].includes(key)
          ? value
          : numberOrEmpty(value);
    }
  }

  for (const [key, value] of Object.entries(current.model)) {
    if (value !== original.model?.[key]) {
      changes.model[key] = ["reasoning", "show_reasoning"].includes(key)
        ? value
        : ["max_response_tokens", "max_context", "max_tool_rounds", "top_k"].includes(key)
          ? numberOrEmpty(value)
          : ["temperature", "frequency_penalty", "presence_penalty", "top_p"].includes(key)
            ? numberOrEmpty(value)
            : value;
    }
  }

  for (const [key, value] of Object.entries(current.context_budget)) {
    if (value !== original.context_budget?.[key]) {
      changes.context_budget[key] = numberOrEmpty(value);
    }
  }

  for (const [key, value] of Object.entries(current.tts)) {
    if (value !== original.tts?.[key]) {
      changes.tts[key] = key === "idle_unload_minutes"
        ? numberOrEmpty(value)
        : value;
    }
  }

  for (const [key, value] of Object.entries(current.skills)) {
    if (value !== original.skills?.[key]) {
      changes.skills[key] = value;
    }
  }

  for (const [key, value] of Object.entries(current.channels)) {
    const originalValue = original.channels?.[key];
    if (typeof value === "object" && value !== null) {
      const channelChanges = {};
      for (const [field, fieldValue] of Object.entries(value)) {
        if (fieldValue !== originalValue?.[field]) {
          channelChanges[field] = fieldValue;
        }
      }
      if (Object.keys(channelChanges).length > 0) {
        changes.channels[key] = channelChanges;
      }
    } else if (value !== originalValue) {
      changes.channels[key] = value;
    }
  }

  for (const [key, value] of Object.entries(current.paths)) {
    if (value !== original.paths?.[key]) {
      changes.paths[key] = value;
    }
  }

  for (const [key, value] of Object.entries(current.context)) {
    const originalValue = original.context?.[key] || [];
    if (JSON.stringify(value) !== JSON.stringify(originalValue)) {
      changes.context[key] = value;
    }
  }

  for (const [key, value] of Object.entries(current.recall)) {
    if (value !== original.recall?.[key]) {
      changes.recall[key] = key === "enabled" ? value : numberOrEmpty(value);
    }
  }

  for (const [key, value] of Object.entries(current.dev_tick)) {
    if (value !== original.dev_tick?.[key]) {
      changes.dev_tick[key] = key === "enabled" ? value : key === "schedule_time" ? value : numberOrEmpty(value);
    }
  }

  for (const [key, value] of Object.entries(current.heartbeat)) {
    if (value !== original.heartbeat?.[key]) {
      changes.heartbeat[key] = ["randomize", "debug", "away_mode"].includes(key) ? value : parseHeartbeatNumber(value);
    }
  }

  // Absent = untouched; the backend replaces the whole list when present.
  if (JSON.stringify(current.mcp_servers) !== JSON.stringify(original.mcp_servers || [])) {
    changes.mcp_servers = current.mcp_servers;
  }

  return changes;
}

function hasEditableChanges() {
  const changes = collectEditableChanges();
  return Object.keys(changes.identity).length > 0
    || Object.keys(changes.provider).length > 0
    || Object.keys(changes.server).length > 0
    || Object.keys(changes.model).length > 0
    || Object.keys(changes.context_budget).length > 0
    || Object.keys(changes.tts).length > 0
    || Object.keys(changes.skills).length > 0
    || Object.keys(changes.channels).length > 0
    || Object.keys(changes.paths).length > 0
    || Object.keys(changes.context).length > 0
    || Object.keys(changes.recall).length > 0
    || Object.keys(changes.dev_tick).length > 0
    || Object.keys(changes.heartbeat).length > 0
    || changes.mcp_servers !== undefined;
}

function validateHeartbeatFields() {
  const randomize = el("hbRandomize").checked;
  const numeric = [
    ["hbInterval", "Heartbeat interval", 1, 1440],
    ["hbQuietStart", "Quiet start", 0, 23],
    ["hbQuietEnd", "Quiet end", 0, 23],
  ];
  // Min/max interval are only used when randomization is on, so only require
  // and validate them in that case — otherwise they may legitimately be blank.
  if (randomize) {
    numeric.push(["hbMin", "Heartbeat min interval", 1, 1440]);
    numeric.push(["hbMax", "Heartbeat max interval", 1, 1440]);
  }
  for (const [id, label, min, max] of numeric) {
    const raw = el(id).value;
    if (raw === "") {
      return `${label} must be set.`;
    }
    const value = Number(raw);
    if (!Number.isInteger(value) || value < min || value > max) {
      return `${label} must be a whole number between ${min} and ${max}.`;
    }
  }
  if (randomize) {
    const hbMin = Number(el("hbMin").value);
    const hbMax = Number(el("hbMax").value);
    if (hbMin > hbMax) {
      return "Heartbeat min interval cannot be greater than max interval.";
    }
  }
  return "";
}

function validateProviderAndTuningFields() {
  const maxContext = el("maxContext").value;
  if (el("providerType").value !== "local" || maxContext !== "") {
    if (maxContext === "") return "API Context must be set.";
    const contextValue = Number(maxContext);
    if (!Number.isInteger(contextValue) || contextValue < 1024 || contextValue > 1048576) {
      return "API Context must be a whole number between 1024 and 1048576.";
    }
  }

  const numeric = [
    ["tuningMaxRounds", "Max Tool Rounds", 1, 32],
    ["tuningTailExchanges", "Recent Tail Exchanges", 1, 10],
  ];
  for (const [id, label, min, max] of numeric) {
    const raw = el(id).value;
    if (raw === "") return `${label} must be set.`;
    const value = Number(raw);
    if (!Number.isInteger(value) || value < min || value > max) {
      return `${label} must be a whole number between ${min} and ${max}.`;
    }
  }
  if (el("providerType").value === "local") {
    const serverNumeric = [
      ["lsPort", "Port", 1024, 65535],
      ["lsGpuLayers", "GPU Layers", -1, 512],
      ["lsMaxContext", "Context Size", 1024, 1048576],
      ["lsParallel", "Parallel Slots", 1, 8],
    ];
    for (const [id, label, min, max] of serverNumeric) {
      const raw = el(id).value;
      if (raw === "") return `${label} must be set.`;
      const value = Number(raw);
      if (!Number.isInteger(value) || value < min || value > max) {
        return `${label} must be a whole number between ${min} and ${max}.`;
      }
    }
  }
  return "";
}

function currentPersonaIsRunning() {
  return Boolean(state.current?.status?.running) && !state.current?.status?.stale;
}

function handleContinuityAction(action) {
  if (action === "view-lantern") {
    openLanternDialog();
    return;
  }
  if (action === "update-lantern") {
    openLanternDialog();
    return;
  }
  if (action === "browse-memories") {
    openMemoriesDialog();
    return;
  }
  if (action === "add-memory") {
    void openAddMemoryDialog();
    return;
  }
  if (action === "browse-journal") {
    openJournalDialog();
    return;
  }
  if (action === "browse-desk") {
    void openDeskDialog();
    return;
  }
  if (action === "core-self") {
    openCoreDialog("_self");
    return;
  }
  if (action === "core-user") {
    openCoreDialog("_user");
    return;
  }
  if (action === "core-relationship") {
    openCoreDialog("_relationship");
    return;
  }
  if (action === "import-content") {
    openImportDialog();
    return;
  }
  const messages = {
    "learn-more": "Continuity planning lives in designs/continuity_section.md.",
  };
  setNotice(messages[action] || "Continuity action coming soon.", "info", NOTICE_INFO_MS);
}

async function loadPersona(name) {
  setNotice("");
  setFooterNotice("");
  const data = await api().load_persona(name);
  state.current = data;
  renderHero(data);
  renderStatus(data.status || {});
  renderIdentity(data);
  renderProvider(data);
  renderLocalServer(data);
  renderHeartbeat(data.summary || {});
  renderSecrets(data.key_status || {});
  renderTuning(data.summary || {});
  renderRuntime(data.status || {}, data.summary || {});
  renderSkills(data.skills || []);
  renderChannels(data.channels || []);
  renderCoreAnchorIndicators(data.core_anchors || {});
  renderProcessButton(data);
  setEditableState(data);
  setBackupState();
  el("filePath").textContent = data.paths?.config
    ? `Editable safe fields: ${data.paths.config}`
    : "Safe edit mode";
  state.prefs.last_persona = name;
  await api().save_prefs(state.prefs);
  await loadLogs();

  if (name === "__base__") {
    setNotice("This is the base configuration every companion inherits — it can't be started or edited here. Use “+ New” to create a companion of your own.");
  }
}

async function loadLogs() {
  if (!state.current) return;
  el("logTail").textContent = await api().get_log_tail(state.current.name, 100);
}

function slugFromDisplayName(value) {
  return text(value)
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/[-_]{2,}/g, "-")
    .replace(/^[-_]+|[-_]+$/g, "")
    .slice(0, 64);
}

function openNewPersonaDialog() {
  el("newPersonaName").value = "";
  el("newPersonaSlug").value = "";
  el("newPersonaSlug").dataset.autoSlug = "";
  el("newPersonaUser").value = state.current?.identity?.user_name || state.current?.summary?.user_name || "";
  el("newPersonaImportEnabled").checked = false;
  el("newPersonaImportPath").value = "";
  el("newPersonaImportFields").classList.add("hidden");
  el("newPersonaError").classList.add("hidden");
  el("newPersonaError").textContent = "";
  el("newPersonaCreate").disabled = false;
  el("newPersonaDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  setTimeout(() => el("newPersonaName").focus(), 0);
}

function closeNewPersonaDialog() {
  el("newPersonaDialog").classList.add("hidden");
  document.body.classList.remove("modal-open");
}

function showNewPersonaError(message) {
  const box = el("newPersonaError");
  box.textContent = message;
  box.classList.remove("hidden");
}

function syncNewPersonaSlug() {
  const nameInput = el("newPersonaName");
  const slugInput = el("newPersonaSlug");
  const previousAuto = slugInput.dataset.autoSlug || "";
  const current = slugInput.value.trim();
  if (current && current !== previousAuto) return;
  const next = slugFromDisplayName(nameInput.value);
  slugInput.value = next;
  slugInput.dataset.autoSlug = next;
}

async function submitNewPersona() {
  const displayName = el("newPersonaName").value.trim();
  const slug = el("newPersonaSlug").value.trim().toLowerCase();
  const userName = el("newPersonaUser").value.trim();
  const importPath = el("newPersonaImportEnabled").checked ? el("newPersonaImportPath").value.trim() : "";
  if (!displayName || !slug || !userName) {
    showNewPersonaError("Display name, slug, and human name are required.");
    return;
  }
  if (el("newPersonaImportEnabled").checked && !importPath) {
    showNewPersonaError("Choose a conversation export or turn preview off.");
    return;
  }
  if (state.dirty || hasEditableChanges()) {
    const ok = await showConfirm(
      "Discard unsaved edits?",
      "Creating a persona will switch the page after it succeeds. Unsaved edits on the current persona will be discarded.",
      "Create persona",
      "secondary"
    );
    if (!ok) return;
  }

  const button = el("newPersonaCreate");
  button.disabled = true;
  showNewPersonaError("Creating persona...");
  const result = await api().create_persona({
    display_name: displayName,
    slug,
    user_name: userName,
  });
  if (!result.ok) {
    button.disabled = false;
    showNewPersonaError(result.error || "Could not create persona.");
    return;
  }

  closeNewPersonaDialog();
  state.personas = await api().list_personas();
  if (result.persona && !state.personas.some((p) => p.name === result.persona.name)) {
    state.personas.push(result.persona);
  }
  renderPersonaMenu();
  await loadPersona(result.name || slug);
  if (importPath) {
    openImportDialog(importPath);
    await previewImportPath(importPath);
    setNotice(`Created ${result.display_name || displayName}. Import preview is open; nothing has been written into conversation history.`, "warning", NOTICE_WARNING_MS);
  } else {
    setNotice(`Created ${result.display_name || displayName}. Review setup before starting.`, "warning", NOTICE_WARNING_MS);
  }
}

function openImportDialog(initialPath = "") {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  if (initialPath) {
    resetImportPreviewState();
    el("importPath").value = initialPath;
  }
  stopImportEnrichmentPolling();
  state.importEnrichment = { job: null, loading: true, error: "" };
  state.importNotesOverview = null;
  el("importDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  renderImportPreview();
  void refreshImportEnrichmentStatus();
  void refreshImportNotesLane();
  if (!initialPath && !state.importPreview.batch) {
    void resumeLatestStagedImport();
  } else {
    setTimeout(() => el("importPath").focus(), 0);
  }
}

function stopImportEnrichmentPolling() {
  if (importEnrichmentPollTimer !== null) {
    clearTimeout(importEnrichmentPollTimer);
    importEnrichmentPollTimer = null;
  }
}

function scheduleImportEnrichmentPoll() {
  stopImportEnrichmentPolling();
  const dialog = el("importDialog");
  const status = String(state.importEnrichment?.job?.status || "");
  if (!dialog || dialog.classList.contains("hidden") || !["queued", "running", "pausing"].includes(status)) return;
  importEnrichmentPollTimer = setTimeout(() => {
    importEnrichmentPollTimer = null;
    void refreshImportEnrichmentStatus(true);
  }, 5000);
}

async function refreshImportEnrichmentStatus(quiet = false) {
  const persona = state.current?.name;
  if (!persona || persona === "__base__") return;
  if (!quiet) state.importEnrichment.loading = true;
  state.importEnrichment.error = "";
  if (!quiet) renderImportEnrichmentStatus();
  const result = await api().get_import_enrichment_status(persona);
  state.importEnrichment.loading = false;
  if (!result?.ok) {
    state.importEnrichment.error = result?.error || "Could not load enrichment status.";
    renderImportEnrichmentStatus();
    scheduleImportEnrichmentPoll();
    return;
  }
  state.importEnrichment.job = result.job || null;
  renderImportEnrichmentStatus();
  scheduleImportEnrichmentPoll();
}

async function planImportEnrichment() {
  const persona = state.current?.name;
  if (!persona || persona === "__base__") return;
  state.importEnrichment.loading = true;
  state.importEnrichment.error = "";
  renderImportEnrichmentStatus();
  setImportNotice("Building a durable exchange-chunk plan. No model will run.");
  const result = await api().plan_import_enrichment(persona, "paused");
  state.importEnrichment.loading = false;
  if (!result?.ok) {
    state.importEnrichment.error = result?.error || "Could not plan background enrichment.";
    setImportNotice(state.importEnrichment.error);
    renderImportEnrichmentStatus();
    return;
  }
  state.importEnrichment.job = result.job || null;
  renderImportEnrichmentStatus();
  scheduleImportEnrichmentPoll();
  const job = state.importEnrichment.job || {};
  setImportNotice(
    `Enrichment plan saved: ${job.total_chunks || 0} chunks across ${job.total_sessions || 0} chats. `
    + "It is paused; no model, embedding, or live-session work ran."
  );
}

async function pauseImportEnrichment() {
  const persona = state.current?.name;
  const jobId = state.importEnrichment.job?.id;
  if (!persona || persona === "__base__" || !jobId) return;
  const result = await api().pause_import_enrichment(persona, jobId);
  if (!result?.ok) {
    setImportNotice(result?.error || "Could not pause enrichment.");
    return;
  }
  state.importEnrichment.job = result.job || null;
  renderImportEnrichmentStatus();
  scheduleImportEnrichmentPoll();
  setImportNotice(
    result.job?.status === "pausing"
      ? "Pause requested. The local worker will stop safely after its current chunk."
      : "Enrichment queue paused. Completed chunks will remain reusable."
  );
}

async function resumeImportEnrichment() {
  const persona = state.current?.name;
  const jobId = state.importEnrichment.job?.id;
  if (!persona || persona === "__base__" || !jobId) return;
  const result = await api().resume_import_enrichment(persona, jobId);
  if (!result?.ok) {
    setImportNotice(result?.error || "Could not queue enrichment.");
    return;
  }
  state.importEnrichment.job = result.job || null;
  renderImportEnrichmentStatus();
  scheduleImportEnrichmentPoll();
  setImportNotice(
    "Enrichment queued. While Pulse is running, it will process one local embedding chunk at a time after the companion has been idle for a few minutes."
  );
}

async function resumeLatestStagedImport() {
  const persona = state.current?.name;
  if (!persona || persona === "__base__") return;
  state.importPreview.checkingSavedImport = true;
  renderImportPreview();
  setImportNotice("Checking for a saved import review...");
  try {
    const listed = await api().list_import_batches(persona);
    if (!listed?.ok) {
      setImportNotice(listed?.error || "Could not check for saved import reviews. You can still choose an export file.");
      return;
    }
    if (!listed.batches?.length) {
      setImportNotice("No saved import review found. Choose an export file to begin.");
      return;
    }
    await resumeStagedImport(listed.batches[0].id);
  } finally {
    state.importPreview.checkingSavedImport = false;
    renderImportPreview();
    if (!state.importPreview.batch) {
      setTimeout(() => el("importPath").focus(), 0);
    }
  }
}

async function resumeStagedImport(batchId) {
  const persona = state.current?.name;
  if (!persona || persona === "__base__" || !batchId) return;
  const result = await api().resume_import_batch(persona, batchId);
  if (!result?.ok) {
    if (result?.error) setImportNotice(result.error);
    return;
  }
  const conversations = result.batch?.conversations || [];
  state.importPreview = {
    previewId: result.preview_id || "",
    path: result.path || "",
    batch: result.batch || null,
    selectedId: conversations[0]?.id || "",
    choices: result.choices || {},
    continuationId: result.continuation_id || "",
    exchangeChoices: {},
    issueCursors: {},
    pendingIssueId: "",
    detail: null,
    staged: true,
    batchId: result.preview_id || "",
    stagedAt: result.staged_at || "",
    archiveConfirm: null,
    continuationPreflight: null,
    archiveStatus: {},
    checkingSavedImport: state.importPreview.checkingSavedImport,
  };
  el("importPath").value = state.importPreview.path;
  await refreshImportArchiveStatus();
  renderImportPreview();
  setImportNotice("Saved review loaded. Keep/exclude choices save automatically.");
  if (state.importPreview.selectedId) {
    await selectImportConversation(state.importPreview.selectedId);
  }
}

function closeImportDialog() {
  stopImportEnrichmentPolling();
  setImportDialogExpanded(false);
  el("importDialog").classList.add("hidden");
  document.body.classList.remove("modal-open");
}

function setImportDialogExpanded(expanded) {
  const card = el("importPreviewCard");
  const button = el("importMaximizeBtn");
  if (!card || !button) return;
  card.classList.toggle("expanded", Boolean(expanded));
  button.classList.toggle("restore", Boolean(expanded));
  button.setAttribute("aria-pressed", expanded ? "true" : "false");
  button.title = expanded ? "Restore compact import preview" : "Expand import preview";
  button.setAttribute("aria-label", expanded ? "Restore compact import preview" : "Expand import preview");
}

function toggleImportDialogExpanded() {
  const card = el("importPreviewCard");
  setImportDialogExpanded(!card?.classList.contains("expanded"));
}

function resetImportPreviewState() {
  state.importPreview = {
    previewId: "",
    path: "",
    batch: null,
    selectedId: "",
    choices: {},
    continuationId: "",
    exchangeChoices: {},
    issueCursors: {},
    pendingIssueId: "",
    detail: null,
    staged: false,
    batchId: "",
    stagedAt: "",
    archiveConfirm: null,
    continuationPreflight: null,
    archiveStatus: {},
    checkingSavedImport: false,
  };
}

function setImportNotice(message) {
  el("importNotice").textContent = message || "Choose a Claude, ChatGPT, Grok, OpenRouter, or Markdown export. Preview is read-only.";
}

async function previewImportPath(path = "") {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  const importPath = (path || el("importPath").value || "").trim();
  if (!importPath) {
    setImportNotice("Choose an export file first.");
    return;
  }
  el("importPath").value = importPath;
  el("importPreviewBtn").disabled = true;
  setImportNotice("Reading export preview...");
  const result = await api().preview_conversation_import(importPath);
  el("importPreviewBtn").disabled = false;
  if (!result.ok) {
    resetImportPreviewState();
    renderImportPreview();
    setImportNotice(result.error || "Could not preview this export.");
    return;
  }
  const conversations = result.batch?.conversations || [];
  state.importPreview = {
    previewId: result.preview_id || "",
    path: result.path || importPath,
    batch: result.batch || null,
    selectedId: conversations[0]?.id || "",
    choices: {},
    continuationId: "",
    exchangeChoices: {},
    issueCursors: {},
    pendingIssueId: "",
    detail: null,
    staged: false,
    batchId: "",
    stagedAt: "",
    archiveConfirm: null,
    continuationPreflight: null,
    archiveStatus: {},
    checkingSavedImport: false,
  };
  el("importPath").value = state.importPreview.path;
  renderImportPreview();
  el("importConversations").scrollTop = 0;
  el("importDetail").scrollTop = 0;
  const skippedCount = Number(state.importPreview.batch?.skipped_message_count || 0);
  const batchWarnings = state.importPreview.batch?.warnings || [];
  setImportNotice(batchWarnings.length
    ? `Preview loaded with a source warning: ${batchWarnings.join(" ")}`
    : skippedCount
      ? "Preview loaded. Red conversations contain empty or skipped messages you can review in the transcript."
      : "Preview loaded. Save this review if you want to return to it later.");
  if (state.importPreview.selectedId) {
    await selectImportConversation(state.importPreview.selectedId);
  }
}

function importCurationPayload() {
  const preview = state.importPreview;
  const excludedMessages = {};
  Object.entries(preview.exchangeChoices || {}).forEach(([conversationId, exchanges]) => {
    const positions = [];
    Object.values(exchanges || {}).forEach((entry) => {
      if (entry?.choice !== "exclude") return;
      for (let position = entry.start; position <= entry.end; position += 1) {
        positions.push(position);
      }
    });
    excludedMessages[conversationId] = positions;
  });
  return {
    choices: preview.choices || {},
    continuation_id: preview.continuationId || "",
    excluded_messages: excludedMessages,
  };
}

async function stageCurrentImport() {
  const persona = state.current?.name;
  const preview = state.importPreview;
  if (!persona || persona === "__base__" || !preview.previewId || !preview.batch) return;
  el("importStageBtn").disabled = true;
  setImportNotice("Saving this review to the companion database...");
  const result = await api().stage_import(persona, preview.previewId, importCurationPayload());
  if (!result?.ok) {
    updateImportStagedControls();
    setImportNotice(result?.error || "Could not save this review.");
    return;
  }
  preview.staged = true;
  preview.batchId = result.batch_id || preview.previewId;
  preview.stagedAt = new Date().toISOString();
  preview.archiveConfirm = null;
  preview.continuationPreflight = null;
  preview.archiveStatus = {};
  await refreshImportArchiveStatus();
  updateImportStagedControls();
  setImportNotice(
    `Saved ${result.staged_conversations} conversation${result.staged_conversations === 1 ? "" : "s"} `
    + `(${result.staged_messages} messages) for continued review. `
    + "Choices save automatically now. Nothing is live conversation context."
  );
}

async function deleteStagedImport() {
  const persona = state.current?.name;
  const preview = state.importPreview;
  if (!persona || persona === "__base__" || !preview.staged || !preview.batchId) return;
  const confirmed = await showConfirm(
    "Delete saved review?",
    "This removes the saved review copy. Your export file is not touched — you can save it again later. Chats already added to history are not removed.",
    "Delete review",
    "danger"
  );
  if (!confirmed) return;
  const result = await api().delete_import_batch(persona, preview.batchId);
  if (!result?.ok) {
    setImportNotice(result?.error || "Could not delete the saved review.");
    return;
  }
  preview.staged = false;
  preview.batchId = "";
  preview.stagedAt = "";
  preview.archiveConfirm = null;
  preview.continuationPreflight = null;
  preview.archiveStatus = {};
  updateImportStagedControls();
  renderImportArchiveConfirmation();
  setImportNotice("Saved review removed. The loaded preview is temporary again.");
}

function persistImportCuration() {
  invalidateImportArchiveConfirmation();
  void saveImportCurationNow();
}

async function saveImportCurationNow() {
  const persona = state.current?.name;
  const preview = state.importPreview;
  if (!persona || persona === "__base__" || !preview.staged || !preview.batchId) {
    return { ok: false, error: "Save this review before adding chats to history." };
  }
  const result = await api().update_import_curation(
    persona,
    preview.batchId,
    importCurationPayload()
  );
  if (result && !result.ok && result.error) setImportNotice(result.error);
  return result;
}

async function refreshImportArchiveStatus() {
  const persona = state.current?.name;
  const preview = state.importPreview;
  if (!persona || persona === "__base__" || !preview.staged || !preview.batchId) {
    preview.archiveStatus = {};
    return;
  }
  const result = await api().get_import_archive_status(persona, preview.batchId);
  if (!result?.ok) {
    preview.archiveStatus = {};
    if (result?.error) setImportNotice(result.error);
    return;
  }
  preview.archiveStatus = result.conversations || {};
  let repairedArchivedChoice = false;
  Object.entries(preview.archiveStatus).forEach(([conversationId, item]) => {
    if (!item?.archived || preview.choices?.[conversationId] !== "exclude") return;
    preview.choices[conversationId] = "keep";
    repairedArchivedChoice = true;
  });
  if (repairedArchivedChoice) {
    const repaired = await api().update_import_curation(
      persona,
      preview.batchId,
      importCurationPayload()
    );
    if (!repaired?.ok && repaired?.error) setImportNotice(repaired.error);
  }
}

function invalidateImportArchiveConfirmation() {
  const preview = state.importPreview;
  if (!preview.archiveConfirm && !preview.continuationPreflight) return;
  preview.archiveConfirm = null;
  preview.continuationPreflight = null;
  renderImportArchiveConfirmation();
  updateImportStagedControls();
}

async function prepareOrArchiveImport() {
  const persona = state.current?.name;
  const preview = state.importPreview;
  if (!persona || persona === "__base__" || !preview.staged || !preview.batchId) return;
  el("importArchiveBtn").disabled = true;

  if (!preview.archiveConfirm) {
    preview.continuationPreflight = null;
    setImportNotice("Checking the saved review before adding chats to history...");
    const saved = await saveImportCurationNow();
    if (!saved?.ok) {
      updateImportStagedControls();
      return;
    }
    const result = await api().prepare_import_archive(persona, preview.batchId);
    if (!result?.ok) {
      setImportNotice(result?.error || "Could not prepare the history-change summary.");
      updateImportStagedControls();
      return;
    }
    preview.archiveConfirm = {
      summary: result.summary || {},
      legacyMigration: result.legacy_migration || { pending: false },
    };
    renderImportArchiveConfirmation();
    updateImportStagedControls();
    const hasArchiveWork = Boolean(result.summary?.can_archive)
      || Boolean(result.legacy_migration?.pending);
    const excludedCount = Number(result.summary?.excluded_conversations || 0);
    setImportNotice(
      hasArchiveWork
        ? "Review the history changes below. Nothing has been added yet."
        : (excludedCount
          ? "Review saved. Excluded chats are outside searchable history, and there are no kept chats waiting to be added."
          : "History already matches this saved review. No confirmation is needed.")
    );
    return;
  }

  setImportNotice("Adding kept, sanitized chats to searchable history...");
  const previouslyArchived = new Set(
    Object.entries(preview.archiveStatus || {})
      .filter(([, item]) => item.archived)
      .map(([conversationId]) => conversationId)
  );
  const result = await api().archive_import_batch(persona, preview.batchId);
  if (!result?.ok) {
    setImportNotice(result?.error || "Could not add these chats to history.");
    updateImportStagedControls();
    return;
  }
  preview.archiveConfirm = null;
  preview.continuationPreflight = null;
  await refreshImportArchiveStatus();
  await refreshImportEnrichmentStatus();
  const newlyArchived = Object.entries(preview.archiveStatus || {})
    .filter(([conversationId, item]) => item.archived && !previouslyArchived.has(conversationId))
    .map(([conversationId]) => conversationId);
  renderImportArchiveConfirmation();
  renderImportConversationList();
  updateImportStagedControls();
  requestAnimationFrame(() => {
    newlyArchived.forEach((conversationId) => {
      const safeId = typeof CSS !== "undefined" && CSS.escape
        ? CSS.escape(conversationId)
        : String(conversationId).replace(/"/g, '\\"');
      const card = el("importConversations")?.querySelector(`[data-conversation-id="${safeId}"]`);
      if (!card) return;
      card.classList.add("pulse-highlight");
      setTimeout(() => card.classList.remove("pulse-highlight"), 1600);
    });
  });
  const added = Number(result.summary?.added_conversations || 0);
  const messages = Number(result.summary?.added_messages || 0);
  const migrated = result.legacy_migration?.migrated
    ? Number(result.legacy_migration?.session_count || 0)
    : 0;
  const migrationWarning = result.legacy_migration?.error
    ? " The older standalone legacy.db could not be migrated; this saved review was still added safely."
    : "";
  setImportNotice(
    added
      ? `Added ${added} conversation${added === 1 ? "" : "s"} (${messages} messages) to searchable history.${migrated ? ` Migrated ${migrated} older legacy.db chat${migrated === 1 ? "" : "s"} too.` : ""}${migrationWarning} Nothing was added to live conversation context.`
      : (migrated
        ? `Migrated ${migrated} older legacy.db chat${migrated === 1 ? "" : "s"} into this persona database. Nothing was added to live conversation context.`
        : `No new conversations were added. Kept chats may already be archived or empty after sanitation.${migrationWarning}`)
  );
}

async function prepareImportContinuation() {
  const persona = state.current?.name;
  const preview = state.importPreview;
  if (!persona || persona === "__base__" || !preview.staged || !preview.batchId) return;
  const continuationId = preview.continuationId || "";
  const archiveStatus = preview.archiveStatus?.[continuationId];
  if (!continuationId) {
    setImportNotice("Choose Continue on one conversation first.");
    return;
  }
  if (!archiveStatus?.archived) {
    setImportNotice("Add the selected conversation to searchable history before reviewing continuation.");
    return;
  }
  if (archiveStatus.live_session_id) {
    setImportNotice("This chat in history is already linked to a live continuation.");
    return;
  }

  el("importContinueBtn").disabled = true;
  setImportNotice("Building a read-only continuation review...");
  const saved = await saveImportCurationNow();
  if (!saved?.ok) {
    updateImportStagedControls();
    return;
  }
  const result = await api().prepare_import_continuation(persona, preview.batchId);
  if (!result?.ok) {
    setImportNotice(result?.error || "Could not prepare the continuation review.");
    updateImportStagedControls();
    return;
  }
  preview.archiveConfirm = null;
  preview.continuationPreflight = result.preflight || {};
  renderImportArchiveConfirmation();
  updateImportStagedControls();
  setImportNotice(
    "Continuation review ready. No backup, summary, session closure, or live messages were created."
  );
}

async function removeImportConversationFromArchive(conversationId) {
  const persona = state.current?.name;
  const preview = state.importPreview;
  const status = preview.archiveStatus?.[conversationId];
  if (!persona || persona === "__base__" || !preview.staged || !preview.batchId || !status?.archived) return;
  const conversation = importConversationById(conversationId);
  if (status.live_session_id) {
    setImportNotice("This chat has already been continued into a live session and cannot be removed from history here.");
    return;
  }
  const confirmed = await showConfirm(
    "Remove selected chat from history?",
    `${escapeHtml(conversation?.title || status.title || "Selected conversation")} will stop appearing in history search. Its saved review copy and your export file stay intact, so you can correct the choices and add it again.`,
    "Remove from history",
    "danger"
  );
  if (!confirmed) return;
  const result = await api().remove_import_archive_conversation(
    persona,
    preview.batchId,
    conversationId
  );
  if (!result?.ok) {
    setImportNotice(result?.error || "Could not remove this conversation from history.");
    await refreshImportArchiveStatus();
    updateImportStagedControls();
    renderImportConversationList();
    return;
  }
  preview.archiveConfirm = null;
  preview.continuationPreflight = null;
  await refreshImportArchiveStatus();
  await refreshImportEnrichmentStatus();
  renderImportArchiveConfirmation();
  renderImportConversationList();
  updateImportStagedControls();
  setImportNotice(
    `Removed ${result.title || "the selected conversation"} (${result.removed_messages || 0} messages) from searchable history. Its saved review copy is unchanged.`
  );
}

function cancelImportArchiveConfirmation() {
  state.importPreview.archiveConfirm = null;
  state.importPreview.continuationPreflight = null;
  renderImportArchiveConfirmation();
  updateImportStagedControls();
  setImportNotice("Review closed. Your saved review and searchable history are unchanged.");
}

function renderImportArchiveConfirmation() {
  const box = el("importArchiveConfirm");
  if (!box) return;
  const continuationPreflight = state.importPreview.continuationPreflight;
  if (continuationPreflight) {
    renderImportContinuationPreflight(box, continuationPreflight);
    return;
  }
  const payload = state.importPreview.archiveConfirm;
  if (!payload) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  const summary = payload.summary || {};
  const migration = payload.legacyMigration || {};
  const hasArchiveWork = Boolean(summary.can_archive) || Boolean(migration.pending);
  const excludedCount = Number(summary.excluded_conversations || 0);
  const confirmationTitle = hasArchiveWork
    ? "Ready to add kept chats"
    : (excludedCount
      ? "Review saved — no history changes pending"
      : (Number(summary.already_archived_conversations || 0)
      ? "Searchable history already up to date"
      : "No kept chats to add"));
  const continuation = summary.continuation;
  const continuationText = continuation
    ? `${continuation.title || "Selected continuation"} (${continuation.message_count || 0} messages) remains selected for continuation review; no live chat will be created now.`
    : "No continuation chat is selected. Searchable history without continuation is a complete valid outcome.";
  const migrationText = migration.pending
    ? `<span><strong>${escapeHtml(migration.session_count || 0)}</strong> old legacy.db chats will migrate into this persona database</span>`
    : (migration.migrated
      ? `<span><strong>${escapeHtml(migration.session_count || 0)}</strong> old legacy.db chats migrated</span>`
      : (migration.error
        ? `<span class="import-summary-warning">Old legacy.db migration needs attention</span>`
        : ""));
  box.classList.remove("hidden");
  box.innerHTML = `
    <strong>${confirmationTitle}</strong>
    <div class="import-summary">
      <span><strong>${escapeHtml(summary.conversations_to_add || 0)}</strong> conversations to add</span>
      <span><strong>${escapeHtml(summary.messages_to_add || 0)}</strong> messages to add</span>
      <span><strong>${escapeHtml(summary.excluded_conversations || 0)}</strong> conversations excluded</span>
      <span><strong>${escapeHtml(summary.excluded_messages || 0)}</strong> messages excluded</span>
      ${Number(summary.omitted_messages || 0) ? `<span class="import-summary-warning"><strong>${escapeHtml(summary.omitted_messages)}</strong> empty/internal omitted</span>` : ""}
      ${Number(summary.already_archived_conversations || 0) ? `<span><strong>${escapeHtml(summary.already_archived_conversations)}</strong> already in history</span>` : ""}
      ${migrationText}
    </div>
    <span>${escapeHtml(
      hasArchiveWork
        ? continuationText
        : (excludedCount
          ? "Excluded conversations remain in the saved review and are not in searchable history. No confirmation is needed."
          : "No history changes are needed. Return to review to change any chats not yet added.")
    )}</span>`;
}

function renderImportContinuationPreflight(box, preflight) {
  const archive = preflight.archive || {};
  const current = preflight.current_session || {};
  const landing = preflight.landing || {};
  const bridge = preflight.bridge_preparation || {};
  const safety = preflight.safety || {};
  const freshness = preflight.freshness || {};
  const dateStart = formatImportDate(archive.first_message_at || archive.created_at);
  const dateEnd = formatImportDate(archive.last_message_at || archive.updated_at);
  const dateRange = dateStart && dateEnd && dateStart !== dateEnd
    ? `${dateStart} - ${dateEnd}`
    : (dateStart || dateEnd || "Date unknown");
  const source = humanizeMemoryBadge(archive.source || "unknown");
  const currentText = current.exists
    ? (Number(current.message_count || 0)
      ? `On apply: summarize and close the current chat (${current.message_count} messages) only after continuation preparation succeeds.`
      : "On apply: close the empty current chat without creating an empty summary.")
    : "On apply: start a new landing chat because no current chat exists.";
  const landingText = landing.requires_bridge_summary
    ? `This chat is too long to carry over directly. Pulse must summarize source-linked sections, combine them into a dated continuity brief, then pair it with ${landing.seed_message_count || 0} recent messages (${landing.seed_exchange_count || 0} exchanges, about ${landing.seed_estimated_tokens || 0} tokens).`
    : `No bridge preparation needed. The full sanitized conversation fits the landing budget (${landing.seed_message_count || 0} messages, about ${landing.seed_estimated_tokens || 0} tokens).`;
  const bridgeStatus = landing.requires_bridge_summary
    ? `<span class="import-summary-warning"><strong>Preparation required.</strong> Existing summaries can be reused only after Pulse verifies that they cover the whole older span and still match the current summarization method. Continuation cannot begin before this finishes.</span>`
    : "";
  const runningText = preflight.persona_running
    ? "The companion is running now and must be stopped before any future apply step."
    : "The companion is stopped; a future apply step would still create a fresh database backup first.";
  const budgetWarning = landing.seed_within_budget === false
    ? `<span class="import-summary-warning">Even the newest complete exchange exceeds the configured landing budget. A future apply step must trim it safely before writing anything.</span>`
    : "";

  box.classList.remove("hidden");
  box.innerHTML = `
    <strong>Continuation review - no changes made</strong>
    <div class="import-summary">
      <span><strong>${escapeHtml(source)}</strong> source</span>
      <span><strong>${escapeHtml(archive.message_count || 0)}</strong> history messages</span>
      <span><strong>${escapeHtml(archive.estimated_tokens || 0)}</strong> estimated tokens</span>
      <span title="Existing summaries are informational; they do not prove complete bridge coverage."><strong>${escapeHtml(bridge.existing_archive_summary_rows ?? archive.summary_count ?? 0)}</strong> existing summaries</span>
    </div>
    <span><strong>${escapeHtml(archive.title || "Selected continuation")}</strong> / ${escapeHtml(dateRange)}</span>
    <span>${escapeHtml(freshness.label || "Historical imported material")}: ${escapeHtml(freshness.note || "")}</span>
    <span>${escapeHtml(currentText)}</span>
    <span>${escapeHtml(landingText)}</span>
    ${bridgeStatus}
    <span>${escapeHtml(runningText)}</span>
    <span>Safety plan: back up ${escapeHtml(safety.database_file || "the persona database")}, keep searchable history intact, and guard repeat continuation with its live-session link.</span>
    ${budgetWarning}
    <span class="import-summary-warning">Review only: continuation cannot be applied yet.</span>`;
}

function updateImportStagedControls() {
  const preview = state.importPreview;
  const badge = el("importStagedBadge");
  const stageBtn = el("importStageBtn");
  const archiveBtn = el("importArchiveBtn");
  const continueBtn = el("importContinueBtn");
  const archiveCancelBtn = el("importArchiveCancelBtn");
  const deleteBtn = el("importDeleteStagedBtn");
  if (!badge || !stageBtn || !archiveBtn || !continueBtn || !archiveCancelBtn || !deleteBtn) return;
  const hasBatch = Boolean(preview.batch);
  badge.textContent = preview.staged ? "Saved review" : "Preview only";
  badge.classList.toggle("staged", Boolean(preview.staged));
  badge.classList.toggle("preview", !preview.staged);
  stageBtn.disabled = !hasBatch || preview.staged;
  stageBtn.title = preview.staged
    ? "Review saved — keep/exclude choices save automatically."
    : "Save this review and its keep/exclude choices so you can return later. Nothing becomes live conversation context.";
  const archiveConfirmationHasWork = !preview.archiveConfirm
    || Boolean(preview.archiveConfirm.summary?.can_archive)
    || Boolean(preview.archiveConfirm.legacyMigration?.pending);
  archiveBtn.disabled = !preview.staged
    || !archiveConfirmationHasWork;
  archiveBtn.textContent = preview.archiveConfirm
    ? (archiveConfirmationHasWork ? "Confirm add to history" : "History matches review")
    : "Add kept chats to history";
  archiveBtn.title = preview.archiveConfirm
    ? "Copy the reviewed, sanitized chats into searchable history."
    : "Review a computed summary before adding kept chats to searchable history.";
  const continuationStatus = preview.archiveStatus?.[preview.continuationId || ""];
  const continuationReady = Boolean(
    preview.staged
    && preview.continuationId
    && continuationStatus?.archived
    && !continuationStatus?.live_session_id
  );
  continueBtn.disabled = !continuationReady;
  continueBtn.textContent = preview.continuationPreflight
    ? "Refresh continuation review"
    : "Review continuation";
  continueBtn.title = !preview.continuationId
    ? "Choose Continue on one conversation first."
    : (!continuationStatus?.archived
      ? "Add the selected conversation to searchable history first."
      : (continuationStatus?.live_session_id
        ? "This chat in history is already linked to a live continuation."
        : "Review source, dates, current-session handling, landing shape, and safety without changing live data."));
  archiveCancelBtn.classList.toggle(
    "hidden",
    !preview.archiveConfirm && !preview.continuationPreflight
  );
  deleteBtn.disabled = !preview.staged;
}

function renderImportEnrichmentStatus() {
  const enrichment = state.importEnrichment || {};
  const job = enrichment.job;
  const progressText = el("importProgressText");
  const progressFill = el("importProgressFill");
  const detail = el("importEnrichmentDetail");
  const planBtn = el("importEnrichmentPlanBtn");
  const pauseBtn = el("importEnrichmentPauseBtn");
  const resumeBtn = el("importEnrichmentResumeBtn");
  if (!progressText || !progressFill || !detail || !planBtn || !pauseBtn || !resumeBtn) return;

  // Box personas: the local Tier 1 routes refuse the PC backup copy, but the
  // archive notes overview already brings Tier 1 progress live from the box.
  // Show that read-only; the box plans and runs it on its own.
  const boxOverview = state.importNotesOverview;
  if (boxOverview?.remote) {
    const tier1 = boxOverview.tier1;
    const live = boxOverview.source === "remote-live";
    pauseBtn.classList.add("hidden");
    resumeBtn.classList.add("hidden");
    planBtn.disabled = true;
    planBtn.textContent = "Runs on the box";
    planBtn.title = "This companion lives on the box, which prepares semantic search there.";
    if (!tier1) {
      progressText.textContent = "Not planned";
      progressFill.style.width = "0%";
      detail.textContent = "This companion lives on the box. Semantic search is prepared there once chats are added to history.";
      return;
    }
    const labels = { paused: "Paused", queued: "Queued", running: "Running", pausing: "Pausing", completed: "Complete", failed: "Needs attention" };
    progressText.textContent = `${labels[tier1.status] || tier1.status} / ${Number(tier1.completed_chunks || 0).toLocaleString()} of ${Number(tier1.total_chunks || 0).toLocaleString()}`;
    progressFill.style.width = `${Math.max(0, Math.min(100, Number(tier1.progress_percent || 0)))}%`;
    detail.textContent = (live ? "Live from the box (read-only here). " : "From the PC backup copy; the box didn't answer. ")
      + `${Number(tier1.completed_chunks || 0).toLocaleString()} of ${Number(tier1.total_chunks || 0).toLocaleString()} passages prepared`
      + (Number(tier1.failed_chunks) ? `, ${Number(tier1.failed_chunks).toLocaleString()} failed.` : ".");
    return;
  }

  pauseBtn.classList.add("hidden");
  resumeBtn.classList.add("hidden");
  planBtn.disabled = Boolean(enrichment.loading);
  if (enrichment.loading) {
    progressText.textContent = "Checking";
    progressFill.style.width = "0%";
    detail.textContent = "Reading the durable enrichment plan...";
    return;
  }
  if (enrichment.error) {
    progressText.textContent = "Needs attention";
    progressFill.style.width = "0%";
    detail.textContent = enrichment.error;
    planBtn.textContent = "Try planning again";
    return;
  }
  if (!job) {
    progressText.textContent = "Not scheduled";
    progressFill.style.width = "0%";
    detail.textContent = "Plan local, exchange-safe chunks now. Planning alone runs no model; queued work is processed privately while Pulse is running and idle.";
    planBtn.textContent = "Plan safely";
    planBtn.title = "Save a deterministic chunk plan in the companion database without running models.";
    return;
  }

  const status = String(job.status || "paused");
  const statusLabels = {
    paused: "Paused",
    queued: "Queued",
    running: "Running",
    pausing: "Pausing",
    completed: "Complete",
    failed: "Needs attention",
  };
  const completed = Number(job.completed_chunks || 0);
  const total = Number(job.total_chunks || 0);
  progressText.textContent = job.archive_changed
    ? "Plan outdated"
    : `${statusLabels[status] || status} / ${completed} of ${total}`;
  progressFill.style.width = `${Math.max(0, Math.min(100, Number(job.progress_percent || 0)))}%`;
  const recoveryText = Number(job.recovery_count || 0)
    ? ` Recovered safely after ${job.recovery_count} interrupted worker${Number(job.recovery_count) === 1 ? "" : "s"}.`
    : "";
  const workerText = job.worker_available
    ? "While Pulse is running and idle, the local worker processes one durable chunk at a time."
    : "The processing worker comes next; this checkpoint cannot run models yet.";
  const changedText = job.archive_changed
    ? " Searchable history changed; refresh the plan before queueing it."
    : "";
  detail.textContent = `${Number(job.total_sessions || 0).toLocaleString()} chats / `
    + `${total.toLocaleString()} chunks / about ${Number(job.estimated_tokens || 0).toLocaleString()} tokens. `
    + `${workerText}${recoveryText}${changedText}`;

  planBtn.textContent = "Refresh plan";
  planBtn.title = "Re-scan searchable history and reuse the same plan when nothing changed.";
  planBtn.disabled = ["running", "pausing"].includes(status);
  if (["queued", "running"].includes(status)) {
    pauseBtn.classList.remove("hidden");
  }
  if (["paused", "failed"].includes(status) && !job.archive_changed) {
    resumeBtn.classList.remove("hidden");
  }
}

// ── Archive Enrichment window (Tier 2 archive notes) ─────────────────────
// designs/conversation_import_continuity.md, "Enrichment settings window".
// The compact "Archive notes" lane in Import Preview opens it. Edit-by-
// default, dirty-aware Close, Save keeps it open, notice pill present from
// open, and every section stays rendered (inactive fields dim, never vanish).

const ENRICHMENT_PILOT_CONVERSATIONS = 5;
const ENRICHMENT_PROVIDER_LABELS = {
  openrouter: "OpenRouter",
  openai: "OpenAI",
  anthropic: "Anthropic",
  custom: "a custom server",
};

let enrichmentBackdropPointerDown = false;

function enrFmtInt(value) {
  return Number(value || 0).toLocaleString();
}

function enrFmtTokens(value) {
  const n = Number(value || 0);
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n >= 10_000_000 ? 0 : 1)}M`;
  if (n >= 10_000) return `${Math.round(n / 1000)}k`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(Math.round(n));
}

function enrFmtUsd(value) {
  const n = Number(value || 0);
  if (n === 0) return "$0";
  if (n < 0.01) return "<$0.01";
  return `$${n.toFixed(n < 10 ? 2 : 0)}`;
}

function enrFmtRange(low, high, fmt) {
  const a = fmt(low);
  const b = fmt(high);
  return a === b ? a : `${a}–${b}`;
}

function enrFmtMonth(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString(undefined, { month: "short", year: "numeric" });
}

function enrFmtAgo(iso) {
  if (!iso) return "-";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "-";
  const minutes = Math.round((Date.now() - date.getTime()) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 48) return `${hours} h ago`;
  return date.toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function enrOrigin(url) {
  try {
    const parsed = new URL(String(url || "").trim());
    if (!["http:", "https:"].includes(parsed.protocol)) return "";
    return `${parsed.protocol}//${parsed.host}`.toLowerCase();
  } catch (_) {
    return "";
  }
}

// One status vocabulary for the compact lane and the window.
function enrichmentLaneLabel(tier2, mode) {
  const status = String(tier2?.status || "");
  const done = Number(tier2?.completed_chunks || 0) + Number(tier2?.completed_rollups || 0);
  const total = Number(tier2?.total_chunks || 0) + Number(tier2?.total_rollups || 0);
  const labels = {
    off: "Off",
    no_archive: "No history yet",
    needs_setup: "Needs setup",
    waiting: "Waiting",
    summarizer_unavailable: mode === "local" ? "Waiting for local model" : "Waiting for provider",
    summarizer_rejected: "Provider refused",
    running: total ? `${enrFmtInt(done)} / ${enrFmtInt(total)} notes` : "Starting",
    paused: "Paused",
    token_cap: "Paused · allowance reached",
    overbilled: "Stopped · check billing",
    outdated: "Outdated",
    complete: "Complete",
    complete_with_errors: "Complete with errors",
  };
  return labels[status] || (status ? status.replace(/_/g, " ") : "Checking");
}

function enrichmentLanePercent(tier2) {
  if (!tier2 || ["off", "no_archive", "needs_setup"].includes(tier2.status)) return 0;
  if (!tier2.matches_settings) return 0;
  return Math.max(0, Math.min(100, Number(tier2.progress_percent || 0)));
}

// ── Compact lane in Import Preview ──────────────────────────────────────

async function refreshImportNotesLane() {
  const text = el("importNotesText");
  if (!text || !state.current || state.current.name === "__base__") return;
  const persona = state.current.name;
  const result = await api().get_archive_enrichment_overview(persona);
  if (state.current?.name !== persona) return;
  renderImportNotesLane(result?.ok ? result.overview : null, result?.error || "");
}

function renderImportNotesLane(overview, error = "") {
  const text = el("importNotesText");
  const fill = el("importNotesFill");
  const model = el("importNotesModel");
  if (!text || !fill || !model) return;
  if (!overview) {
    text.textContent = "Needs attention";
    fill.style.width = "0%";
    model.textContent = "";
    text.title = error || "Could not read archive notes status.";
    return;
  }
  const tier2 = overview.tier2 || {};
  const settings = overview.settings || {};
  text.textContent = enrichmentLaneLabel(tier2, settings.mode);
  text.title = tier2.detail || "";
  fill.style.width = `${enrichmentLanePercent(tier2)}%`;
  model.textContent = settings.mode === "off" ? "" : (settings.model || "");
  model.title = model.textContent ? `Notes are signed by ${model.textContent}` : "";
  // The same overview carries live Tier 1 progress for box personas.
  state.importNotesOverview = overview;
  if (overview.remote) renderImportEnrichmentStatus();
}

// ── The window ───────────────────────────────────────────────────────────

function enrichmentForm() {
  const mode = document.querySelector('input[name="enrMode"]:checked')?.value || "off";
  const allowance = document.querySelector('input[name="enrAllowance"]:checked')?.value || "pilot";
  return {
    mode,
    model: el("enrModel").value.trim(),
    localEndpoint: el("enrLocalEndpoint").value.trim(),
    provider: el("enrProvider").value,
    customEndpoint: el("enrCustomEndpoint").value.trim(),
    keyEnv: el("enrKeyEnv").value.trim(),
    consent: el("enrConsent").checked,
    allowance,
    customCap: el("enrCustomCap").value.trim(),
  };
}

function enrichmentFormFromSettings(settings) {
  const mode = ["off", "local", "api"].includes(settings?.mode) ? settings.mode : "off";
  const provider = ["openrouter", "openai", "anthropic", "custom"].includes(settings?.provider)
    ? settings.provider : "openrouter";
  const cap = Number(settings?.token_cap || 0);
  return {
    mode,
    model: settings?.model || "",
    localEndpoint: mode === "local" ? (settings?.endpoint || "") : "",
    provider,
    customEndpoint: provider === "custom" ? (settings?.endpoint || "") : "",
    keyEnv: provider === "custom" ? (settings?.api_key_env || "") : "",
    consent: Boolean(settings?.consent) && settings.consent === settings.required_consent,
    allowance: cap > 0 ? "custom" : "pilot",
    customCap: cap > 0 ? String(cap) : "",
  };
}

function applyEnrichmentForm(form) {
  document.querySelectorAll('input[name="enrMode"]').forEach((node) => {
    node.checked = node.value === form.mode;
  });
  document.querySelectorAll('input[name="enrAllowance"]').forEach((node) => {
    node.checked = node.value === form.allowance;
  });
  el("enrModel").value = form.model;
  el("enrLocalEndpoint").value = form.localEndpoint;
  el("enrProvider").value = form.provider;
  el("enrCustomEndpoint").value = form.customEndpoint;
  el("enrKeyEnv").value = form.keyEnv;
  el("enrConsent").checked = form.consent;
  el("enrCustomCap").value = form.customCap;
}

function enrichmentIsDirty() {
  const baseline = state.enrichment?.baseline;
  if (!baseline || el("enrichmentDialog").classList.contains("hidden")) return false;
  const form = enrichmentForm();
  const keys = ["mode", "model"];
  if (form.mode === "local" || baseline.mode === "local") keys.push("localEndpoint");
  if (form.mode === "api" || baseline.mode === "api") {
    keys.push("provider", "customEndpoint", "keyEnv", "consent", "allowance", "customCap");
  }
  return keys.some((key) => String(baseline[key]) !== String(form[key]));
}

function enrichmentDestination(form) {
  if (form.provider === "custom") return enrOrigin(form.customEndpoint);
  return form.provider;
}

function enrichmentDestinationLabel(form) {
  if (form.provider === "custom") return enrOrigin(form.customEndpoint) || "a custom server";
  return ENRICHMENT_PROVIDER_LABELS[form.provider] || form.provider;
}

// The settings the estimate and the save share (no consent, no allowance).
function enrichmentDraftCore(form) {
  if (form.mode === "off") return { mode: "off" };
  if (form.mode === "local") return { mode: "local", endpoint: form.localEndpoint, model: form.model };
  return {
    mode: "api",
    provider: form.provider,
    model: form.model,
    endpoint: form.provider === "custom" ? form.customEndpoint : "",
    api_key_env: form.provider === "custom" ? form.keyEnv : "",
  };
}

// For the estimate request: the approval is included, and a placeholder
// allowance (the real one is chosen below and needs this estimate), so the
// gate line names the actual blocker instead of always "consent".
function enrichmentDraftForPreview(form) {
  const core = enrichmentDraftCore(form);
  if (form.mode !== "api") return core;
  return { ...core, consent: form.consent ? enrichmentDestination(form) : "", token_cap: 1 };
}

function enrichmentSpentForDraft() {
  const tier2 = state.enrichment?.overview?.tier2 || {};
  const draftSpec = state.enrichment?.preview?.settings?.generation_spec || "";
  return draftSpec && draftSpec === tier2.generation_spec ? Number(tier2.tokens_used || 0) : 0;
}

function enrichmentCapFromForm(form) {
  const estimate = state.enrichment?.preview?.estimate;
  const spent = enrichmentSpentForDraft();
  if (form.allowance === "custom") return Math.max(0, Math.floor(Number(form.customCap) || 0));
  if (!estimate) return null;
  const part = form.allowance === "full" ? estimate.remaining : estimate.pilot;
  return spent + Number(part?.allowance || 0);
}

function enrichmentSavePayload(form) {
  // Off changes the mode only, so a deliberate setup survives being paused.
  if (form.mode === "off") return { mode: "off" };
  if (form.mode === "local") return { mode: "local", endpoint: form.localEndpoint, model: form.model };
  const cap = enrichmentCapFromForm(form);
  return {
    ...enrichmentDraftCore(form),
    consent: form.consent ? enrichmentDestination(form) : "",
    token_cap: cap ?? 0,
  };
}

function enrichmentModeNotice(form) {
  if (form.mode === "api") {
    const where = enrichmentDestinationLabel(form);
    const model = form.model || "the chosen model";
    return `Your archived chat text will be sent to ${where} so ${model} can write searchable archive notes. `
      + "Pulse sends only the reviewed archive text needed for each note. Nothing is sent until you save, restart if needed, and resume.";
  }
  if (form.mode === "local") {
    return "This endpoint resolves only to this computer or your private network. Archive text will not be sent to an internet API.";
  }
  return "Archive notes are off. Keyword and semantic search keep working.";
}

function setEnrichmentNotice(message) {
  const node = el("enrichmentNotice");
  if (node) node.textContent = message;
}

async function openEnrichmentDialog() {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  stopEnrichmentPolling();
  state.enrichment = {
    persona: state.current.name, overview: null, preview: null, baseline: null,
    previewSeq: 0, previewTimer: null, pollTimer: null, busy: false,
  };
  el("enrichmentSubtitle").textContent = `Searchable history and archive notes for ${state.current.display_name || state.current.name}.`;
  el("enrichmentSourcePill").textContent = "Checking";
  setEnrichmentNotice("Reading the archive...");
  applyEnrichmentForm(enrichmentFormFromSettings({ mode: "off" }));
  renderEnrichmentDialog();
  el("enrichmentDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  const ok = await reloadEnrichmentOverview({ rebaseline: true });
  if (ok) setEnrichmentNotice(enrichmentModeNotice(enrichmentForm()));
  scheduleEnrichmentPreview(0);
}

function hideEnrichmentDialog() {
  stopEnrichmentPolling();
  if (state.enrichment?.previewTimer) clearTimeout(state.enrichment.previewTimer);
  el("enrichmentDialog").classList.add("hidden");
  if (el("importDialog").classList.contains("hidden")) document.body.classList.remove("modal-open");
  state.enrichment = null;
  void refreshImportNotesLane();
}

async function closeEnrichmentDialog() {
  if (enrichmentIsDirty()) {
    const ok = await showConfirm(
      "Discard unsaved archive notes settings?",
      "You have unsaved changes in this window. Closing now will discard them.",
      "Discard",
      "secondary"
    );
    if (!ok) return;
  }
  hideEnrichmentDialog();
}

async function reloadEnrichmentOverview({ rebaseline = false } = {}) {
  const enr = state.enrichment;
  if (!enr) return false;
  const result = await api().get_archive_enrichment_overview(enr.persona);
  if (state.enrichment !== enr) return false;
  if (!result?.ok) {
    setEnrichmentNotice(result?.error || "Could not read the archive.");
    renderEnrichmentDialog();
    return false;
  }
  enr.overview = result.overview;
  if (rebaseline) {
    enr.baseline = enrichmentFormFromSettings(result.overview.settings || {});
    applyEnrichmentForm(enr.baseline);
  }
  renderEnrichmentDialog();
  scheduleEnrichmentPoll();
  return true;
}

function scheduleEnrichmentPreview(delay = 350) {
  const enr = state.enrichment;
  if (!enr) return;
  if (enr.previewTimer) clearTimeout(enr.previewTimer);
  enr.previewTimer = setTimeout(() => {
    enr.previewTimer = null;
    void loadEnrichmentPreview();
  }, delay);
}

async function loadEnrichmentPreview(refreshPrices = false) {
  const enr = state.enrichment;
  if (!enr) return;
  const seq = ++enr.previewSeq;
  const draft = enrichmentDraftForPreview(enrichmentForm());
  const result = await api().preview_archive_enrichment(
    enr.persona, draft, ENRICHMENT_PILOT_CONVERSATIONS, Boolean(refreshPrices)
  );
  if (state.enrichment !== enr || seq !== enr.previewSeq) return;  // a newer draft won
  if (!result?.ok) {
    enr.preview = null;
    el("enrEstNote").textContent = result?.error || "Could not estimate.";
  } else {
    enr.preview = { ...result.preview, source: result.source, remote_error: result.remote_error || "" };
  }
  renderEnrichmentDialog();
}

function stopEnrichmentPolling() {
  if (state.enrichment?.pollTimer) {
    clearTimeout(state.enrichment.pollTimer);
    state.enrichment.pollTimer = null;
  }
}

function scheduleEnrichmentPoll() {
  const enr = state.enrichment;
  if (!enr) return;
  stopEnrichmentPolling();
  const tier2 = enr.overview?.tier2 || {};
  const active = ["running", "waiting", "summarizer_unavailable"].includes(tier2.status)
    || ["queued", "running", "pausing"].includes(tier2.job_status);
  if (!active || enr.overview?.settings?.mode === "off") return;
  const delay = enr.overview?.remote ? 15000 : 6000;
  enr.pollTimer = setTimeout(() => {
    enr.pollTimer = null;
    void reloadEnrichmentOverview();
  }, delay);
}

function enrSetText(id, text, title = "") {
  const node = el(id);
  if (!node) return;
  node.textContent = text;
  node.title = title || "";
}

function renderEnrichmentDialog() {
  const enr = state.enrichment;
  if (!enr) return;
  const form = enrichmentForm();
  const overview = enr.overview;
  const preview = enr.preview;
  const tier2 = overview?.tier2 || {};
  const live = Boolean(overview) && (!overview.remote || overview.source === "remote-live");

  // Header pill: where these numbers come from.
  const sourceLabel = !overview ? "Checking"
    : !overview.remote ? "This PC"
      : overview.source === "remote-live" ? "Box · live" : "Box · last known";
  enrSetText("enrichmentSourcePill", sourceLabel,
    overview?.remote_error ? `The box didn't answer: ${overview.remote_error}` : "");

  // 1. Coverage
  const archive = overview?.archive || {};
  const conversations = Number(archive.conversations || 0);
  enrSetText("enrCovKeyword", !overview ? "-" : conversations ? "Ready" : "No history yet");
  const tier1 = overview?.tier1;
  enrSetText("enrCovPassages", !overview ? "-" : !tier1 ? "Not planned"
    : `${enrFmtInt(tier1.completed_chunks)} / ${enrFmtInt(tier1.total_chunks)}`
      + (Number(tier1.failed_chunks) ? ` · ${enrFmtInt(tier1.failed_chunks)} failed` : ""));
  enrSetText("enrCovNotes", !overview ? "-" : enrichmentLaneLabel(tier2, overview.settings?.mode),
    tier2.detail || "");
  const covBits = [];
  if (conversations) {
    const range = [enrFmtMonth(archive.first_date), enrFmtMonth(archive.last_date)].filter(Boolean);
    covBits.push(`${enrFmtInt(conversations)} conversations, ${enrFmtInt(archive.messages)} messages`
      + (range.length ? ` (${range.join(" – ")})` : ""));
  }
  if (overview?.remote && overview.source !== "remote-live") {
    covBits.push("The box didn't answer, so this is the PC backup copy.");
  }
  if ((overview?.unsynced || []).includes("config.yaml")) {
    covBits.push("config.yaml on this PC differs from the box: Sync it, then restart, before new settings take effect.");
  }
  enrSetText("enrCovDetail", covBits.join(" · ") || " ");

  // 2. How notes are written (dim, never remove)
  const isOff = form.mode === "off";
  const isLocal = form.mode === "local";
  const isApi = form.mode === "api";
  const isCustom = isApi && form.provider === "custom";
  el("enrModel").disabled = isOff;
  el("enrLocalGroup").classList.toggle("inactive", !isLocal);
  el("enrLocalEndpoint").disabled = !isLocal;
  el("enrApiGroup").classList.toggle("inactive", !isApi);
  el("enrProvider").disabled = !isApi;
  el("enrCustomEndpoint").disabled = !isCustom;
  el("enrKeyEnv").disabled = !isCustom;
  el("enrConsent").disabled = !isApi;
  el("enrConsent").closest(".enrichment-consent").classList.toggle("inactive", !isApi);
  enrSetText("enrConsentText", `I approve sending archived chat text to ${enrichmentDestinationLabel(form)}.`);
  const keyInfo = preview?.settings || {};
  enrSetText("enrKeyStatus", !isApi ? " "
    : keyInfo.key === "present" ? `Key found: ${keyInfo.api_key_env}`
      : keyInfo.key === "missing" ? `No key yet: add ${keyInfo.api_key_env} under API Keys.`
        : " ");
  let gate = " ";
  if (!isOff && preview) {
    if (isApi && !form.consent) gate = "Tick the approval above to save API settings.";
    else if (preview.gate) gate = `Can't save yet: ${preview.gate}`;
    else if (isApi && keyInfo.key === "missing") gate = "Settings can be saved; notes wait until the key is added.";
    else gate = "Ready to save.";
  }
  enrSetText("enrGate", gate);

  // 3. Allowance and estimate
  const estimate = preview?.estimate;
  const pricing = preview?.pricing || {};
  const remaining = estimate?.remaining;
  const pilot = estimate?.pilot;
  enrSetText("enrEstArchive", estimate ? `${enrFmtInt(estimate.total?.conversations)} conversations` : "-");
  enrSetText("enrEstCalls", !estimate ? "-" : isOff ? "None"
    : `${enrFmtInt(remaining?.calls)} of ${enrFmtInt(estimate.total?.calls)}`,
  estimate ? `${enrFmtInt(remaining?.chunks)} chunk notes and ${enrFmtInt(remaining?.rollups)} rollups still to write` : "");
  enrSetText("enrEstTokens", !estimate || isOff ? (isOff ? "None" : "-")
    : enrFmtRange(remaining?.tokens_low, remaining?.tokens_high, enrFmtTokens));
  const remainingCost = pricing.costs?.remaining;
  enrSetText("enrEstCost", isOff ? "None"
    : pricing.status === "free" ? "Free (your hardware)"
      : remainingCost ? enrFmtRange(remainingCost.usd_low, remainingCost.usd_high, enrFmtUsd)
        : pricing.status === "unavailable" ? "Price unavailable" : "-",
  pricing.detail || "");
  let estNote = " ";
  if (estimate && !isOff) {
    const pilotCost = pricing.costs?.pilot;
    const pilotBits = [`Pilot ≈ ${enrFmtInt(pilot?.conversations)} whole conversations (newest, oldest, then across the years)`,
      `${enrFmtInt(pilot?.calls)} calls`, enrFmtRange(pilot?.tokens_low, pilot?.tokens_high, enrFmtTokens) + " tokens"];
    if (pilotCost) pilotBits.push(enrFmtRange(pilotCost.usd_low, pilotCost.usd_high, enrFmtUsd));
    estNote = pilotBits.join(" · ") + ".";
    if (pricing.checked_at) estNote += ` Prices checked ${enrFmtAgo(pricing.checked_at)}.`;
    if (pricing.status === "unavailable" && pricing.detail) estNote += ` ${pricing.detail}`;
    if (preview.source === "remote-last-known") estNote += " Estimated from the PC backup copy.";
  }
  enrSetText("enrEstNote", estNote, pricing.note || "");
  const allowanceRow = el("enrCustomCap").closest(".enrichment-allowance");
  allowanceRow.classList.toggle("inactive", !isApi);
  document.querySelectorAll('input[name="enrAllowance"]').forEach((node) => { node.disabled = !isApi; });
  el("enrCustomCap").disabled = !isApi || form.allowance !== "custom";
  const spent = enrichmentSpentForDraft();
  enrSetText("enrAllowPilot", pilot?.allowance
    ? `Pilot · ${enrFmtTokens(spent + Number(pilot.allowance))} tokens` : "Pilot");
  enrSetText("enrAllowFull", remaining?.allowance
    ? `Full estimated run · ${enrFmtTokens(spent + Number(remaining.allowance))} tokens` : "Full estimated run");
  el("enrRefreshPrices").disabled = !(isApi && form.provider === "openrouter");

  // 4. Progress and attention
  const matches = Boolean(tier2.job_id) && tier2.matches_settings;
  enrSetText("enrProgStatus", overview ? enrichmentLaneLabel(tier2, overview.settings?.mode) : "-");
  enrSetText("enrProgNotes", matches
    ? `${enrFmtInt(Number(tier2.completed_chunks) + Number(tier2.completed_rollups))} / `
      + `${enrFmtInt(Number(tier2.total_chunks) + Number(tier2.total_rollups))}`
      + (Number(tier2.failed_chunks) + Number(tier2.failed_rollups)
        ? ` · ${enrFmtInt(Number(tier2.failed_chunks) + Number(tier2.failed_rollups))} failed` : "")
    : "-");
  const cap = Number(tier2.token_cap || 0);
  enrSetText("enrProgTokens", matches
    ? `${enrFmtTokens(tier2.tokens_used)}${cap ? ` / ${enrFmtTokens(cap)}` : ""}` : "-");
  enrSetText("enrProgUpdated", matches ? enrFmtAgo(tier2.updated_at) : "-", tier2.updated_at || "");
  enrSetText("enrProgDetail", tier2.detail || " ");

  // Footer: fixed buttons, enabled only when they can act on a live job.
  const jobStatus = String(tier2.job_status || "");
  const canPause = live && matches && ["queued", "running"].includes(jobStatus);
  const canResume = live && matches && jobStatus === "paused" && tier2.status !== "outdated";
  el("enrPauseBtn").disabled = !canPause || enr.busy;
  el("enrResumeBtn").disabled = !canResume || enr.busy;
  const liveNote = overview?.remote && !live ? "Live controls need the box connection." : "";
  el("enrPauseBtn").title = liveNote || "Pause after the current note.";
  el("enrResumeBtn").title = liveNote || (tier2.status === "token_cap"
    ? "Raise the allowance and save first, then resume."
    : "Resume without repeating finished notes.");
  el("enrSaveBtn").disabled = enr.busy;
}

async function saveEnrichmentSettings() {
  const enr = state.enrichment;
  if (!enr || enr.busy) return;
  const form = enrichmentForm();
  if (form.mode === "api" && form.allowance !== "custom" && !enr.preview?.estimate) {
    setEnrichmentNotice("Wait for the estimate to finish, or enter a custom allowance.");
    return;
  }
  enr.busy = true;
  renderEnrichmentDialog();
  const result = await api().save_archive_enrichment_settings(enr.persona, enrichmentSavePayload(form));
  enr.busy = false;
  if (state.enrichment !== enr) return;
  if (!result?.ok) {
    setEnrichmentNotice(result?.error || "Could not save archive notes settings.");
    renderEnrichmentDialog();
    return;
  }
  setEnrichmentNotice(result.notice || "Saved.");
  await reloadEnrichmentOverview({ rebaseline: true });
  scheduleEnrichmentPreview(0);
}

async function controlEnrichmentJob(action) {
  const enr = state.enrichment;
  const jobId = enr?.overview?.tier2?.job_id;
  if (!enr || !jobId || enr.busy) return;
  enr.busy = true;
  renderEnrichmentDialog();
  const call = action === "pause" ? api().pause_tier2_enrichment : api().resume_tier2_enrichment;
  const result = await call.call(api(), enr.persona, jobId);
  enr.busy = false;
  if (state.enrichment !== enr) return;
  if (!result?.ok) {
    setEnrichmentNotice(result?.error || `Could not ${action} archive notes.`);
  } else {
    setEnrichmentNotice(action === "pause"
      ? "Pausing archive notes after the current note."
      : "Archive notes will continue when the companion is idle.");
  }
  await reloadEnrichmentOverview();
}

function onEnrichmentInput(event) {
  if (!state.enrichment) return;
  const id = event.target.id;
  const name = event.target.name;
  // A new destination needs a fresh approval: never carry consent over.
  if (id === "enrProvider" || id === "enrCustomEndpoint") el("enrConsent").checked = false;
  if (name === "enrMode" || id === "enrProvider" || id === "enrCustomEndpoint" || id === "enrModel") {
    setEnrichmentNotice(enrichmentModeNotice(enrichmentForm()));
  }
  if (name === "enrAllowance" && event.target.value === "custom") {
    setTimeout(() => el("enrCustomCap").focus(), 0);
  }
  if (["enrMode"].includes(name) || ["enrModel", "enrLocalEndpoint", "enrProvider",
    "enrCustomEndpoint", "enrKeyEnv", "enrConsent"].includes(id)) {
    scheduleEnrichmentPreview();
  }
  renderEnrichmentDialog();
}

function wireEnrichmentDialog() {
  el("importNotesConfigureBtn").addEventListener("click", () => { void openEnrichmentDialog(); });
  el("enrSaveBtn").addEventListener("click", () => { void saveEnrichmentSettings(); });
  el("enrPauseBtn").addEventListener("click", () => { void controlEnrichmentJob("pause"); });
  el("enrResumeBtn").addEventListener("click", () => { void controlEnrichmentJob("resume"); });
  el("enrCloseBtn").addEventListener("click", () => { void closeEnrichmentDialog(); });
  el("enrRefreshPrices").addEventListener("click", () => { void loadEnrichmentPreview(true); });
  const card = el("enrichmentDialog").querySelector(".enrichment-card");
  card.addEventListener("input", onEnrichmentInput);
  card.addEventListener("change", onEnrichmentInput);
  el("enrichmentDialog").addEventListener("pointerdown", (event) => {
    enrichmentBackdropPointerDown = event.target === el("enrichmentDialog");
  });
  el("enrichmentDialog").addEventListener("click", (event) => {
    if (enrichmentBackdropPointerDown && event.target === el("enrichmentDialog")) {
      void closeEnrichmentDialog();
    }
    enrichmentBackdropPointerDown = false;
  });
}

function renderImportPreview() {
  const preview = state.importPreview;
  const batch = preview.batch;
  const checkingSavedImport = Boolean(preview.checkingSavedImport);
  const importCard = el("importPreviewCard");
  importCard.setAttribute("aria-busy", checkingSavedImport ? "true" : "false");
  el("importPath").disabled = checkingSavedImport;
  el("importPicker").disabled = checkingSavedImport;
  el("importPreviewBtn").disabled = checkingSavedImport;
  renderImportEnrichmentStatus();
  updateImportStagedControls();
  renderImportArchiveConfirmation();
  if (checkingSavedImport && !batch) {
    el("importSubtitle").textContent = "Looking for an import you were already reviewing.";
    el("importSummary").classList.add("hidden");
    el("importSummary").innerHTML = "";
    el("importConversations").innerHTML = `
      <div class="memory-empty import-checking-state">
        <strong>Checking saved imports</strong>
        <span>Pulse is looking for a saved review to continue.</span>
      </div>`;
    el("importDetail").innerHTML = `
      <div class="memory-empty import-checking-state">
        <strong>One moment.</strong>
        <span>The import controls will unlock when this check finishes.</span>
      </div>`;
    return;
  }
  if (!batch) {
    el("importSubtitle").textContent = "Dry-run old chats before writing anything into Pulse.";
    el("importSummary").classList.add("hidden");
    el("importSummary").innerHTML = "";
    el("importConversations").innerHTML = `
      <div class="memory-empty">
        <strong>No export loaded.</strong>
        <span>Preview an export to browse conversations, mark keep/exclude, and choose a continuation candidate.</span>
      </div>`;
    el("importDetail").innerHTML = `
      <div class="memory-empty">
        <strong>Select a conversation.</strong>
        <span>Messages appear here. Staging saves review choices; only an explicit archive action copies sanitized chats onward.</span>
      </div>`;
    return;
  }

  const skipped = Object.entries(batch.skipped_counts || {})
    .filter(([, count]) => Number(count) > 0)
    .map(([name, count]) => `${humanizeMemoryBadge(name)}: ${count}`)
    .join(" / ");
  const flagged = flaggedImportConversations();
  const flaggedNav = flagged.length
    ? `<span class="import-summary-warning import-flagged-nav">Flagged
        <span class="import-issue-nav">
          <button type="button" data-import-flagged-nav="prev" title="Previous flagged conversation" aria-label="Previous flagged conversation"></button>
          <span data-import-flagged-label>${escapeHtml(importFlaggedNavLabel(flagged))}</span>
          <button type="button" data-import-flagged-nav="next" title="Next flagged conversation" aria-label="Next flagged conversation"></button>
        </span></span>`
    : "";
  el("importSubtitle").textContent = `${humanizeMemoryBadge(batch.source)} export / ${batch.conversation_count || 0} conversations`;
  el("importSummary").classList.remove("hidden");
  el("importSummary").innerHTML = `
    <span><strong>${escapeHtml(batch.conversation_count || 0)}</strong> conversations</span>
    <span ${skipped ? `title="Left out of the preview — ${escapeHtml(skipped)}"` : ""}><strong>${escapeHtml(batch.message_count || 0)}</strong> messages</span>
    ${Number(batch.skipped_message_count || 0) ? `<span class="import-summary-warning"><strong>${escapeHtml(batch.skipped_message_count || 0)}</strong> skipped/empty</span>` : ""}
    <span><strong>${escapeHtml(batch.estimated_tokens || 0)}</strong> est. tokens</span>
    ${flaggedNav}`;
  el("importSummary").querySelectorAll("[data-import-flagged-nav]").forEach((button) => {
    button.addEventListener("click", () => {
      void jumpToFlaggedImportConversation(button.dataset.importFlaggedNav);
    });
  });
  renderImportConversationList();
}

function flaggedImportConversations() {
  return (state.importPreview.batch?.conversations || []).filter((conversation) => (
    Number(conversation.skipped_message_count || 0) > 0
    || Number(conversation.review_issue_count || 0) > 0
    || Number(conversation.message_count || 0) === 0
  ));
}

function importFlaggedNavLabel(flagged) {
  const currentIndex = flagged.findIndex((conversation) => conversation.id === state.importPreview.selectedId);
  return currentIndex >= 0 ? `${currentIndex + 1} of ${flagged.length}` : `${flagged.length} total`;
}

function updateImportFlaggedNavLabel() {
  const label = el("importSummary")?.querySelector("[data-import-flagged-label]");
  if (!label) return;
  label.textContent = importFlaggedNavLabel(flaggedImportConversations());
}

async function jumpToFlaggedImportConversation(direction) {
  const flagged = flaggedImportConversations();
  if (!flagged.length) return;
  const currentIndex = flagged.findIndex((conversation) => conversation.id === state.importPreview.selectedId);
  let next;
  if (currentIndex === -1) {
    next = direction === "prev" ? flagged.length - 1 : 0;
  } else {
    next = direction === "prev"
      ? (currentIndex - 1 + flagged.length) % flagged.length
      : (currentIndex + 1) % flagged.length;
  }
  const conversationId = flagged[next].id;
  await selectImportConversation(conversationId);
  updateImportFlaggedNavLabel();
  const safeId = typeof CSS !== "undefined" && CSS.escape
    ? CSS.escape(conversationId)
    : String(conversationId).replace(/"/g, '\\"');
  const card = el("importConversations")?.querySelector(`[data-conversation-id="${safeId}"]`);
  if (card) {
    card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    card.classList.add("pulse-highlight");
    setTimeout(() => card.classList.remove("pulse-highlight"), 1400);
  }
}

function renderImportConversationList() {
  const batch = state.importPreview.batch;
  const conversations = batch?.conversations || [];
  if (!conversations.length) {
    el("importConversations").innerHTML = `
      <div class="memory-empty">
        <strong>No visible conversations found.</strong>
        <span>This export did not produce human/companion messages for preview.</span>
      </div>`;
    return;
  }
  el("importConversations").innerHTML = conversations.map(renderImportConversationCard).join("");
  el("importConversations").querySelectorAll(".import-conversation-card").forEach((card) => {
    card.addEventListener("click", (event) => {
      if (event.target.closest("button")) return;
      void selectImportConversation(card.dataset.conversationId);
    });
  });
  el("importConversations").querySelectorAll("[data-import-choice]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      setImportConversationChoice(button.dataset.conversationId, button.dataset.importChoice);
    });
  });
  el("importConversations").querySelectorAll("[data-import-archive-remove]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      void removeImportConversationFromArchive(button.dataset.conversationId);
    });
  });
}

function importConversationById(conversationId) {
  return (state.importPreview.batch?.conversations || []).find((conversation) => conversation.id === conversationId) || null;
}

function renderImportConversationCard(conversation) {
  const choice = importConversationChoice(conversation.id);
  const selected = conversation.id === state.importPreview.selectedId ? " selected" : "";
  const skippedCount = Number(conversation.skipped_message_count || 0);
  const reviewCount = Number(conversation.review_issue_count || 0);
  const needsWarning = skippedCount > 0 || Number(conversation.message_count || 0) === 0;
  const reviewClass = needsWarning ? " warning" : (reviewCount > 0 ? " review" : "");
  const warnings = (conversation.warnings || []).map((warning) => `<span>${escapeHtml(warning)}</span>`).join("");
  const skipped = skippedCount ? `<span class="import-skipped-pill">${escapeHtml(skippedCount)} skipped</span>` : "";
  const review = reviewCount ? `<span class="import-review-pill">${escapeHtml(reviewCount)} review</span>` : "";
  const archiveStatus = state.importPreview.archiveStatus?.[conversation.id];
  const archiveLocked = Boolean(archiveStatus?.archived);
  const archiveLockTitle = archiveStatus?.can_remove
    ? "Remove this chat from searchable history before changing its import choices."
    : "This chat is linked to a live session, so its import choices are locked.";
  const continueLocked = Boolean(archiveStatus?.live_session_id);
  const continueTitle = archiveStatus?.archived
    ? (continueLocked
      ? "This chat in history is already linked to a live continuation."
      : (choice === "continue"
        ? "Stop using this chat as the continuation candidate."
        : "Use this chat from history as the continuation candidate."))
    : "";
  const archived = archiveStatus?.archived
    ? `<span class="import-archive-pill" title="${escapeHtml(archiveLockTitle)}">In history</span>`
    : "";
  const removeFromArchive = archiveStatus?.can_remove
    ? `<button type="button" data-conversation-id="${escapeHtml(conversation.id)}" data-import-archive-remove>Remove from history</button>`
    : "";
  const model = conversation.model ? `<span>${escapeHtml(conversation.model)}</span>` : "";
  return `
    <article class="import-conversation-card${selected}${reviewClass} ${choice}" data-conversation-id="${escapeHtml(conversation.id)}">
      <div class="memory-card-head">
        <span>${escapeHtml(formatImportDate(conversation.created_at))}</span>
        <span>${escapeHtml(conversation.message_count || 0)} msgs</span>
        ${skipped}
        ${review}
        ${archived}
        <span>${escapeHtml(conversation.estimated_tokens || 0)} tokens</span>
        ${model}
      </div>
      <h3>${escapeHtml(conversation.title || "Untitled conversation")}</h3>
      <p>${escapeHtml(conversation.preview || (needsWarning ? "No visible text to preview." : ""))}</p>
      <div class="import-card-warnings">${warnings}</div>
      <div class="import-card-actions${archiveLocked ? " archive-locked" : ""}">
        <button class="${choice === "keep" ? "active" : ""}" type="button" data-conversation-id="${escapeHtml(conversation.id)}" data-import-choice="keep"${archiveLocked ? ` disabled title="${escapeHtml(archiveLockTitle)}"` : ""}>Keep</button>
        <button class="${choice === "exclude" ? "active" : ""}" type="button" data-conversation-id="${escapeHtml(conversation.id)}" data-import-choice="exclude"${archiveLocked ? ` disabled title="${escapeHtml(archiveLockTitle)}"` : ""}>Exclude</button>
        <button class="${choice === "continue" ? "active" : ""}" type="button" data-conversation-id="${escapeHtml(conversation.id)}" data-import-choice="continue"${continueLocked ? " disabled" : ""}${continueTitle ? ` title="${escapeHtml(continueTitle)}"` : ""}>Continue</button>
        ${removeFromArchive}
      </div>
    </article>`;
}

function importConversationChoice(conversationId) {
  if (state.importPreview.continuationId === conversationId) return "continue";
  if (state.importPreview.choices[conversationId]) return state.importPreview.choices[conversationId];
  const conversation = importConversationById(conversationId);
  return conversation?.default_choice || "keep";
}

function setImportConversationChoice(conversationId, choice) {
  if (!conversationId) return;
  const archiveStatus = state.importPreview.archiveStatus?.[conversationId];
  if (archiveStatus?.archived && choice !== "continue") {
    setImportNotice("Remove this chat from searchable history before changing its import choices.");
    return;
  }
  if (archiveStatus?.live_session_id) {
    setImportNotice("This chat in history is already linked to a live continuation.");
    return;
  }
  if (choice === "continue") {
    state.importPreview.choices[conversationId] = "keep";
    state.importPreview.continuationId = state.importPreview.continuationId === conversationId
      ? ""
      : conversationId;
  } else {
    state.importPreview.choices[conversationId] = choice === "exclude" ? "exclude" : "keep";
    if (state.importPreview.continuationId === conversationId) {
      state.importPreview.continuationId = "";
    }
  }
  state.importPreview.selectedId = conversationId;
  persistImportCuration();
  renderImportPreview();
  if (choice === "exclude") {
    setImportNotice(
      state.importPreview.staged
        ? "Excluded from the saved review. This chat is not in history and will not be added unless you choose Keep later."
        : "Excluded in this preview. Save the review to keep this choice."
    );
  }
  void selectImportConversation(conversationId, true);
}

function currentImportDetailOffset() {
  const raw = Number(el("importDetail")?.dataset.messageOffset || 0);
  return Number.isFinite(raw) ? raw : 0;
}

async function selectImportConversation(conversationId, force = false, resetDetailScroll = true, messageOffset = 0) {
  if (!conversationId || !state.importPreview.previewId) return;
  const offset = Math.max(0, Number(messageOffset) || 0);
  if (!force
    && state.importPreview.selectedId === conversationId
    && el("importDetail").dataset.conversationId === conversationId
    && currentImportDetailOffset() === offset) return;
  const previousDetailScroll = el("importDetail").scrollTop;
  state.importPreview.selectedId = conversationId;
  renderImportConversationList();
  updateImportFlaggedNavLabel();
  updateImportStagedControls();
  el("importDetail").dataset.conversationId = conversationId;
  el("importDetail").dataset.messageOffset = String(offset);
  el("importDetail").innerHTML = `<div class="memory-empty">Loading conversation...</div>`;
  const result = await api().get_import_preview_conversation(
    state.importPreview.previewId,
    conversationId,
    offset,
    IMPORT_DETAIL_WINDOW
  );
  if (!result.ok) {
    el("importDetail").innerHTML = `<div class="memory-empty">${escapeHtml(result.error || "Conversation preview unavailable.")}</div>`;
    return;
  }
  renderImportConversationDetail(result.conversation || {});
  el("importDetail").scrollTop = resetDetailScroll ? 0 : previousDetailScroll;
  if (state.importPreview.pendingIssueId) {
    requestAnimationFrame(() => focusImportIssue(state.importPreview.pendingIssueId));
  }
}

function renderImportConversationDetail(conversation) {
  state.importPreview.detail = conversation;
  const messages = conversation.messages || [];
  const warnings = (conversation.warnings || []).map((warning) => `<span>${escapeHtml(warning)}</span>`).join("");
  const model = conversation.model ? ` / ${conversation.model}` : "";
  const skippedCount = Number(conversation.skipped_message_count || 0);
  const messageMeta = `${conversation.message_count || 0} messages${skippedCount ? ` / ${skippedCount} skipped` : ""}${model}`;
  const issues = conversation.review_issues || [];
  const issueCursor = importIssueCursor(conversation.id, issues);
  const issueLabel = issues.length ? `Issue ${issueCursor + 1} of ${issues.length}` : "";
  const rangeStart = Number(conversation.message_offset || 0) + 1;
  const rangeEnd = Number(conversation.message_end || 0);
  const totalMessages = Number(conversation.total_message_count || messages.length);
  const hasWindowControls = conversation.has_earlier || conversation.has_later;
  const visibleRange = totalMessages
    ? `Showing messages ${rangeStart}-${rangeEnd} of ${totalMessages}.`
    : "No messages in this conversation.";
  const exchanges = buildImportExchanges(messages, issues);
  seedStagedExchangeChoices(conversation.id, exchanges);
  const excludedCount = exchanges.filter((exchange) => importExchangeChoice(conversation.id, exchange.id) === "exclude").length;
  const visibleIssueCount = exchanges.filter((exchange) => exchange.reviewIssues.length).length;
  const excludedNote = excludedCount
    ? `<div class="memory-source-note"><strong>${escapeHtml(excludedCount)} exchange${excludedCount === 1 ? "" : "s"} excluded</strong><span>${state.importPreview.staged ? "Exchange exclusions are saved with this review." : "Exchange exclusions are temporary until you save this review."}</span></div>`
    : "";
  const flaggedNote = issues.length
    ? `<div class="memory-source-note import-review-note">
        <div class="import-review-note-head">
          <strong>${escapeHtml(issues.length)} exchange${issues.length === 1 ? "" : "s"} need review</strong>
          <div class="import-issue-nav">
            <button type="button" data-import-issue-nav="prev" data-conversation-id="${escapeHtml(conversation.id)}" title="Previous review issue" aria-label="Previous review issue"></button>
            <span data-import-issue-label="${escapeHtml(conversation.id)}">${escapeHtml(issueLabel)}</span>
            <button type="button" data-import-issue-nav="next" data-conversation-id="${escapeHtml(conversation.id)}" title="Next review issue" aria-label="Next review issue"></button>
          </div>
        </div>
        <span>${escapeHtml(visibleIssueCount ? `${visibleIssueCount} issue${visibleIssueCount === 1 ? "" : "s"} visible in this slice.` : "Use the arrows to jump to the flagged exchanges.")}</span>
      </div>`
    : "";
  const windowNote = hasWindowControls
    ? `<div class="memory-source-note import-window-note">
        <strong>Transcript window</strong>
        <span>${escapeHtml(visibleRange)}</span>
        <div class="import-window-actions">
          <button type="button" data-import-window="earlier" data-conversation-id="${escapeHtml(conversation.id)}" ${conversation.has_earlier ? "" : "disabled"}>Load earlier</button>
          <button type="button" data-import-window="later" data-conversation-id="${escapeHtml(conversation.id)}" ${conversation.has_later ? "" : "disabled"}>Load later</button>
        </div>
      </div>`
    : totalMessages
      ? `<div class="memory-source-note import-window-note compact"><strong>Transcript window</strong><span>${escapeHtml(visibleRange)}</span></div>`
      : "";
  const bottomWindowControls = hasWindowControls
    ? `<div class="import-window-footer">
        <button type="button" data-import-window="earlier" data-conversation-id="${escapeHtml(conversation.id)}" ${conversation.has_earlier ? "" : "disabled"}>Load earlier</button>
        <span>${escapeHtml(visibleRange)}</span>
        <button type="button" data-import-window="later" data-conversation-id="${escapeHtml(conversation.id)}" ${conversation.has_later ? "" : "disabled"}>Load later</button>
      </div>`
    : "";
  el("importDetail").innerHTML = `
    <div class="import-detail-sticky">
      <div class="import-detail-head">
        <div>
          <h3>${escapeHtml(conversation.title || "Untitled conversation")}</h3>
          <span>${escapeHtml(formatImportDate(conversation.created_at))} / ${escapeHtml(messageMeta)}</span>
        </div>
      </div>
      ${warnings ? `<div class="import-detail-warnings">${warnings}</div>` : ""}
      ${excludedNote}
      ${flaggedNote}
      ${windowNote}
    </div>
    <div class="import-message-list">
      ${exchanges.map((exchange) => renderImportExchange(conversation.id, exchange)).join("") || `<div class="memory-empty">No messages to show.</div>`}
    </div>
    ${bottomWindowControls}`;
  el("importDetail").querySelectorAll("[data-import-exchange-choice]").forEach((button) => {
    button.addEventListener("click", () => {
      setImportExchangeChoice(button.dataset.conversationId, button.dataset.exchangeId, button.dataset.importExchangeChoice, {
        start: Number(button.dataset.exchangeStart || 0),
        end: Number(button.dataset.exchangeEnd || 0),
      });
    });
  });
  el("importDetail").querySelectorAll("[data-import-window]").forEach((button) => {
    button.addEventListener("click", () => {
      loadImportWindow(button.dataset.conversationId, button.dataset.importWindow);
    });
  });
  el("importDetail").querySelectorAll("[data-import-issue-nav]").forEach((button) => {
    button.addEventListener("click", () => {
      void jumpImportIssue(button.dataset.conversationId, button.dataset.importIssueNav);
    });
  });
}

function importIssueCursor(conversationId, issues) {
  if (!issues.length) return 0;
  const current = Number(state.importPreview.issueCursors?.[conversationId] || 0);
  if (!Number.isFinite(current)) return 0;
  return Math.max(0, Math.min(issues.length - 1, current));
}

function loadImportWindow(conversationId, direction) {
  const detail = state.importPreview.detail || {};
  const currentOffset = Number(detail.message_offset || currentImportDetailOffset() || 0);
  const limit = Number(detail.message_limit || IMPORT_DETAIL_WINDOW);
  const total = Number(detail.total_message_count || 0);
  const delta = direction === "earlier" ? -limit : limit;
  const maxOffset = Math.max(0, total - limit);
  const nextOffset = Math.max(0, Math.min(maxOffset, currentOffset + delta));
  void selectImportConversation(conversationId, true, true, nextOffset);
}

async function jumpImportIssue(conversationId, direction) {
  const detail = state.importPreview.detail || {};
  const issues = detail.review_issues || [];
  if (!conversationId || !issues.length) return;
  const hasCursor = Object.prototype.hasOwnProperty.call(state.importPreview.issueCursors || {}, conversationId);
  const current = hasCursor
    ? importIssueCursor(conversationId, issues)
    : (direction === "prev" ? 1 : -1);
  const next = direction === "prev"
    ? (current - 1 + issues.length) % issues.length
    : (current + 1) % issues.length;
  const issue = issues[next];
  state.importPreview.issueCursors[conversationId] = next;
  state.importPreview.pendingIssueId = issue.id;
  updateImportIssueNavLabel(conversationId, next, issues.length);
  if (importIssueIsInLoadedWindow(issue, detail) && focusImportIssue(issue.id)) {
    return;
  }
  const limit = Number(detail.message_limit || IMPORT_DETAIL_WINDOW);
  const total = Number(detail.total_message_count || 0);
  const targetOffset = Math.max(0, Math.min(
    Math.max(0, total - limit),
    Number(issue.message_index || 0) - Math.floor(limit / 2)
  ));
  await selectImportConversation(conversationId, true, true, targetOffset);
}

function importIssueIsInLoadedWindow(issue, detail) {
  const windowStart = Number(detail.message_offset || 0);
  const windowEnd = Number(detail.message_end || 0);
  const issueStart = Number(issue.message_index || 0);
  const issueEnd = Number(issue.message_end_index ?? issueStart);
  return issueEnd >= windowStart && issueStart < windowEnd;
}

function updateImportIssueNavLabel(conversationId, index, total) {
  const safeConversationId = typeof CSS !== "undefined" && CSS.escape
    ? CSS.escape(conversationId)
    : String(conversationId).replace(/"/g, '\\"');
  const label = el("importDetail")?.querySelector(`[data-import-issue-label="${safeConversationId}"]`);
  if (!label) return;
  label.textContent = `Issue ${index + 1} of ${total}`;
}

function focusImportIssue(issueId) {
  if (!issueId) return false;
  const safeIssueId = typeof CSS !== "undefined" && CSS.escape
    ? CSS.escape(issueId)
    : String(issueId).replace(/"/g, '\\"');
  const target = el("importDetail")?.querySelector(`[data-issue-id="${safeIssueId}"]`);
  if (!target) return false;
  state.importPreview.pendingIssueId = "";
  target.scrollIntoView({ block: "center", behavior: "smooth" });
  target.classList.add("pulse-highlight");
  setTimeout(() => target.classList.remove("pulse-highlight"), 1400);
  return true;
}

function buildImportExchanges(messages, issues = []) {
  const exchanges = [];
  let current = null;
  const finish = () => {
    if (!current || !current.messages.length) return;
    current.warnings = exchangeWarnings(current.messages);
    current.reviewIssues = issues.filter((issue) => (
      Number(issue.message_index) >= current.startIndex
      && Number(issue.message_index) <= current.endIndex
    ));
    if (current.reviewIssues.length) {
      const issueWarnings = current.reviewIssues.flatMap((issue) => issue.warnings || []);
      current.warnings = [...new Set([...current.warnings, ...issueWarnings])];
    }
    exchanges.push(current);
    current = null;
  };
  const visibleMessages = messages.filter((message) => (
    !message.duplicate_cluster_id || message.duplicate_representative
  ));
  visibleMessages.forEach((message, index) => {
    const role = message.role === "assistant" ? "assistant" : "user";
    const messageIndex = Number.isFinite(Number(message.index)) ? Number(message.index) : index;
    if (!current) {
      current = { id: `ex${messageIndex}`, startIndex: messageIndex, endIndex: messageIndex, messages: [message], warnings: [], reviewIssues: [] };
      return;
    }
    // One exchange = a run of human messages followed by a run of companion
    // replies. Double-texting stays inside the exchange; a new human message
    // after a companion reply starts the next one. Mirrors
    // build_review_exchanges in gui/import_preview.py.
    const hasAssistant = current.messages.some((item) => item.role === "assistant");
    if (role === "user" && hasAssistant) {
      finish();
      current = { id: `ex${messageIndex}`, startIndex: messageIndex, endIndex: messageIndex, messages: [message], warnings: [], reviewIssues: [] };
      return;
    }
    current.messages.push(message);
    current.endIndex = messageIndex;
    if (index === visibleMessages.length - 1) finish();
  });
  finish();
  return exchanges;
}

function importRoleLabel(role) {
  return role === "assistant" ? "Companion" : "Human";
}

function exchangeWarnings(messages) {
  const warnings = [];
  const duplicate = messages.find((message) => Number(message.duplicate_cluster_count || 0) > 1);
  if (duplicate) {
    warnings.push(`Duplicate ${importRoleLabel(duplicate.role)} resend cluster (${duplicate.duplicate_cluster_count} copies).`);
    return warnings;
  }
  const roles = messages.map((message) => message.role === "assistant" ? "assistant" : "user");
  if (messages.some((message) => message.skipped)) warnings.push("Contains skipped empty message.");
  if (!roles.includes("user")) warnings.push("No human message in this exchange.");
  if (!roles.includes("assistant")) warnings.push("No companion reply in this exchange.");
  return warnings;
}

function renderImportExchange(conversationId, exchange) {
  const choice = importExchangeChoice(conversationId, exchange.id);
  const reviewIssues = exchange.reviewIssues || [];
  const issueId = reviewIssues[0]?.id || "";
  const warnings = exchange.warnings.map((warning) => `<span>${escapeHtml(warning)}</span>`).join("");
  return `
    <article class="import-exchange ${choice} ${exchange.warnings.length ? "review" : ""}" data-message-start="${escapeHtml(exchange.startIndex)}" ${issueId ? `data-issue-id="${escapeHtml(issueId)}"` : ""}>
      <div class="import-exchange-head">
        <strong>${escapeHtml(humanizeMemoryBadge(choice))}</strong>
        <span>${escapeHtml(exchange.messages.length)} message${exchange.messages.length === 1 ? "" : "s"}</span>
        <span>${escapeHtml(`messages ${exchange.startIndex + 1}-${exchange.endIndex + 1}`)}</span>
        <button class="${choice === "keep" ? "active" : ""}" type="button" data-conversation-id="${escapeHtml(conversationId)}" data-exchange-id="${escapeHtml(exchange.id)}" data-exchange-start="${escapeHtml(exchange.startIndex)}" data-exchange-end="${escapeHtml(exchange.endIndex)}" data-import-exchange-choice="keep">Keep exchange</button>
        <button class="${choice === "exclude" ? "active" : ""}" type="button" data-conversation-id="${escapeHtml(conversationId)}" data-exchange-id="${escapeHtml(exchange.id)}" data-exchange-start="${escapeHtml(exchange.startIndex)}" data-exchange-end="${escapeHtml(exchange.endIndex)}" data-import-exchange-choice="exclude">Exclude exchange</button>
      </div>
      ${warnings ? `<div class="import-card-warnings">${warnings}</div>` : ""}
      ${exchange.messages.map(renderImportMessage).join("")}
    </article>`;
}

function renderImportMessage(message) {
  const role = message.role === "assistant" ? "assistant" : "user";
  const skipped = Boolean(message.skipped);
  const attachment = Boolean(message.attachment_placeholder);
  const duplicateCount = Number(message.duplicate_cluster_count || 0);
  const model = role === "assistant" && message.model ? `<span>${escapeHtml(message.model)}</span>` : "";
  const skippedPill = skipped ? `<span class="import-skipped-pill">Skipped</span>` : "";
  const attachmentPill = attachment ? `<span class="import-attachment-pill">Attachment</span>` : "";
  const duplicatePill = duplicateCount > 1 ? `<span class="import-duplicate-pill">Repeated ${escapeHtml(duplicateCount)} times</span>` : "";
  const content = skipped ? (message.skip_reason || "Skipped message") : (message.content || "");
  return `
    <article class="import-message ${role}${skipped ? " skipped" : ""}${attachment ? " attachment" : ""}${duplicateCount > 1 ? " duplicate" : ""}">
      <div>
        <strong>${escapeHtml(importRoleLabel(role))}</strong>
        <span>${escapeHtml(formatImportDate(message.created_at))}</span>
        ${skippedPill}
        ${attachmentPill}
        ${duplicatePill}
        ${model}
      </div>
      <p>${escapeHtml(content)}</p>
    </article>`;
}

function importExchangeChoice(conversationId, exchangeId) {
  return state.importPreview.exchangeChoices?.[conversationId]?.[exchangeId]?.choice || "keep";
}

function setImportExchangeChoice(conversationId, exchangeId, choice, range = null) {
  if (!conversationId || !exchangeId) return;
  if (!state.importPreview.exchangeChoices[conversationId]) {
    state.importPreview.exchangeChoices[conversationId] = {};
  }
  const existing = state.importPreview.exchangeChoices[conversationId][exchangeId];
  state.importPreview.exchangeChoices[conversationId][exchangeId] = {
    choice: choice === "exclude" ? "exclude" : "keep",
    start: Number(range?.start ?? existing?.start ?? 0),
    end: Number(range?.end ?? existing?.end ?? 0),
  };
  persistImportCuration();
  void selectImportConversation(conversationId, true, false, currentImportDetailOffset());
}

function seedStagedExchangeChoices(conversationId, exchanges) {
  // A resumed staged batch stores exclusions per message; rebuild the
  // exchange-level choice state from those flags the first time each
  // exchange is shown.
  if (!state.importPreview.staged) return;
  if (!state.importPreview.exchangeChoices[conversationId]) {
    state.importPreview.exchangeChoices[conversationId] = {};
  }
  const known = state.importPreview.exchangeChoices[conversationId];
  exchanges.forEach((exchange) => {
    if (known[exchange.id]) return;
    const excluded = exchange.messages.length > 0
      && exchange.messages.every((message) => Boolean(message.excluded));
    known[exchange.id] = {
      choice: excluded ? "exclude" : "keep",
      start: exchange.startIndex,
      end: exchange.endIndex,
    };
  });
}

function formatImportDate(value) {
  if (!value) return "unknown date";
  const raw = String(value);
  const parsed = new Date(raw);
  if (Number.isNaN(parsed.getTime())) return raw.slice(0, 24);
  return parsed.toISOString().slice(0, 16).replace("T", " ");
}

async function pickFolder(inputId) {
  if (!state.current || state.current.name === "__base__") return;
  const result = await api().pick_folder(el(inputId).value || "");
  if (result?.ok && result.path) {
    el(inputId).value = result.path;
    setDirty(hasEditableChanges());
  } else if (result && !result.ok && result.error) {
    setNotice(result.error, "warning");
  }
}

async function pickModelFile(inputId) {
  if (!state.current || state.current.name === "__base__") return;
  const result = await api().pick_model_file(el("lsModelsDir").value || "", el(inputId).value || "");
  if (result?.ok && result.path) {
    el(inputId).value = result.path;
    setDirty(hasEditableChanges());
  } else if (result && !result.ok && result.error) {
    setNotice(result.error, "warning");
  }
}

function validateSaveFields() {
  if (el("ttsSample").value && !el("ttsSampleText").value) {
    return "Voice sample is set but transcript is empty - clone mode needs both.";
  }
  const idleRaw = String(ttsRuntimeValue("idle_unload_minutes", 5)).trim();
  const idleMinutes = Number(idleRaw);
  if (!idleRaw || !Number.isFinite(idleMinutes) || idleMinutes < 0 || idleMinutes > 1440) {
    return "TTS idle unload must be between 0 and 1440 minutes.";
  }
  return validateHeartbeatFields() || validateProviderAndTuningFields();
}

async function previewCurrentSave() {
  if (!state.current || state.current.name === "__base__") {
    return { ok: false, error: "Choose a persona first." };
  }
  const validationError = validateSaveFields();
  if (validationError) {
    return { ok: false, error: validationError };
  }
  const changes = collectEditableChanges();
  const preview = await api().preview_persona_save(state.current.name, changes);
  if (!preview.ok) {
    return { ok: false, error: preview.error || "Could not preview changes." };
  }
  return { ok: true, changes, preview: preview.preview };
}

function savePreviewBody(preview, intro) {
  const changed = preview.changes.map((item) => item.file).join(", ");
  const diff = preview.diff || "";
  return `${intro} <strong>${escapeHtml(changed)}</strong>. A backup will be created first.`
    + (diff ? `<pre class="diff-block">${formatDiff(diff)}</pre>` : "");
}

async function applyCurrentSave(changes, { notice = true } = {}) {
  const wasRunning = currentPersonaIsRunning();
  const personaName = state.current.name;
  const result = await api().save_persona(personaName, changes);
  if (!result.ok) {
    setNotice(result.error || "Save failed.", "warning");
    return { ok: false };
  }
  await loadPersona(personaName);
  setDirty(false);
  setCanUndo(Boolean(result.changed));
  if (notice) {
    if (result.changed && isRemotePersona()) {
      const name = state.current.display_name || personaName;
      setNotice(`Saved on the PC. ${name}'s box copy doesn't have it yet: use ⇅ Sync to send it over.`, "warning", NOTICE_WARNING_MS);
      setFooterNotice(`Not on the box yet: open ⇅ Sync to send it to ${name}.`);
    } else if (result.changed && wasRunning) {
      const restartMessage = "Restart needed: saved changes take effect after restart.";
      setNotice("Saved. Restart the persona for changes to take effect.", "warning", NOTICE_WARNING_MS);
      setFooterNotice(restartMessage);
    } else {
      setNotice(result.changed ? "Saved with backup." : "No changes to save.", "info", NOTICE_INFO_MS);
      setFooterNotice("");
    }
  }
  return { ok: true, changed: Boolean(result.changed), personaName };
}

async function saveCurrentPersona() {
  const prepared = await previewCurrentSave();
  if (!prepared.ok) {
    setNotice(prepared.error, "warning");
    el("notice").scrollIntoView({ behavior: "smooth", block: "center" });
    return { ok: false };
  }
  if (!prepared.preview.has_changes) {
    setDirty(false);
    setNotice("No changes to save.");
    return { ok: true, changed: false };
  }
  const ok = await showConfirm(
    "Save changes?",
    savePreviewBody(prepared.preview, "Saving to"),
    "Save",
    "secondary"
  );
  if (!ok) return { ok: false, canceled: true };
  return applyCurrentSave(prepared.changes);
}

async function saveBeforeStartChoice() {
  const prepared = await previewCurrentSave();
  if (!prepared.ok) {
    setNotice(prepared.error, "warning");
    el("notice").scrollIntoView({ behavior: "smooth", block: "center" });
    return { ok: false };
  }
  if (!prepared.preview.has_changes) {
    setDirty(false);
    return { ok: true, action: "start" };
  }
  const choice = await showChoice(
    "Save before starting?",
    savePreviewBody(prepared.preview, "Pulse starts from saved config. Saving to"),
    {
      okLabel: "Save & Start",
      okStyle: "secondary",
      secondaryLabel: "Save",
      cancelLabel: "Cancel",
    }
  );
  if (choice === "cancel") return { ok: false, canceled: true };
  const result = await applyCurrentSave(prepared.changes, { notice: choice === "secondary" });
  if (!result.ok) return { ok: false };
  return { ok: true, action: choice === "ok" ? "start" : "saved", personaName: result.personaName };
}

async function saveBeforeStopChoice() {
  const prepared = await previewCurrentSave();
  if (!prepared.ok) {
    const ok = await showConfirm(
      "Stop with unsaved changes?",
      `${escapeHtml(prepared.error)} Pulse can stop now, but these unsaved edits will be lost when the persona reloads.`,
      "Stop",
      "danger"
    );
    return { ok, action: ok ? "stop" : "cancel" };
  }
  if (!prepared.preview.has_changes) {
    setDirty(false);
    return { ok: true, action: "stop" };
  }
  const choice = await showChoice(
    "Save before stopping?",
    savePreviewBody(prepared.preview, "Stopping will reload from saved config. Saving to"),
    {
      okLabel: "Save & Stop",
      okStyle: "secondary",
      secondaryLabel: "Stop",
      cancelLabel: "Cancel",
    }
  );
  if (choice === "cancel") return { ok: false, action: "cancel" };
  if (choice === "secondary") return { ok: true, action: "stop" };
  const result = await applyCurrentSave(prepared.changes, { notice: false });
  if (!result.ok) return { ok: false, action: "cancel" };
  return { ok: true, action: "stop", personaName: result.personaName };
}

async function refreshAll() {
  state.prefs = await api().get_prefs();
  state.personas = await api().list_personas();
  el("newPersonaBtn").disabled = false;
  renderPersonaMenu();
  const preferred = state.prefs.last_persona || state.personas.find((p) => !p.is_base)?.name || "__base__";
  const exists = state.personas.some((p) => p.name === preferred);
  await loadPersona(exists ? preferred : "__base__");
}

async function refreshCurrentStatus() {
  const closeReq = await api().check_close_request();
  if (closeReq && closeReq.length) {
    showCloseDialog(closeReq);
  }
  if (!state.current) return;
  const status = await api().get_status(state.current.name);
  const prev = state.current.status || {};
  state.current.status = status;
  renderStatus(status);
  renderRuntime(status, state.current.summary || {});
  renderProcessButton(state.current);
  if (status.remote) setSyncDot(status.unsynced || []);
  if (!status.running) setFooterNotice("");
  await loadLogs();

  if (state.pendingTransition === "starting") {
    if (status.phase === "running" && status.tts_ready !== false) {
      state.pendingTransition = null;
      setNotice("");
    } else if (status.running) {
      const details = [];
      if (status.phase !== "running") details.push(status.phase);
      if (status.tts_ready === false) details.push("loading TTS voice");
      setNotice(`Starting Pulse...${details.length ? " " + details.join(", ") : ""}`);
    }
  } else if (state.pendingTransition === "stopping") {
    if (!status.running) {
      state.pendingTransition = null;
      setNotice("");
    }
  }
}

function escapeHtml(value) {
  return text(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;",
  }[ch]));
}

function formatDiff(raw) {
  return raw.split("\n").map((line) => {
    const esc = escapeHtml(line);
    if (line.startsWith("+++") || line.startsWith("---"))
      return `<span class="diff-file">${esc}</span>`;
    if (line.startsWith("@@"))
      return `<span class="diff-hunk">${esc}</span>`;
    if (line.startsWith("+"))
      return `<span class="diff-add">${esc}</span>`;
    if (line.startsWith("-"))
      return `<span class="diff-del">${esc}</span>`;
    return esc;
  }).join("\n");
}

function wireTuningControls() {
  ["tuningTopK", "tuningTailExchanges", "tuningMaxRounds"].forEach((id) => {
    const node = el(id);
    if (node) node.addEventListener("input", () => setDirty(hasEditableChanges()));
  });
  ["tuningReasoning", "tuningEffort", "tuningShowReasoning"].forEach((id) => {
    const node = el(id);
    if (node) node.addEventListener("change", () => setDirty(hasEditableChanges()));
  });
}

function wireEvents() {
  el("personaPicker").addEventListener("click", () => {
    const menu = el("personaMenu");
    menu.classList.toggle("hidden");
    el("personaPicker").classList.toggle("open", !menu.classList.contains("hidden"));
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".selector-row")) {
      el("personaMenu").classList.add("hidden");
      el("personaPicker").classList.remove("open");
    }
  });
  el("newPersonaBtn").addEventListener("click", openNewPersonaDialog);
  el("newPersonaCancel").addEventListener("click", closeNewPersonaDialog);
  el("newPersonaCreate").addEventListener("click", submitNewPersona);
  el("newPersonaName").addEventListener("input", syncNewPersonaSlug);
  el("newPersonaSlug").addEventListener("input", () => {
    el("newPersonaSlug").dataset.autoSlug = "";
  });
  el("newPersonaImportEnabled").addEventListener("change", () => {
    el("newPersonaImportFields").classList.toggle("hidden", !el("newPersonaImportEnabled").checked);
  });
  el("newPersonaImportPicker").addEventListener("click", async () => {
    const result = await api().pick_conversation_export(el("newPersonaImportPath").value || "");
    if (result?.ok && result.path) {
      el("newPersonaImportPath").value = result.path;
      el("newPersonaImportEnabled").checked = true;
      el("newPersonaImportFields").classList.remove("hidden");
    } else if (result && !result.ok && result.error) {
      showNewPersonaError(result.error);
    }
  });
  ["newPersonaName", "newPersonaSlug", "newPersonaUser", "newPersonaImportPath"].forEach((id) => {
    el(id).addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        void submitNewPersona();
      } else if (event.key === "Escape") {
        closeNewPersonaDialog();
      }
    });
  });
  el("newPersonaDialog").addEventListener("pointerdown", (event) => {
    newPersonaBackdropPointerDown = event.target === el("newPersonaDialog");
  });
  el("newPersonaDialog").addEventListener("click", (event) => {
    if (newPersonaBackdropPointerDown && event.target === el("newPersonaDialog")) closeNewPersonaDialog();
    newPersonaBackdropPointerDown = false;
  });
  el("reloadBtn").addEventListener("click", refreshAll);
  el("openFolderBtn").addEventListener("click", async () => {
    if (!state.current) return;
    const result = await api().open_folder(state.current.name);
    if (!result.ok) setNotice(result.error || "Could not open folder.", "warning");
  });
  el("backupsBtn").addEventListener("click", openBackupsDialog);
  el("backupCloseBtn").addEventListener("click", hideBackupsDialog);
  el("backupsDialog").addEventListener("click", (e) => {
    if (e.target === el("backupsDialog")) hideBackupsDialog();
  });
  el("syncBtn").addEventListener("click", openSyncDialog);
  el("syncCloseBtn").addEventListener("click", closeSyncDialog);
  el("syncRefreshBtn").addEventListener("click", () => loadSyncState());
  el("syncApplyBtn").addEventListener("click", applySync);
  el("syncBody").addEventListener("change", (event) => {
    if (event.target.classList.contains("sync-choice")) updateSyncApplyButton();
  });
  el("syncBody").addEventListener("click", (event) => {
    if (event.target.id === "syncPullBackupBtn") pullSyncBackup();
  });
  el("syncDialog").addEventListener("pointerdown", (event) => {
    syncBackdropPointerDown = event.target === el("syncDialog");
  });
  el("syncDialog").addEventListener("click", (e) => {
    if (syncBackdropPointerDown && e.target === el("syncDialog")) closeSyncDialog();
    syncBackdropPointerDown = false;
  });
  el("lanternCloseBtn").addEventListener("click", closeLanternDialog);
  el("lanternSaveBtn").addEventListener("click", saveLanternEditor);
  el("lanternDimBtn").addEventListener("click", clearLanternState);
  el("lanternDialog").addEventListener("pointerdown", (event) => {
    lanternBackdropPointerDown = event.target === el("lanternDialog");
  });
  el("lanternDialog").addEventListener("click", (e) => {
    if (lanternBackdropPointerDown && e.target === el("lanternDialog")) closeLanternDialog();
    lanternBackdropPointerDown = false;
  });

  const avatarEl = el("avatar");
  avatarEl.addEventListener("click", () => {
    if (avatarEl.classList.contains("clickable")) openAvatarDialog();
  });
  avatarEl.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && avatarEl.classList.contains("clickable")) {
      e.preventDefault();
      openAvatarDialog();
    }
  });
  el("avatarChooseBtn").addEventListener("click", () => { void chooseAvatarPhoto(); });
  el("avatarRemoveBtn").addEventListener("click", removeAvatarPhoto);
  el("avatarAccentColor").addEventListener("input", onAvatarAccentColorInput);
  el("avatarAccentHex").addEventListener("input", onAvatarAccentHexInput);
  el("avatarAccentReset").addEventListener("click", resetAvatarAccent);
  el("avatarSaveBtn").addEventListener("click", () => { void saveAvatarEditor(); });
  el("avatarCloseBtn").addEventListener("click", () => { void closeAvatarDialog(); });
  el("avatarDialog").addEventListener("pointerdown", (event) => {
    avatarBackdropPointerDown = event.target === el("avatarDialog");
  });
  el("avatarDialog").addEventListener("click", (e) => {
    if (avatarBackdropPointerDown && e.target === el("avatarDialog")) void closeAvatarDialog();
    avatarBackdropPointerDown = false;
  });
  el("deskCloseBtn").addEventListener("click", () => { void hideDeskDialog(); });
  el("deskDialog").addEventListener("pointerdown", (event) => {
    deskBackdropPointerDown = event.target === el("deskDialog");
  });
  el("deskDialog").addEventListener("click", (event) => {
    if (deskBackdropPointerDown && event.target === el("deskDialog")) void hideDeskDialog();
    deskBackdropPointerDown = false;
  });
  el("deskViewTabs").querySelectorAll("[data-desk-view]").forEach((button) => {
    button.addEventListener("click", () => { void setDeskView(button.dataset.deskView); });
  });
  el("memoriesCloseBtn").addEventListener("click", () => { void hideMemoriesDialog(); });
  el("memoriesDialog").addEventListener("pointerdown", (event) => {
    memoriesBackdropPointerDown = event.target === el("memoriesDialog");
  });
  el("memoriesDialog").addEventListener("click", (event) => {
    if (memoriesBackdropPointerDown && event.target === el("memoriesDialog")) void hideMemoriesDialog();
    memoriesBackdropPointerDown = false;
  });
  el("memoryLoadMoreBtn").addEventListener("click", () => loadMemoryPage(state.memoryBrowse.page + 1));
  el("memoryViewTabs").querySelectorAll("[data-memory-view]").forEach((button) => {
    button.addEventListener("click", () => { void setMemoryView(button.dataset.memoryView); });
  });
  el("memoryTypeTabs").querySelectorAll("[data-memory-kind]").forEach((button) => {
    button.addEventListener("click", () => { void setMemoryKind(button.dataset.memoryKind); });
  });
  el("memoryScopeTabs").querySelectorAll("[data-memory-scope]").forEach((button) => {
    button.addEventListener("click", () => { void setMemoryScope(button.dataset.memoryScope); });
  });
  el("journalCloseBtn").addEventListener("click", () => { void hideJournalDialog(); });
  el("journalDialog").addEventListener("pointerdown", (event) => {
    journalBackdropPointerDown = event.target === el("journalDialog");
  });
  el("journalDialog").addEventListener("click", (event) => {
    if (journalBackdropPointerDown && event.target === el("journalDialog")) void hideJournalDialog();
    journalBackdropPointerDown = false;
  });
  el("journalLoadMoreBtn").addEventListener("click", () => loadJournalPage(state.journalBrowse.page + 1));
  el("journalViewTabs").querySelectorAll("[data-journal-view]").forEach((button) => {
    button.addEventListener("click", () => { void setJournalView(button.dataset.journalView); });
  });
  el("journalTypeTabs").querySelectorAll("[data-journal-type]").forEach((button) => {
    button.addEventListener("click", () => { void setJournalType(button.dataset.journalType); });
  });
  el("importCloseBtn").addEventListener("click", closeImportDialog);
  el("importStageBtn").addEventListener("click", () => { void stageCurrentImport(); });
  el("importArchiveBtn").addEventListener("click", () => { void prepareOrArchiveImport(); });
  el("importContinueBtn").addEventListener("click", () => { void prepareImportContinuation(); });
  el("importEnrichmentPlanBtn").addEventListener("click", () => { void planImportEnrichment(); });
  el("importEnrichmentPauseBtn").addEventListener("click", () => { void pauseImportEnrichment(); });
  el("importEnrichmentResumeBtn").addEventListener("click", () => { void resumeImportEnrichment(); });
  wireEnrichmentDialog();
  el("importArchiveCancelBtn").addEventListener("click", cancelImportArchiveConfirmation);
  el("importDeleteStagedBtn").addEventListener("click", () => { void deleteStagedImport(); });
  el("importPicker").addEventListener("click", async () => {
    const result = await api().pick_conversation_export(el("importPath").value || "");
    if (result?.ok && result.path) {
      el("importPath").value = result.path;
      await previewImportPath(result.path);
    } else if (result && !result.ok && result.error) {
      setImportNotice(result.error);
    }
  });
  el("importPreviewBtn").addEventListener("click", () => { void previewImportPath(); });
  el("importMaximizeBtn").addEventListener("click", toggleImportDialogExpanded);
  el("importTopCloseBtn").addEventListener("click", closeImportDialog);
  el("importPath").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      void previewImportPath();
    } else if (event.key === "Escape") {
      closeImportDialog();
    }
  });
  el("importDialog").addEventListener("pointerdown", (event) => {
    importBackdropPointerDown = event.target === el("importDialog");
  });
  el("importDialog").addEventListener("click", (event) => {
    if (importBackdropPointerDown && event.target === el("importDialog")) closeImportDialog();
    importBackdropPointerDown = false;
  });
  document.querySelectorAll(".continuity-dropzone").forEach((zone) => {
    zone.addEventListener("click", () => openImportDialog());
    zone.addEventListener("dragover", (event) => {
      event.preventDefault();
      zone.classList.add("dragging");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
    zone.addEventListener("drop", (event) => {
      event.preventDefault();
      zone.classList.remove("dragging");
      const file = event.dataTransfer?.files?.[0];
      const path = file?.path || file?.name || "";
      openImportDialog(path);
      if (file?.path) {
        void previewImportPath(file.path);
      } else {
        setImportNotice("Drop received. If the path did not fill in, use Choose so Pulse can read the file.");
      }
    });
  });
  el("coreCloseBtn").addEventListener("click", closeCoreDialog);
  el("coreSaveBtn").addEventListener("click", saveCoreAnchor);
  el("coreDialog").addEventListener("pointerdown", (event) => {
    coreBackdropPointerDown = event.target === el("coreDialog");
  });
  el("coreDialog").addEventListener("click", (event) => {
    if (coreBackdropPointerDown && event.target === el("coreDialog")) closeCoreDialog();
    coreBackdropPointerDown = false;
  });
  el("skillDoneBtn").addEventListener("click", () => { void handleSkillDone(); });
  el("skillCloseBtn").addEventListener("click", () => { void handleSkillClose(); });
  el("skillDialog").addEventListener("pointerdown", (event) => {
    skillBackdropPointerDown = event.target === el("skillDialog");
  });
  el("skillDialog").addEventListener("click", (event) => {
    if (skillBackdropPointerDown && event.target === el("skillDialog")) void handleSkillClose();
    skillBackdropPointerDown = false;
  });
  document.querySelectorAll(".section-header").forEach((header) => {
    header.addEventListener("click", () => header.parentElement.classList.toggle("open"));
  });
  document.querySelectorAll("[data-continuity-action]").forEach((button) => {
    button.addEventListener("click", () => handleContinuityAction(button.dataset.continuityAction));
  });
  [
    "identityName",
    "identityUser",
    "identityModel",
    "systemPrompt",
    "relationshipContext",
    "voiceNotes",
    "providerModel",
    "providerBaseUrl",
    "providerApiKeyEnv",
    "maxContext",
    "lsLlamaCppDir",
    "lsModelsDir",
    "lsModelFile",
    "lsHost",
    "lsPort",
    "lsGpuLayers",
    "lsMaxContext",
    "lsParallel",
    "lsMmproj",
    "ttsVoice",
    "ttsSampleText",
    "hbInterval",
    "hbMin",
    "hbMax",
    "hbQuietStart",
    "hbQuietEnd",
  ].forEach((id) => {
    el(id)?.addEventListener("input", () => setDirty(hasEditableChanges()));
  });
  ["anthropicCacheTtl", "anthropicCacheAutomatic", "anthropicCacheDiagnostics"].forEach((id) => {
    el(id)?.addEventListener("change", () => setDirty(hasEditableChanges()));
  });
  el("providerType").addEventListener("change", () => {
    el("providerApiKeyEnv").value = "";
    maybeBumpCloudContext();
    syncBaseUrlVisibility();
    syncApiKeyEnvVisibility();
    syncAnthropicCacheVisibility();
    syncLocalServerVisibility();
    syncTuningProviderHints();
    setDirty(hasEditableChanges());
    renderSecrets(state.current?.key_status || {});
  });
  el("lsFlashAttn").addEventListener("change", () => setDirty(hasEditableChanges()));
  el("lsLlamaCppDirPicker").addEventListener("click", () => pickFolder("lsLlamaCppDir"));
  el("lsModelsDirPicker").addEventListener("click", () => pickFolder("lsModelsDir"));
  el("lsModelFilePicker").addEventListener("click", () => pickModelFile("lsModelFile"));
  el("lsMmprojPicker").addEventListener("click", () => pickModelFile("lsMmproj"));
  el("lsMmprojClear").addEventListener("click", () => {
    if (!el("lsMmproj").value) return;
    el("lsMmproj").value = "";
    setDirty(hasEditableChanges());
  });
  el("lsAdvancedToggle").addEventListener("click", toggleLocalServerAdvanced);
  el("lsAdvancedToggle").addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      toggleLocalServerAdvanced();
    }
  });
  el("hbRandomize").addEventListener("change", () => setDirty(hasEditableChanges()));
  el("hbDebug").addEventListener("change", () => setDirty(hasEditableChanges()));
  el("hbAwayMode").addEventListener("change", () => {
    syncAwayModeHint();
    setDirty(hasEditableChanges());
  });
  el("ttsSamplePicker").addEventListener("click", async () => {
    if (!state.current || state.current.name === "__base__") return;
    const result = await api().pick_voice_sample(state.current.name, el("ttsSample").value || "");
    if (result?.ok && result.path) {
      el("ttsSample").value = result.path;
      syncTtsMode();
      setDirty(hasEditableChanges());
    } else if (result && !result.ok && result.error) {
      setNotice(result.error, "warning");
    }
  });
  el("ttsSampleClear").addEventListener("click", async () => {
    if (!el("ttsSample").value) return;
    const ok = await showConfirm(
      "Switch to design mode?",
      "This will remove the voice sample and transcript. The voice will be generated from the description instead.",
      "Remove sample"
    );
    if (!ok) return;
    el("ttsSample").value = "";
    el("ttsSampleText").value = "";
    syncTtsMode();
    setDirty(hasEditableChanges());
  });
  el("saveBtn").addEventListener("click", async () => {
    await saveCurrentPersona();
  });
  el("editSecretsBtn").addEventListener("click", openSecretsModal);
  el("secretsSave").addEventListener("click", saveSecrets);
  el("secretsCancel").addEventListener("click", closeSecretsModal);
  el("secretsDialog").addEventListener("pointerdown", (event) => {
    secretsBackdropPointerDown = event.target === el("secretsDialog");
  });
  el("secretsDialog").addEventListener("click", (event) => {
    if (secretsBackdropPointerDown && event.target === el("secretsDialog")) closeSecretsModal();
    secretsBackdropPointerDown = false;
  });
  el("confirmDialog").addEventListener("pointerdown", (event) => {
    confirmBackdropPointerDown = event.target === el("confirmDialog");
  });
  el("undoBtn").addEventListener("click", async () => {
    if (!state.current || state.current.name === "__base__") return;
    const ok = await showConfirm(
      "Undo last save?",
      "This will restore the newest backup for this persona. A safety backup will be created first.",
      "Undo",
      "secondary"
    );
    if (!ok) return;
    const wasRunning = currentPersonaIsRunning();
    const result = await api().restore_last_backup(state.current.name);
    if (!result.ok) {
      setNotice(result.error || "Undo failed.", "warning");
      return;
    }
    await loadPersona(state.current.name);
    setCanUndo(false);
    if (result.changed && wasRunning) {
      setNotice("Restored. Restart the persona for changes to take effect.", "warning", NOTICE_WARNING_MS);
      setFooterNotice("Restart needed: restored changes take effect after restart.");
    } else {
      setNotice(result.changed ? "Restored latest backup." : "Nothing to restore.", "info", NOTICE_INFO_MS);
      setFooterNotice("");
    }
  });
  el("pulseToggle").addEventListener("click", async () => {
    if (!state.current || state.current.name === "__base__") return;
    const status = state.current.status || {};
    const active = Boolean(status.running) && !status.stale;

    if (active) {
      if (state.dirty || hasEditableChanges()) {
        const choice = await saveBeforeStopChoice();
        if (!choice.ok) return;
      }
      setNotice(isRemotePersona()
        ? "Stopping on the box... a reply in progress finishes first."
        : "Requesting graceful shutdown...");
      setFooterNotice("");
      state.pendingTransition = "stopping";
      const result = await api().stop_pulse(state.current.name);
      if (!result.ok) {
        state.pendingTransition = null;
        setNotice(result.error || "Failed to stop Pulse.", "warning");
        return;
      }
      state.current.status = result.status || {};
    } else {
      if (state.dirty || hasEditableChanges()) {
        const choice = await saveBeforeStartChoice();
        if (!choice.ok || choice.action === "saved") return;
      }
      if (isRemotePersona()) {
        // He starts from the box's copy: settings saved here but not synced would be missed
        const pending = await api().remote_unsynced(state.current.name);
        if (pending.ok && pending.files?.length) {
          const name = state.current.display_name || state.current.name;
          const choice = await showChoice(
            `${name}'s box copy is older`,
            `Saved here but not on the box yet: <strong>${escapeHtml(pending.files.join(", "))}</strong>. `
              + `He starts from the box's copy, so these changes would be missed.`,
            { okLabel: "Sync first", okStyle: "secondary", secondaryLabel: "Start anyway", cancelLabel: "Cancel" }
          );
          if (choice === "cancel") return;
          if (choice === "ok") { openSyncDialog(); return; }
        }
      }
      setNotice(isRemotePersona() ? "Starting on the box..." : "Starting Pulse...");
      setFooterNotice("");
      state.pendingTransition = "starting";
      const result = await api().start_pulse(state.current.name);
      if (!result.ok) {
        state.pendingTransition = null;
        setNotice(result.error || "Failed to start Pulse.", "warning");
        return;
      }
      state.current.status = result.status || {};
    }
    renderStatus(state.current.status);
    renderRuntime(state.current.status, state.current.summary || {});
    renderProcessButton(state.current);
  });
}

// --- Sync with the box (remote personas) ------------------------------------
// persona.yaml/config.yaml: each file shows which way it needs to go, worked out
// from the last version both sides agreed on (scripts/remote.py sync_state).
// The DBs (memories, journal, sessions) only come back, as a snapshot backup.

const SYNC_FILE_STATES = {
  same: { label: "In sync", hint: "Same on the PC and the box." },
  push: { label: "PC → box", hint: "Saved on the PC since the last sync, so the box copy is older.", legend: "− box now · + after push" },
  pull: { label: "Box → PC", hint: "Changed on the box since the last sync, so the PC copy is older.", legend: "− PC now · + after pull" },
  conflict: { label: "Both changed", hint: "Edited on the PC and on the box since the last sync. Pick which copy wins: the other one's changes are replaced (both sides keep a backup).", legend: "− box · + PC" },
  unknown: { label: "Differs", hint: "The copies differ, and there's no record of the last sync to tell which is newer. Read the diff, then pick.", legend: "− box · + PC" },
};

const syncState = { persona: null, files: [], backup: null, busy: false };

function setSyncNotice(message) {
  el("syncNotice").innerHTML = `<span>${escapeHtml(message)}</span>`;
}

function formatSnapshotName(name) {
  // 20261108T143027Z -> local time
  const m = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/.exec(name || "");
  if (!m) return name || "";
  return formatBackupTime(`${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:${m[6]}Z`);
}

function syncDefaultChoice(fileState) {
  return fileState === "push" ? "push" : fileState === "pull" ? "pull" : "skip";
}

function renderSyncRows() {
  const files = syncState.files.length
    ? syncState.files
    : ["config.yaml", "persona.yaml"].map((file) => ({ file, state: null, diff: "" }));
  const rows = files.map((item) => {
    const info = SYNC_FILE_STATES[item.state] || { label: "Checking...", hint: "Reading both copies." };
    const choice = item.state && item.state !== "same"
      ? `<select class="sync-choice tuning-select" data-file="${escapeHtml(item.file)}">
          <option value="push" ${syncDefaultChoice(item.state) === "push" ? "selected" : ""}>Send PC copy to the box</option>
          <option value="pull" ${syncDefaultChoice(item.state) === "pull" ? "selected" : ""}>Take the box copy</option>
          <option value="skip" ${syncDefaultChoice(item.state) === "skip" ? "selected" : ""}>Leave for now</option>
        </select>`
      : "";
    const diff = item.diff
      ? `<div class="sync-legend">${escapeHtml(info.legend || "")}</div><pre class="diff-block">${formatDiff(item.diff)}</pre>`
      : "";
    return `<div class="sync-row">
      <div class="sync-row-head">
        <strong>${escapeHtml(item.file)}</strong>
        <span class="sync-state ${escapeHtml(item.state || "checking")}">${escapeHtml(info.label)}</span>
        ${choice}
      </div>
      <p class="sync-hint">${escapeHtml(info.hint)}</p>
      ${diff}
    </div>`;
  });

  const b = syncState.backup;
  let backupHint = "Checking the newest snapshot...";
  let backupLabel = "Checking...";
  let backupClass = "checking";
  if (b && !b.ok) {
    backupHint = b.error || "Couldn't read the snapshot list.";
    backupLabel = "Unknown";
  } else if (b) {
    const newest = b.newest_snapshot ? formatSnapshotName(b.newest_snapshot) : "none yet";
    const last = b.last_pull ? formatSnapshotName(b.last_pull) : "never";
    backupHint = `Newest snapshot on the box: ${newest} · last pulled to the PC: ${last}. `
      + "The box takes one every night and before each deploy.";
    backupLabel = b.behind ? "Newer on the box" : "Up to date";
    backupClass = b.behind ? "pull" : "same";
  }
  rows.push(`<div class="sync-row">
    <div class="sync-row-head">
      <strong>Memories, journal, sessions</strong>
      <span class="sync-state ${backupClass}">${escapeHtml(backupLabel)}</span>
      <button id="syncPullBackupBtn" class="modal-btn ghost sync-row-btn" type="button"
        ${b?.ok && b.newest_snapshot ? "" : "disabled"}
        title="Copy the newest box snapshot into the PC's backup folder. Nothing on the box changes.">Pull backup</button>
    </div>
    <p class="sync-hint">${escapeHtml(backupHint)}</p>
  </div>`);
  el("syncBody").innerHTML = rows.join("");
  updateSyncApplyButton();
}

function syncChoices() {
  const choices = {};
  el("syncBody").querySelectorAll(".sync-choice").forEach((select) => {
    choices[select.dataset.file] = select.value;
  });
  return choices;
}

function updateSyncApplyButton() {
  const anything = Object.values(syncChoices()).some((value) => value !== "skip");
  el("syncApplyBtn").disabled = syncState.busy || !anything;
}

function syncSummaryNotice() {
  const counts = {};
  syncState.files.forEach((item) => { counts[item.state] = (counts[item.state] || 0) + 1; });
  const name = state.current?.display_name || syncState.persona;
  if (!syncState.files.length) return "";
  if (counts.conflict || counts.unknown) {
    return "Some files differ in a way only you can settle: read the diff and pick a side for each.";
  }
  if (counts.push && counts.pull) return "Changes on both sides, in different files. Apply sends each one its way.";
  if (counts.push) return `Saved here but not on the box yet. Apply sends it to ${name}.`;
  if (counts.pull) return "Changed on the box. Apply brings it to the PC (the PC copy is backed up first).";
  return `${name}'s settings are the same on the PC and the box.`;
}

async function loadSyncState(message = "") {
  const persona = syncState.persona;
  if (!persona) return;
  syncState.busy = true;
  setSyncNotice("Checking the box...");
  updateSyncApplyButton();
  const [check, backup] = await Promise.all([
    api().remote_sync_check(persona),
    api().remote_backup_state(persona),
  ]);
  if (syncState.persona !== persona) return;
  syncState.busy = false;
  syncState.backup = backup;
  syncState.files = check.ok ? check.files || [] : [];
  renderSyncRows();
  setSyncNotice(check.ok ? (message || syncSummaryNotice()) : (check.error || "Couldn't reach the box."));
  const pending = syncState.files.filter((item) => item.state === "push").map((item) => item.file);
  if (state.current?.name === persona && check.ok) setSyncDot(pending);
}

function openSyncDialog() {
  if (!isRemotePersona()) return;
  const name = state.current.display_name || state.current.name;
  syncState.persona = state.current.name;
  syncState.files = [];
  syncState.backup = null;
  el("syncSubtitle").textContent = `${name} lives on ${state.current.remote.host || "the box"}. `
    + "His settings files sync both ways; his memories and journal come back here as a backup.";
  renderSyncRows();
  el("syncDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  loadSyncState();
}

function closeSyncDialog() {
  el("syncDialog").classList.add("hidden");
  document.body.classList.remove("modal-open");
  syncState.persona = null;
}

async function applySync() {
  const persona = syncState.persona;
  const name = state.current?.display_name || persona;
  const choices = syncChoices();
  const byFile = Object.fromEntries(syncState.files.map((item) => [item.file, item.state]));
  const overwriting = Object.entries(choices).filter(([file, choice]) => (
    choice !== "skip" && ["conflict", "unknown"].includes(byFile[file])
  ));
  if (overwriting.length) {
    const lines = overwriting.map(([file, choice]) => (
      `<strong>${escapeHtml(file)}</strong>: ${choice === "push" ? "the box copy is replaced by the PC copy" : "the PC copy is replaced by the box copy"}`
    )).join("<br>");
    const ok = await showConfirm(
      "Replace the other side?",
      `${lines}<br><br>Its own changes there are replaced. Both sides keep a backup.`,
      "Replace",
      "danger"
    );
    if (!ok) return;
  }
  const pulling = Object.values(choices).includes("pull");
  if (pulling && (state.dirty || hasEditableChanges())) {
    const ok = await showConfirm(
      "Discard unsaved edits?",
      "Taking the box copy reloads this persona, and the unsaved edits in the main window would be lost.",
      "Discard & take",
      "danger"
    );
    if (!ok) return;
  }

  syncState.busy = true;
  updateSyncApplyButton();
  setSyncNotice("Applying...");
  const result = await api().remote_sync_apply(persona, choices);
  syncState.busy = false;
  if (!result.ok) {
    if (result.changed) await loadSyncState(result.error);
    else { setSyncNotice(result.error || "Sync failed."); updateSyncApplyButton(); }
    return;
  }

  const done = [];
  if (result.pushed?.length) done.push(`Sent ${result.pushed.join(", ")} to the box.`);
  if (result.pulled?.length) done.push(`Took ${result.pulled.join(", ")} from the box (PC copy backed up first).`);
  if (result.pulled?.length && state.current?.name === persona) {
    await loadPersona(persona);
    setDirty(false);
  }
  if (result.pushed?.length && result.running) {
    const restart = await showConfirm(
      `Restart ${name}?`,
      `${escapeHtml(name)} is running with the old settings. Restart him on the box so they take effect? A reply in progress finishes first.`,
      "Restart",
      "secondary"
    );
    if (restart) {
      const r = await api().remote_restart(persona);
      done.push(r.ok ? "Restart requested." : `Restart failed: ${r.error || "unknown error"}`);
      if (r.ok && state.current?.name === persona) state.pendingTransition = "starting";
    } else {
      done.push("He keeps the old settings until his next restart.");
    }
  } else if (result.pushed?.length) {
    done.push("He's stopped, so they apply on his next start.");
  }
  setFooterNotice("");
  await loadSyncState(done.join(" "));
}

async function pullSyncBackup() {
  const persona = syncState.persona;
  const name = state.current?.display_name || persona;
  const b = syncState.backup || {};
  const ok = await showConfirm(
    "Pull the backup?",
    `Replaces the PC's backup copy of ${escapeHtml(name)}'s databases, journal files and avatar with the box snapshot from `
      + `<strong>${escapeHtml(formatSnapshotName(b.newest_snapshot))}</strong>. His settings files and .env stay as they are, `
      + "and nothing on the box changes. The box keeps its last 14 snapshots.",
    "Pull",
    "secondary"
  );
  if (!ok) return;
  syncState.busy = true;
  el("syncPullBackupBtn").disabled = true;
  setSyncNotice("Pulling the snapshot... this can take a minute for a big database.");
  const result = await api().remote_pull_backup(persona);
  syncState.busy = false;
  if (!result.ok) {
    setSyncNotice(result.error || "Pull failed.");
    renderSyncRows();
    return;
  }
  if (state.current?.name === persona && !state.dirty) await loadPersona(persona);
  await loadSyncState(`Pulled snapshot ${formatSnapshotName(result.snapshot)} into the PC backup.`);
}

async function openBackupsDialog() {
  if (!state.current || state.current.name === "__base__") return;
  const list = el("backupList");
  list.innerHTML = `<div class="backup-empty">Loading backups...</div>`;
  el("backupsDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");

  const result = await api().list_backups(state.current.name);
  if (!result.ok) {
    list.innerHTML = `<div class="backup-empty">${escapeHtml(result.error || "Could not list backups.")}</div>`;
    return;
  }
  const backups = result.backups || [];
  if (!backups.length) {
    list.innerHTML = `<div class="backup-empty">No backups found for this persona.</div>`;
    return;
  }
  list.innerHTML = backups.map((backup) => {
    const files = Array.isArray(backup.files) ? backup.files.join(", ") : "";
    const reason = humanizeReason(backup.reason);
    return `<div class="backup-item">
      <div class="backup-info">
        <strong>${escapeHtml(formatBackupTime(backup.created_at))}</strong>
        <span>${escapeHtml(reason)}${files ? " · " + escapeHtml(files) : ""}</span>
      </div>
      <button class="backup-restore-btn" type="button"
        data-path="${escapeHtml(backup.path)}">Restore</button>
    </div>`;
  }).join("");
  list.querySelectorAll(".backup-restore-btn").forEach((button) => {
    button.addEventListener("click", () => restoreBackup(button.dataset.path));
  });
}

function hideBackupsDialog() {
  el("backupsDialog").classList.add("hidden");
  document.body.classList.remove("modal-open");
}

async function openLanternDialog() {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  el("lanternSubtitle").classList.remove("hidden");
  el("lanternSubtitle").textContent = "Loading lantern...";
  el("lanternStatePill").textContent = "Loading";
  el("lanternStatePill").dataset.state = "loading";
  el("lanternBody").innerHTML = `<div class="lantern-empty">Reading lantern...</div>`;
  el("lanternDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  setLanternActionButtons("edit");

  const result = await api().get_lantern(state.current.name);
  if (!result.ok) {
    el("lanternSubtitle").textContent = "Could not read lantern.";
    el("lanternStatePill").textContent = "Error";
    el("lanternStatePill").dataset.state = "error";
    el("lanternBody").innerHTML = `<div class="lantern-empty">${escapeHtml(result.error || "Lantern unavailable.")}</div>`;
    return;
  }
  renderLanternEditor(result);
}

function renderLanternEditor(data) {
  state.currentLantern = data;
  setLanternActionButtons("edit");
  el("lanternSubtitle").classList.remove("hidden");
  const persona = data.resident_id || data.persona || state.current?.display_name || "persona";
  if (!data.exists) {
    el("lanternSubtitle").textContent = `No lantern set for ${persona} yet — set the current-state fields below.`;
    el("lanternStatePill").textContent = "Not set";
    el("lanternStatePill").dataset.state = "missing";
  } else {
    const uiState = lanternUiState(data);
    el("lanternSubtitle").textContent = `${persona} · ${data.age_label || "unknown age"} · updated ${data.updated_at_display || data.updated_at || "unknown"}`;
    el("lanternStatePill").textContent = uiState.label;
    el("lanternStatePill").dataset.state = uiState.state;
  }

  const fields = data.fields || {};
  state.lanternBaseline = {
    mode: fields.mode || "",
    mood: fields.mood || "",
    focus: fields.focus || "",
    open_thread: fields.open_thread || "",
    note: fields.note || "",
  };
  el("lanternBody").innerHTML = `
    <div id="lanternLocalNotice" class="notice-pill"></div>
    <div class="lantern-edit-grid">
      ${lanternInput("mode", "Mode", fields.mode)}
      ${lanternInput("mood", "Mood", fields.mood)}
      ${lanternInput("focus", "Focus", fields.focus)}
      ${lanternInput("open_thread", "Open Thread", fields.open_thread)}
      ${lanternInput("note", "Note", fields.note, true)}
    </div>`;
  // The notice is always present from open so dimming/saving only swaps its
  // text — the modal never changes height (matches the Core editor).
  if (data.expired) {
    setLanternLocalNotice("This lantern is expired. Treat it as historical, not current-state context.");
  } else if (data.stale) {
    setLanternLocalNotice("This lantern is older than 24 hours. Verify before treating it as current.");
  } else if (lanternUiState(data).state === "aging") {
    setLanternLocalNotice("This lantern is getting old. Verify before leaning on it.");
  } else {
    setLanternLocalNotice("Edit any current-state field, then save.");
  }
}

function lanternUiState(data) {
  if (data?.state === "expired" || data?.expired) return { label: "Expired", state: "expired" };
  if (data?.state === "stale" || data?.stale) return { label: "Stale", state: "stale" };
  const age = Number(data?.age_hours);
  if (!Number.isFinite(age)) return { label: "Current", state: "current" };
  if (age < 6) return { label: "Fresh", state: "fresh" };
  if (age >= 18) return { label: "Aging", state: "aging" };
  return { label: "Current", state: "current" };
}

function hideLanternDialog() {
  el("lanternDialog").classList.add("hidden");
  state.currentLantern = null;
  state.lanternBaseline = null;
  document.body.classList.remove("modal-open");
}

async function closeLanternDialog() {
  if (lanternIsDirty()) {
    const ok = await showConfirm(
      "Discard unsaved lantern edits?",
      "You have unsaved changes to this lantern. Closing now will discard them.",
      "Discard",
      "secondary"
    );
    if (!ok) return;
  }
  hideLanternDialog();
}

function setLanternActionButtons(mode) {
  const editing = mode === "edit";
  el("lanternDimBtn").classList.toggle("hidden", !editing);
  el("lanternSaveBtn").classList.toggle("hidden", !editing);
}

function lanternCurrentValues() {
  const values = {};
  ["mode", "mood", "focus", "open_thread", "note"].forEach((key) => {
    const node = el(`lanternField-${key}`);
    if (node) values[key] = node.value;
  });
  return values;
}

function lanternIsDirty() {
  if (!state.lanternBaseline || !el("lanternField-mode")) return false;
  const baseline = state.lanternBaseline;
  const current = lanternCurrentValues();
  return ["mode", "mood", "focus", "open_thread", "note"].some(
    (key) => (baseline[key] || "") !== (current[key] || "")
  );
}

function lanternInput(name, label, value, multiline = false) {
  const tag = multiline
    ? `<textarea id="lanternField-${escapeHtml(name)}" rows="4">${escapeHtml(value || "")}</textarea>`
    : `<input id="lanternField-${escapeHtml(name)}" type="text" value="${escapeHtml(value || "")}">`;
  return `
    <label class="lantern-edit-field">
      <span>${escapeHtml(label)}</span>
      ${tag}
    </label>`;
}

async function saveLanternEditor() {
  if (!el("lanternField-mode")) return;
  const fields = lanternCurrentValues();
  const result = await api().set_lantern(state.current.name, fields);
  if (!result.ok) {
    setLanternLocalNotice(result.error || "Could not update lantern.");
    return;
  }
  if (!result.changed) {
    setLanternLocalNotice("No lantern changes to save.");
    return;
  }
  renderLanternEditor(result.lantern || await api().get_lantern(state.current.name));
  setNotice(
    result.running
      ? "Lantern updated. Running persona may pick it up on the next turn or heartbeat."
      : "Lantern updated.",
    result.running ? "warning" : "info",
    NOTICE_WARNING_MS
  );
}

// Dim / Clear: empties the active-state fields in place, keeping only the note.
// No view swap and no resize — the user reviews and then Saves like any edit.
function clearLanternState() {
  if (!el("lanternField-mode")) return;
  const activeKeys = ["mode", "mood", "focus", "open_thread"];
  const current = lanternCurrentValues();
  if (!activeKeys.some((key) => (current[key] || "").trim())) {
    setLanternLocalNotice("Lantern is already dimmed — no active state to clear.");
    return;
  }
  activeKeys.forEach((key) => {
    const node = el(`lanternField-${key}`);
    if (node) node.value = "";
  });
  const note = el("lanternField-note");
  if (note && !note.value.trim()) {
    note.value = "Lantern dimmed; no active state set.";
  }
  setLanternLocalNotice(
    "Cleared mode, mood, focus, and open thread — your note is kept. Save to dim the lantern."
  );
  if (note) {
    note.focus();
    note.setSelectionRange(note.value.length, note.value.length);
  }
}

function setLanternLocalNotice(message) {
  const node = el("lanternLocalNotice");
  if (!node) return;
  node.textContent = message;
  node.classList.toggle("hidden", !message);
}

// ── Writing Desk (designs/writing_desk.md §7) ───────────────────────────
// Box personas are read and edited live through pulse-ctl; local ones from
// their own DB. Editing happens in the human's own editor: the draft is
// exported to a .md, opened with the system's default app, and brought back
// in as a "human edit" version (the companion's text stays in the history).

const DESK_INTRO = "Select a draft to read it, leave a note, or edit it in your own editor.";

function deskHumanName() {
  return text(state.current?.identity?.user_name).trim() || "Human";
}

function deskCompanionName() {
  return text(state.current?.identity?.name).trim() || memoryResidentLabel(state.current?.name) || "Companion";
}

function deskStatusLabel(status) {
  return {
    drafting: "Drafting",
    with_human: `With ${deskHumanName()}`,
    revising: "Revising",
    finished: "Finished",
    archived: "Archived",
  }[status] || text(status);
}

function deskVersionKindLabel(kind) {
  return {
    autosave: "Autosave",
    named: "Kept",
    shared: `Sent to ${deskHumanName()}`,
    human_edit: `${deskHumanName()}'s edit`,
  }[kind] || text(kind);
}

function deskAuthorLabel(author) {
  return author === "human" ? deskHumanName() : deskCompanionName();
}

function deskDate(ts, withTime = false) {
  if (!ts) return "unknown";
  const date = new Date(String(ts).replace(" ", "T") + (/[zZ]|[+-]\d\d:?\d\d$/.test(ts) ? "" : "Z"));
  if (Number.isNaN(date.getTime())) return text(ts);
  const sameYear = date.getFullYear() === new Date().getFullYear();
  const options = { month: "short", day: "numeric", ...(sameYear ? {} : { year: "numeric" }) };
  if (withTime) Object.assign(options, { hour: "2-digit", minute: "2-digit" });
  return date.toLocaleString(undefined, options);
}

function deskWords(n) {
  const value = Number(n) || 0;
  return `${value.toLocaleString()} ${value === 1 ? "word" : "words"}`;
}

function setDeskNotice(message) {
  setEditorNotice("deskNotice", message || DESK_INTRO);
}

async function openDeskDialog() {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  state.desk = { view: "drafts", data: null, docId: null, detail: null, source: "" };
  setDeskNotice(DESK_INTRO);
  el("deskDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  syncDeskTabs();
  showDeskList();
  await loadDeskOverview();
}

async function confirmDiscardDeskNote() {
  const draft = el("deskNoteInput")?.value.trim();
  if (!draft) return true;
  return showConfirm(
    "Discard your note?",
    "You've started a note that hasn't been added yet. Close it without adding?",
    "Discard",
    "danger"
  );
}

async function hideDeskDialog() {
  if (!(await confirmDiscardDeskNote())) return;
  el("deskDialog").classList.add("hidden");
  document.body.classList.remove("modal-open");
  state.desk = null;
}

async function setDeskView(view) {
  if (!state.desk || !view) return;
  if (state.desk.docId === null && view === state.desk.view) return;
  if (!(await confirmDiscardDeskNote())) return;
  state.desk.view = view;
  syncDeskTabs();
  showDeskList();
  renderDeskList();
}

function syncDeskTabs() {
  el("deskViewTabs").querySelectorAll("[data-desk-view]").forEach((button) => {
    const active = button.dataset.deskView === state.desk?.view;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
}

function showDeskList() {
  if (state.desk) {
    state.desk.docId = null;
    state.desk.detail = null;
  }
  el("deskDetail").classList.add("hidden");
  el("deskDetail").innerHTML = "";
  el("deskBody").classList.remove("hidden");
}

async function loadDeskOverview() {
  if (!state.desk || !state.current) return;
  const persona = state.current.name;
  el("deskBody").innerHTML = `<div class="memory-empty">Reading the writing desk...</div>`;
  const result = await api().desk_overview(persona);
  if (!state.desk || state.current?.name !== persona) return;
  if (!result.ok) {
    el("deskSubtitle").textContent = "Could not read the writing desk.";
    el("deskBody").innerHTML = `<div class="memory-empty"><strong>Writing desk unavailable</strong><span>${escapeHtml(result.error || "Unknown error.")}</span></div>`;
    return;
  }
  state.desk.data = { drafts: result.drafts || [], library: result.library || [], archived: result.archived || [] };
  state.desk.source = result.live_from ? `live from ${result.live_from}` : "this PC";
  renderDeskList();
}

function renderDeskList() {
  const desk = state.desk;
  if (!desk?.data) return;
  const items = desk.data[desk.view] || [];
  const counts = `${desk.data.drafts.length} on the desk / ${desk.data.library.length} in the library`;
  el("deskSubtitle").textContent = `${deskCompanionName()} / ${counts} / ${desk.source}`;
  if (!items.length) {
    const empty = {
      drafts: ["Nothing on the desk yet.", `Drafts appear here once ${deskCompanionName()} starts writing.`],
      library: ["The library is empty.", "Finished pieces land here, with the summary the companion wrote and where they were published."],
      archived: ["Nothing archived.", "Drafts the companion puts away show up here."],
    }[desk.view];
    el("deskBody").innerHTML = `<div class="memory-empty"><strong>${escapeHtml(empty[0])}</strong><span>${escapeHtml(empty[1])}</span></div>`;
    return;
  }
  el("deskBody").innerHTML = items.map(renderDeskCard).join("");
  el("deskBody").querySelectorAll(".desk-card-item").forEach((card) => {
    card.addEventListener("click", () => { void openDeskDetail(Number(card.dataset.docId)); });
  });
}

function renderDeskCard(doc) {
  const note = doc.last_note
    ? `<p><span class="desk-note-author">${escapeHtml(deskAuthorLabel(doc.last_note.author))}:</span> ${escapeHtml(doc.last_note.text)}</p>`
    : "";
  const summary = doc.finished_at && doc.summary ? `<p>${escapeHtml(doc.summary)}</p>` : "";
  const badges = [
    doc.kind,
    deskWords(doc.word_count),
    doc.version_count ? `${doc.version_count} versions` : "",
    doc.last_shared ? `sent v${doc.last_shared.number}` : "",
    doc.published ? `published${doc.venue ? ` on ${doc.venue}` : ""}` : "",
  ].filter(Boolean);
  const when = doc.finished_at ? `finished ${deskDate(doc.finished_at)}` : `touched ${deskDate(doc.updated_at)}`;
  const hn = doc.human_notes;
  const noteState = hn ? `
        <span class="desk-note-state ${hn.revised_since ? "revised" : "waiting"}" title="${escapeHtml(hn.revised_since
          ? `${deskCompanionName()} has changed this draft since your latest note (${deskDate(hn.last_at, true)}).`
          : `No changes from ${deskCompanionName()} since your latest note (${deskDate(hn.last_at, true)}).`)}">
          ${escapeHtml(`${hn.count} ${hn.count === 1 ? "note" : "notes"} from ${deskHumanName()}`)} / ${hn.revised_since ? "revised since" : "not revised yet"}
        </span>` : "";
  return `
    <button class="memory-card desk-card-item" type="button" data-doc-id="${escapeHtml(doc.id)}">
      <div class="memory-card-head">
        <strong>#${escapeHtml(doc.id)}</strong>
        <span class="desk-card-title">${escapeHtml(doc.title)}</span>
        <span class="memory-history-pill">${escapeHtml(deskStatusLabel(doc.status))}</span>
        <span>${escapeHtml(when)}</span>
      </div>
      ${summary || note}
      <div class="memory-card-foot">
        <div class="memory-badges">${badges.map((b) => `<span>${escapeHtml(b)}</span>`).join("")}</div>
        ${noteState}
      </div>
    </button>`;
}

async function openDeskDetail(docId) {
  if (!state.desk || !state.current) return;
  const persona = state.current.name;
  state.desk.docId = docId;
  el("deskBody").classList.add("hidden");
  el("deskDetail").classList.remove("hidden");
  el("deskDetail").innerHTML = `<div class="memory-empty">Opening draft #${escapeHtml(docId)}...</div>`;
  const result = await api().desk_detail(persona, docId);
  if (!state.desk || state.desk.docId !== docId || state.current?.name !== persona) return;
  if (!result.ok) {
    el("deskDetail").innerHTML = `
      <button class="memory-back-btn" type="button">&larr; Back to the desk</button>
      <div class="memory-empty"><strong>Draft unavailable</strong><span>${escapeHtml(result.error || "Unknown error.")}</span></div>`;
    el("deskDetail").querySelector(".memory-back-btn").addEventListener("click", () => { showDeskList(); renderDeskList(); });
    return;
  }
  state.desk.detail = result;
  renderDeskDetail();
}

function renderDeskDetail() {
  const result = state.desk?.detail;
  if (!result) return;
  const doc = result.doc;
  const editing = result.editing;
  const notes = result.notes || [];
  const versions = result.versions || [];
  const library = doc.finished_at ? `
      <article class="memory-version desk-section">
        <div class="memory-version-head"><strong>Library</strong><span>finished ${escapeHtml(deskDate(doc.finished_at))}</span></div>
        <p>${escapeHtml(doc.summary || "No summary.")}</p>
        ${doc.tags ? `<div class="memory-tags">${doc.tags.split(",").map((t) => `<span>${escapeHtml(t.trim())}</span>`).join("")}</div>` : ""}
        ${doc.published ? `<p class="desk-published">Published on ${escapeHtml(doc.venue || "?")}${doc.published_at ? ` (${escapeHtml(doc.published_at)})` : ""}${doc.url ? ` / <span class="desk-url">${escapeHtml(doc.url)}</span>` : ""}</p>` : ""}
      </article>` : "";

  el("deskDetail").innerHTML = `
    <button class="memory-back-btn" type="button">&larr; Back to the desk</button>
    <div class="memory-detail-head">
      <h3 class="desk-detail-title">${escapeHtml(doc.title)}</h3>
      <span>#${escapeHtml(doc.id)} / ${escapeHtml(doc.kind)} / ${escapeHtml(deskStatusLabel(doc.status))} / ${escapeHtml(deskWords(doc.word_count))}</span>
    </div>
    <div class="memory-versions desk-sections">
      ${library}
      <article class="memory-version desk-section">
        <div class="memory-version-head">
          <strong>Text</strong>
          <span>updated ${escapeHtml(deskDate(doc.updated_at, true))}</span>
        </div>
        <div class="desk-edit-row">${renderDeskEditControls(editing)}</div>
        <div class="desk-text">${doc.body && doc.body.trim() ? escapeHtml(doc.body) : `<em>No text yet.</em>`}</div>
      </article>

      <article class="memory-version desk-section">
        <div class="memory-version-head">
          <strong>Notes</strong>
          <span>${notes.length ? `${notes.length} ${notes.length === 1 ? "note" : "notes"}, newest first` : "none yet"}</span>
        </div>
        <div class="desk-notes">
          ${notes.map((n) => `
            <div class="desk-note ${n.author === "human" ? "human" : ""}">
              <div class="desk-note-head">
                <strong>${escapeHtml(deskAuthorLabel(n.author))}</strong>
                <span>${n.version ? `on v${escapeHtml(n.version)} / ` : ""}${escapeHtml(deskDate(n.created_at, true))}</span>
                ${n.author === "human" ? `<button class="desk-note-delete" type="button" data-desk-delete-note="${escapeHtml(n.id)}" title="Delete this note (you can undo it right after)">Delete</button>` : ""}
              </div>
              <p>${escapeHtml(n.text)}</p>
            </div>`).join("")}
        </div>
        <label class="memory-editor-field wide desk-note-field" title="Shown first when the companion opens this draft. Tied to the version you last received.">
          <span>Leave a note for ${escapeHtml(deskCompanionName())}</span>
          <textarea id="deskNoteInput" rows="3" placeholder="What works, what to look at next..."></textarea>
        </label>
        <div class="desk-note-actions">
          <button id="deskAddNoteBtn" class="modal-btn secondary" type="button">Add Note</button>
        </div>
      </article>

      <article class="memory-version desk-section">
        <div class="memory-version-head">
          <strong>Versions</strong>
          <span>${versions.length ? `${versions.length}, newest first` : "none yet"}</span>
        </div>
        ${versions.length ? `<div class="desk-versions">
          ${versions.map((v) => `
            <div class="desk-version-row">
              <span class="desk-version-num">v${escapeHtml(v.number)}</span>
              <span class="desk-version-kind">${escapeHtml(deskVersionKindLabel(v.kind))}${v.label ? ` / ${escapeHtml(v.label)}` : ""}</span>
              <span class="desk-version-meta">${escapeHtml(deskWords(v.word_count))} / ${escapeHtml(deskDate(v.created_at, true))}</span>
              <button class="continuity-btn compact" type="button" data-desk-compare="${escapeHtml(v.number)}" title="Show what changed from this version to the current text">Compare</button>
            </div>`).join("")}
        </div>` : `<p class="field-hint">Versions appear as the companion edits, keeps a version, or shares the draft with you.</p>`}
        <div id="deskDiff" class="desk-diff-wrap"></div>
      </article>
    </div>`;

  el("deskDetail").querySelector(".memory-back-btn").addEventListener("click", async () => {
    if (!(await confirmDiscardDeskNote())) return;
    showDeskList();
    await loadDeskOverview();
  });
  el("deskAddNoteBtn").addEventListener("click", () => { void addDeskNote(); });
  el("deskDetail").querySelectorAll("[data-desk-delete-note]").forEach((button) => {
    button.addEventListener("click", () => { void deleteDeskNote(Number(button.dataset.deskDeleteNote)); });
  });
  el("deskDetail").querySelectorAll("[data-desk-compare]").forEach((button) => {
    button.addEventListener("click", () => { void showDeskDiff(Number(button.dataset.deskCompare)); });
  });
  wireDeskEditControls();
}

function renderDeskEditControls(editing) {
  if (!editing) {
    return `
      <button class="continuity-btn" type="button" data-desk-edit="open" title="Opens this draft as a .md file in your default editor. Save there, then come back and bring your edits in.">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14.5 4.5l5 5L10 19H5v-5z"></path></svg>
        <span>Edit in my editor</span>
      </button>`;
  }
  const words = editing.changed
    ? `${deskWords(editing.words_before)} &rarr; ${deskWords(editing.words_now)}`
    : "no saved changes yet";
  return `
    <span class="desk-edit-state">Open in your editor / ${words}</span>
    <button class="continuity-btn compact" type="button" data-desk-edit="reopen" title="Open the file in your editor again">Open again</button>
    <button class="continuity-btn compact" type="button" data-desk-edit="import" title="Make your saved file the current text. The companion's text stays in the version history.">Bring in my edits</button>
    <button class="continuity-btn compact" type="button" data-desk-edit="discard" title="Throw away the edit file without changing the draft">Discard</button>`;
}

function wireDeskEditControls() {
  el("deskDetail").querySelectorAll("[data-desk-edit]").forEach((button) => {
    button.addEventListener("click", () => { void handleDeskEdit(button.dataset.deskEdit); });
  });
}

async function refreshDeskEditState() {
  const desk = state.desk;
  if (!desk?.detail) return null;
  const result = await api().desk_edit_status(state.current.name, desk.detail.doc.id);
  if (state.desk !== desk || !desk.detail) return null;
  desk.detail.editing = result.ok ? result.editing : null;
  const row = el("deskDetail").querySelector(".desk-edit-row");
  if (row) {
    row.innerHTML = renderDeskEditControls(desk.detail.editing);
    wireDeskEditControls();
  }
  return desk.detail.editing;
}

async function handleDeskEdit(action) {
  const desk = state.desk;
  if (!desk?.detail) return;
  const persona = state.current.name;
  const doc = desk.detail.doc;

  if (action === "open" || action === "reopen") {
    const result = await api().desk_edit_open(persona, doc.id);
    if (!result.ok) {
      setDeskNotice(result.error || "Couldn't open the draft in your editor.");
      return;
    }
    await refreshDeskEditState();
    setDeskNotice(`"${doc.title}" is open in your editor. Save there, then press Bring in my edits. You can close this window meanwhile.`);
    return;
  }

  if (action === "discard") {
    const editing = await refreshDeskEditState();
    if (editing?.changed && !(await showConfirm(
      "Discard your edits?",
      `Your saved changes to <strong>${escapeHtml(doc.title)}</strong> will be thrown away. The draft itself isn't touched.`,
      "Discard",
      "danger"
    ))) return;
    await api().desk_edit_discard(persona, doc.id);
    await refreshDeskEditState();
    setDeskNotice("Edit discarded. The draft is unchanged.");
    return;
  }

  if (action === "import") {
    const editing = await refreshDeskEditState();
    if (!editing) {
      setDeskNotice("There's no open edit for this draft anymore.");
      return;
    }
    if (!editing.changed) {
      setDeskNotice("No saved changes in the file yet. Save in your editor first, then bring your edits in.");
      return;
    }
    const ok = await showConfirm(
      "Bring in your edits?",
      `<strong>${escapeHtml(doc.title)}</strong>: ${escapeHtml(deskWords(editing.words_before))} &rarr; ${escapeHtml(deskWords(editing.words_now))}.<br><br>Your version becomes the current text and is kept as "${escapeHtml(deskHumanName())}'s edit". ${escapeHtml(deskCompanionName())}'s text stays in the version history.`,
      "Bring In",
      "secondary"
    );
    if (!ok) return;
    setDeskNotice("Bringing your edits in...");
    const result = await api().desk_edit_import(persona, doc.id);
    if (!result.ok) {
      setDeskNotice(result.error || "Couldn't bring your edits in.");
      return;
    }
    let message = result.changed
      ? `Your edits are in as v${result.version}: ${result.stats.lines_added} line(s) added, ${result.stats.lines_removed} removed.`
      : "Your file matches the current text, so nothing changed.";
    if (result.conflict) {
      message += ` ${deskCompanionName()} also changed this draft while you were editing; their newer text is kept in the history.`;
    }
    setDeskNotice(message);
    await openDeskDetail(doc.id);
  }
}

async function addDeskNote() {
  const desk = state.desk;
  const input = el("deskNoteInput");
  if (!desk?.detail || !input) return;
  const note = input.value.trim();
  if (!note) {
    setDeskNotice("Write a note first.");
    return;
  }
  const button = el("deskAddNoteBtn");
  button.disabled = true;
  const result = await api().desk_add_note(state.current.name, desk.detail.doc.id, note);
  button.disabled = false;
  if (!result.ok) {
    setDeskNotice(result.error || "Couldn't add the note.");
    return;
  }
  input.value = "";
  setDeskNotice(`Note added${result.version ? ` on v${result.version}` : ""}. ${deskCompanionName()} sees it first when they open the draft.`);
  await openDeskDetail(desk.detail.doc.id);
}

async function deleteDeskNote(noteId) {
  const desk = state.desk;
  if (!desk?.detail) return;
  const note = (desk.detail.notes || []).find((n) => n.id === noteId);
  if (!note) return;
  const preview = note.text.length > 140 ? `${note.text.slice(0, 139)}…` : note.text;
  const ok = await showConfirm(
    "Delete this note?",
    `<em>${escapeHtml(preview)}</em><br><br>It's removed from the desk. If ${escapeHtml(deskCompanionName())} already read it, they may still remember it.`,
    "Delete",
    "danger"
  );
  if (!ok) return;
  const docId = desk.detail.doc.id;
  const result = await api().desk_delete_note(state.current.name, docId, noteId);
  if (!result.ok) {
    setDeskNotice(result.error || "Couldn't delete the note.");
    return;
  }
  desk.undoNote = { docId, note: result.deleted };
  await openDeskDetail(docId);
  setEditorNotice("deskNotice", "Note deleted.", "undo", undoDeskNoteDelete);
}

async function undoDeskNoteDelete() {
  const desk = state.desk;
  const pending = desk?.undoNote;
  if (!pending) return;
  desk.undoNote = null;
  const result = await api().desk_restore_note(state.current.name, pending.docId, pending.note);
  if (!result.ok) {
    setDeskNotice(result.error || "Couldn't restore the note.");
    return;
  }
  setDeskNotice("Note restored.");
  if (desk.detail?.doc.id === pending.docId) await openDeskDetail(pending.docId);
}

async function showDeskDiff(number) {
  const desk = state.desk;
  const node = el("deskDiff");
  if (!desk?.detail || !node) return;
  node.innerHTML = `<div class="memory-empty">Comparing v${escapeHtml(number)} with the current text...</div>`;
  const result = await api().desk_diff(state.current.name, desk.detail.doc.id, number, null);
  if (state.desk !== desk || !node.isConnected) return;
  if (!result.ok) {
    node.innerHTML = `<div class="memory-empty">${escapeHtml(result.error || "Couldn't compare.")}</div>`;
    return;
  }
  if (result.same) {
    node.innerHTML = `<div class="memory-empty"><strong>No differences</strong><span>v${escapeHtml(number)} is the same as the current text.</span></div>`;
    return;
  }
  const s = result.stats;
  const lines = (result.diff || "").split("\n").slice(2).map((line) => {
    const cls = line.startsWith("+") ? "add" : line.startsWith("-") ? "del" : line.startsWith("@@") ? "hunk" : "";
    return `<div class="desk-diff-line ${cls}">${escapeHtml(line) || "&nbsp;"}</div>`;
  }).join("");
  node.innerHTML = `
    <div class="desk-diff-head">${escapeHtml(result.from)} &rarr; ${escapeHtml(result.to)} / ${escapeHtml(deskWords(s.words_before))} &rarr; ${escapeHtml(deskWords(s.words_after))} / ${s.lines_added} added, ${s.lines_removed} removed${result.truncated ? " / cut short" : ""}</div>
    <div class="desk-diff">${lines}</div>`;
  node.scrollIntoView({ behavior: "smooth", block: "end" });
}

async function openMemoriesDialog() {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  state.memoryBrowse = { view: "active", kind: "fact", scope: "all", page: 0, pageSize: 25, total: 0, hasMore: false, items: [], shared: false };
  state.memoryDetailId = "";
  state.memoryBaselines = {};
  state.memoryUndoStamp = "";
  setMemoryNotice("Select a memory to review or edit. Journal index memories are edited from Journal.");
  el("memoriesDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  syncMemoryTabs();
  syncMemoryTypeTabs();
  syncMemoryScopeTabs();
  showMemoryList();
  await loadMemoryPage(1);
}

async function openAddMemoryDialog() {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  state.memoryBrowse = { view: "active", kind: "fact", scope: "all", page: 0, pageSize: 25, total: 0, hasMore: false, items: [], shared: false };
  state.memoryUndoStamp = "";
  el("memoriesDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  syncMemoryTabs();
  syncMemoryTypeTabs();
  syncMemoryScopeTabs();
  showAddMemoryForm();
}

async function hideMemoriesDialog() {
  if (!(await confirmDiscardMemoryEdits())) return;
  el("memoriesDialog").classList.add("hidden");
  state.memoryDetailId = "";
  state.memoryBaselines = {};
  state.memoryUndoStamp = "";
  document.body.classList.remove("modal-open");
}

async function setMemoryView(view) {
  if (!view || view === state.memoryBrowse.view) return;
  if (!(await confirmDiscardMemoryEdits())) return;
  state.memoryBrowse = { ...state.memoryBrowse, view, page: 0, total: 0, hasMore: false, items: [] };
  syncMemoryTabs();
  showMemoryList();
  await loadMemoryPage(1);
}

async function setMemoryKind(kind) {
  if (!kind || kind === state.memoryBrowse.kind) return;
  if (!(await confirmDiscardMemoryEdits())) return;
  state.memoryBrowse = { ...state.memoryBrowse, kind, page: 0, total: 0, hasMore: false, items: [] };
  syncMemoryTypeTabs();
  showMemoryList();
  await loadMemoryPage(1);
}

async function setMemoryScope(scope) {
  if (!scope || scope === state.memoryBrowse.scope) return;
  if (!(await confirmDiscardMemoryEdits())) return;
  state.memoryBrowse = { ...state.memoryBrowse, scope, page: 0, total: 0, hasMore: false, items: [] };
  syncMemoryScopeTabs();
  showMemoryList();
  await loadMemoryPage(1);
}

function syncMemoryTabs() {
  el("memoryViewTabs").querySelectorAll("[data-memory-view]").forEach((button) => {
    button.classList.toggle("active", button.dataset.memoryView === state.memoryBrowse.view);
  });
}

function syncMemoryTypeTabs() {
  el("memoryTypeTabs").querySelectorAll("[data-memory-kind]").forEach((button) => {
    button.classList.toggle("active", button.dataset.memoryKind === state.memoryBrowse.kind);
  });
}

function syncMemoryScopeTabs() {
  const tabs = el("memoryScopeTabs");
  tabs.classList.toggle("hidden", !state.memoryBrowse.shared);
  tabs.querySelectorAll("[data-memory-scope]").forEach((button) => {
    const active = button.dataset.memoryScope === state.memoryBrowse.scope;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
}

function showMemoryList() {
  state.memoryDetailId = "";
  state.memoryBaselines = {};
  el("memoryViewTabs").classList.remove("hidden");
  el("memoryTypeTabs").classList.remove("hidden");
  syncMemoryScopeTabs();
  el("memoryDetail").classList.add("hidden");
  el("memoryDetail").innerHTML = "";
  el("memoriesBody").classList.remove("hidden");
  renderMemoryList();
}

function showAddMemoryForm() {
  state.memoryDetailId = "__add__";
  state.memoryBaselines = { new: memoryBaseline(defaultMemoryDraft()) };
  el("memoryViewTabs").classList.add("hidden");
  el("memoryTypeTabs").classList.add("hidden");
  el("memoryScopeTabs").classList.add("hidden");
  el("memoryDetail").classList.remove("hidden");
  el("memoriesBody").classList.add("hidden");
  el("memoryLoadMoreBtn").classList.add("hidden");
  el("memoriesSubtitle").textContent = "Add a new fact memory.";
  el("memoryDetail").innerHTML = `
    <button class="memory-back-btn" type="button">&larr; Back to memories</button>
    <div class="memory-detail-head">
      <h3>Add Memory</h3>
      <span>Fact / user-defined</span>
    </div>
    <div class="memory-versions">
      ${renderMemoryEditor(defaultMemoryDraft(), true, "", "add")}
    </div>`;
  el("memoryDetail").querySelector(".memory-back-btn").addEventListener("click", () => { void cancelAddMemory(); });
  wireMemoryEditorEvents(el("memoryDetail"));
  setMemoryNotice("Write a fact, correction, or useful continuity note, then add it.");
}

async function loadMemoryPage(page) {
  if (!state.current || state.current.name === "__base__") return;
  if (page === 1) {
    el("memoriesBody").innerHTML = `<div class="memory-empty">Loading memories...</div>`;
    el("memoryLoadMoreBtn").classList.add("hidden");
  }
  const result = await api().list_memories(
    state.current.name,
    state.memoryBrowse.view,
    state.memoryBrowse.kind,
    page,
    state.memoryBrowse.pageSize,
    state.memoryBrowse.scope
  );
  if (!result.ok) {
    el("memoriesSubtitle").textContent = "Could not read memories.";
    el("memoriesBody").innerHTML = `<div class="memory-empty">${escapeHtml(result.error || "Memory browse unavailable.")}</div>`;
    return;
  }
  state.memoryBrowse.page = result.page || page;
  state.memoryBrowse.total = result.total || 0;
  state.memoryBrowse.hasMore = Boolean(result.has_more);
  state.memoryBrowse.shared = Boolean(result.shared);
  if (!state.memoryBrowse.shared) state.memoryBrowse.scope = "all";
  state.memoryBrowse.items = page === 1
    ? (result.items || [])
    : state.memoryBrowse.items.concat(result.items || []);
  syncMemoryScopeTabs();
  renderMemoryList(result.db_path || "");
}

function renderMemoryList(dbPath = "") {
  const browse = state.memoryBrowse;
  const viewLabel = browse.view === "archived" ? "Archived" : "Active";
  const kindLabel = humanizeMemoryKind(browse.kind);
  const scopeLabel = browse.shared && browse.scope === "personal" ? ` / ${memoryResidentLabel(state.current?.name)} only` : "";
  el("memoriesSubtitle").textContent = `${viewLabel} ${kindLabel.toLowerCase()} / showing ${browse.items.length} of ${browse.total}${browse.shared ? " / shared pool" : ""}${scopeLabel}`;
  if (!browse.items.length) {
    el("memoriesBody").innerHTML = `
      <div class="memory-empty">
        <strong>No ${browse.view} ${kindLabel.toLowerCase()} found.</strong>
        <span>${escapeHtml(emptyMemoryHint(browse.view, browse.kind))}</span>
      </div>`;
    el("memoryLoadMoreBtn").classList.add("hidden");
    return;
  }
  el("memoriesBody").innerHTML = browse.items.map(renderMemoryCard).join("");
  el("memoriesBody").querySelectorAll(".memory-card").forEach((card) => {
    card.addEventListener("click", () => { void openMemoryDetail(card.dataset.memoryId); });
  });
  const loadMore = el("memoryLoadMoreBtn");
  loadMore.classList.toggle("hidden", !browse.hasMore);
  loadMore.textContent = `Load More (${browse.items.length}/${browse.total})`;
  loadMore.dataset.dbPath = dbPath;
}

function renderMemoryCard(memory) {
  const status = memory.status || "legacy";
  const tags = (memory.tags || []).slice(0, 4).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
  const history = memory.has_history
    ? `<span class="memory-history-pill">${escapeHtml(memory.version_count)} versions</span>`
    : "";
  const resident = renderMemoryResidentBadge(memory);
  const badges = [
    memory.type,
    status,
    memory.confidence,
    memory.source,
    memory.time_sensitive ? "time-sensitive" : "",
  ].filter(Boolean);
  return `
    <button class="memory-card ${status === "archived" ? "archived" : ""}" type="button" data-memory-id="${escapeHtml(memory.id)}">
      <div class="memory-card-head">
        <strong>#${escapeHtml(memory.id)}</strong>
        <span>${escapeHtml(memory.date_display || "unknown")} / ${escapeHtml(memory.age_label || "unknown age")}</span>
        ${resident}
        ${history}
      </div>
      <p>${escapeHtml(memory.preview || memory.text || "")}</p>
      <div class="memory-card-foot">
        <div class="memory-tags">${tags || "<span>untagged</span>"}</div>
        <div class="memory-badges">${badges.map((badge) => `<span>${escapeHtml(humanizeMemoryBadge(badge))}</span>`).join("")}</div>
      </div>
    </button>`;
}

async function openMemoryDetail(memoryId, force = false) {
  if (!state.current || !memoryId) return;
  if (!force && state.memoryDetailId && state.memoryDetailId !== String(memoryId) && !(await confirmDiscardMemoryEdits())) return;
  state.memoryDetailId = String(memoryId);
  state.memoryBaselines = {};
  el("memoryDetail").classList.remove("hidden");
  el("memoriesBody").classList.add("hidden");
  el("memoryLoadMoreBtn").classList.add("hidden");
  el("memoryDetail").innerHTML = `<div class="memory-empty">Loading memory #${escapeHtml(memoryId)}...</div>`;

  const result = await api().get_memory_detail(state.current.name, memoryId);
  if (!result.ok) {
    el("memoryDetail").innerHTML = `<div class="memory-empty">${escapeHtml(result.error || "Memory unavailable.")}</div>`;
    return;
  }
  const versions = result.versions || [];
  versions.forEach((memory) => {
    if (memoryIsEditable(memory)) state.memoryBaselines[String(memory.id)] = memoryBaseline(memory);
  });
  el("memoryDetail").innerHTML = `
    <button class="memory-back-btn" type="button">&larr; Back to memories</button>
    <div class="memory-detail-head">
      <h3>Memory #${escapeHtml(result.current_id || memoryId)}</h3>
      <span>${versions.length} ${versions.length === 1 ? "version" : "versions"}</span>
    </div>
    <div class="memory-versions">
      ${versions.map((memory, index) => renderMemoryVersion(memory, index === 0)).join("")}
    </div>`;
  el("memoryDetail").querySelector(".memory-back-btn").addEventListener("click", async () => {
    if (await confirmDiscardMemoryEdits()) showMemoryList();
  });
  wireMemoryEditorEvents(el("memoryDetail"));
}

function renderMemoryVersion(memory, current) {
  const sourceNote = renderMemoryDetailSourceNote(memory);
  if (memoryIsEditable(memory)) return renderMemoryEditor(memory, current, sourceNote);
  const tags = (memory.tags || []).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
  return `
    <article class="memory-version ${current ? "current" : ""}">
      <div class="memory-version-head">
        <strong>#${escapeHtml(memory.id)}${current ? " / Current" : ""}</strong>
        <span>${escapeHtml(memory.date_display || "unknown")} / ${escapeHtml(memory.age_label || "unknown age")}</span>
        ${renderMemoryResidentBadge(memory)}
      </div>
      ${sourceNote}
      <p>${escapeHtml(memory.text || "")}</p>
      <div class="memory-tags">${tags || "<span>untagged</span>"}</div>
    </article>`;
}

function renderMemoryEditor(memory, current, sourceNote = "", mode = "edit") {
  const baseline = memoryBaseline(memory);
  const status = selectValue(baseline.status, MEMORY_STATUSES, "current");
  const statusLocked = mode !== "add" && status === "superseded";
  const confidence = selectValue(baseline.confidence, MEMORY_CONFIDENCES, "medium");
  const source = selectValue(baseline.source, MEMORY_SOURCES, "model_extracted");
  const editorId = mode === "add" ? "new" : String(memory.id);
  const title = mode === "add"
    ? "New memory"
    : `#${escapeHtml(memory.id)}${current ? " / Current" : ""}`;
  const meta = mode === "add"
    ? "Fact / human-defined"
    : `${escapeHtml(memory.date_display || "unknown")} / ${escapeHtml(memory.age_label || "unknown age")}`;
  return `
    <article class="memory-version memory-editor-card ${current ? "current" : ""}">
      <div class="memory-version-head">
        <strong>${title}</strong>
        <span>${meta}</span>
        ${mode === "add" ? "" : renderMemoryResidentBadge(memory)}
      </div>
      ${sourceNote}
      <div id="memoryEditor-${escapeHtml(editorId)}" class="memory-editor-grid" data-memory-editor="${escapeHtml(editorId)}">
        <label class="memory-editor-field wide" title="The fact, correction, or continuity note Pulse should remember.">
          <span>Memory</span>
          <textarea data-field="text" rows="8">${escapeHtml(baseline.text)}</textarea>
        </label>
        <label class="memory-editor-field" title="Comma-separated labels used for filtering, search hints, and context organization.">
          <span>Tags</span>
          <input data-field="tags" type="text" value="${escapeHtml(baseline.tags)}" placeholder="comma, separated, tags">
        </label>
        <label class="memory-editor-field" title="1-10. Higher means more likely to be surfaced in context and search.">
          <span>Importance</span>
          <input data-field="importance" type="number" min="1" max="10" value="${escapeHtml(baseline.importance)}">
        </label>
        <label class="memory-editor-field" title="Optional expiry date for time-sensitive memories. Blank means no expiry.">
          <span>Valid Until</span>
          <input data-field="valid_until" type="text" value="${escapeHtml(baseline.valid_until)}" placeholder="YYYY-MM-DD (optional)">
        </label>
        <label class="memory-editor-check" title="Marks this memory as something that may go stale and should be verified later.">
          <span>Time-sensitive</span>
          <div class="memory-editor-check-box">
            <input data-field="time_sensitive" type="checkbox" ${baseline.time_sensitive ? "checked" : ""}>
          </div>
        </label>
        ${mode === "add" ? `
        <label class="memory-editor-field" title="When this memory became true or happened. Blank uses the current date and time.">
          <span>Memory Date</span>
          <input data-field="date" type="text" value="${escapeHtml(baseline.date)}" placeholder="YYYY-MM-DD (blank = now)">
        </label>` : ""}
        ${mode === "add" ? `
        <div class="memory-editor-submit-cell">
          <button class="modal-btn secondary" type="button" data-memory-add>Add Memory</button>
        </div>` : ""}
        ${mode === "add" ? "" : `
        <details class="memory-editor-advanced">
          <summary>Advanced classification</summary>
          <div class="memory-editor-grid advanced-grid">
        <label class="memory-editor-field" title="How this memory should behave now. Superseded is engine-managed.">
          <span>Status</span>
          <select data-field="status"${statusLocked ? ' disabled title="Superseding is engine-managed and set automatically."' : ""}>${renderOptions(statusLocked ? MEMORY_STATUSES : MEMORY_USER_STATUSES, status)}</select>
        </label>
        <label class="memory-editor-field" title="How certain this memory is. Low confidence is shown to the companion as a caution.">
          <span>Confidence</span>
          <select data-field="confidence">${renderOptions(MEMORY_CONFIDENCES, confidence)}</select>
        </label>
        <label class="memory-editor-field" title="Where this memory came from: human, model, import, or Pulse system.">
          <span>Source</span>
          <select data-field="source">${renderOptions(MEMORY_SOURCES, source)}</select>
        </label>
          </div>
        </details>`}
      </div>
      ${mode === "add" ? "" : `
      <div class="memory-editor-actions">
        <button class="modal-btn secondary" type="button" data-memory-save="${escapeHtml(memory.id)}">Save Memory</button>
        <button class="modal-btn danger" type="button" data-memory-delete="${escapeHtml(memory.id)}">Delete</button>
      </div>`}
    </article>`;
}

function wireMemoryEditorEvents(root) {
  root.querySelectorAll("[data-memory-save]").forEach((button) => {
    button.addEventListener("click", () => { void saveMemoryEditor(button.dataset.memorySave); });
  });
  root.querySelectorAll("[data-memory-delete]").forEach((button) => {
    button.addEventListener("click", () => { void deleteMemoryFromEditor(button.dataset.memoryDelete); });
  });
  root.querySelectorAll("[data-memory-add]").forEach((button) => {
    button.addEventListener("click", addMemoryFromEditor);
  });
  root.querySelectorAll("[data-memory-editor]").forEach((editor) => {
    editor.addEventListener("input", () => syncMemoryEditorDirty(editor.dataset.memoryEditor));
    editor.addEventListener("change", () => syncMemoryEditorDirty(editor.dataset.memoryEditor));
  });
}

function memoryIsEditable(memory) {
  return memory && memory.type !== "journal" && memory.type !== "session_log";
}

function memoryBaseline(memory) {
  return {
    text: memory.text || "",
    tags: (memory.tags || []).join(", "),
    importance: memory.importance === undefined || memory.importance === null ? "" : String(memory.importance),
    status: selectValue(memory.status, MEMORY_STATUSES, "current"),
    confidence: selectValue(memory.confidence, MEMORY_CONFIDENCES, "medium"),
    source: selectValue(memory.source, MEMORY_SOURCES, "model_extracted"),
    date: memory.date_edit || "",
    valid_until: memory.valid_until || "",
    time_sensitive: Boolean(memory.time_sensitive),
  };
}

function defaultMemoryDraft() {
  return {
    id: "new",
    text: "",
    tags: [],
    type: "fact",
    importance: 5,
    status: "current",
    confidence: "medium",
    source: "user_defined",
    date_edit: "",
    valid_until: "",
    time_sensitive: false,
  };
}

function memoryCurrentValues(memoryId) {
  const editor = el(`memoryEditor-${memoryId}`);
  if (!editor) return {};
  return {
    text: editor.querySelector('[data-field="text"]').value,
    tags: editor.querySelector('[data-field="tags"]').value,
    importance: editor.querySelector('[data-field="importance"]').value,
    date: editor.querySelector('[data-field="date"]')?.value || "",
    status: editor.querySelector('[data-field="status"]')?.value || "current",
    confidence: editor.querySelector('[data-field="confidence"]')?.value || "medium",
    source: editor.querySelector('[data-field="source"]')?.value || "user_defined",
    valid_until: editor.querySelector('[data-field="valid_until"]').value,
    time_sensitive: editor.querySelector('[data-field="time_sensitive"]').checked,
  };
}

function buildMemoryChanges(memoryId) {
  const baseline = state.memoryBaselines[String(memoryId)] || {};
  const current = memoryCurrentValues(memoryId);
  const changes = {};
  Object.keys(current).forEach((key) => {
    if (current[key] !== baseline[key]) changes[key] = current[key];
  });
  return changes;
}

function syncMemoryEditorDirty(memoryId) {
  const editor = el(`memoryEditor-${memoryId}`);
  if (!editor) return;
  editor.classList.toggle("dirty", Object.keys(buildMemoryChanges(memoryId)).length > 0);
}

function memoryIsDirty() {
  return Object.keys(state.memoryBaselines || {}).some((memoryId) => Object.keys(buildMemoryChanges(memoryId)).length > 0);
}

async function confirmDiscardMemoryEdits() {
  if (!memoryIsDirty()) return true;
  return showConfirm(
    state.memoryDetailId === "__add__" ? "Discard new memory?" : "Discard unsaved memory edits?",
    state.memoryDetailId === "__add__"
      ? "This new memory has unsaved content. Leaving this view will discard it."
      : "You have unsaved memory changes. Leaving this view will discard them.",
    "Discard",
    "secondary"
  );
}

async function addMemoryFromEditor() {
  if (!state.current) return;
  const fields = memoryCurrentValues("new");
  if (!text(fields.text).trim()) {
    setMemoryNotice("Memory text is required before adding.");
    return;
  }
  const result = await api().add_memory(state.current.name, fields);
  if (!result.ok) {
    setMemoryNotice(result.error || "Could not add memory.", state.memoryUndoStamp);
    return;
  }
  state.memoryUndoStamp = result.undo_stamp || "";
  const memoryId = result.memory_id || result.memory?.current_id || "new";
  showAddMemoryForm();
  setMemoryNotice(
    result.running
      ? `Memory #${memoryId} added. Running persona will see it after the next memory search.`
      : `Memory #${memoryId} added. Its embedding will be repaired when the persona starts or searches memory.`,
    state.memoryUndoStamp
  );
}

async function cancelAddMemory() {
  if (!(await confirmDiscardMemoryEdits())) return;
  showMemoryList();
  await loadMemoryPage(1);
}

async function saveMemoryEditor(memoryId) {
  if (!state.current || !memoryId) return;
  const changes = buildMemoryChanges(memoryId);
  if (!Object.keys(changes).length) {
    setMemoryNotice("No memory changes to save.", state.memoryUndoStamp);
    return;
  }
  const result = await api().update_memory(state.current.name, Number(memoryId), changes);
  if (!result.ok) {
    setMemoryNotice(result.error || "Could not update memory.", state.memoryUndoStamp);
    return;
  }
  if (!result.changed) {
    setMemoryNotice("No memory changes to save.", state.memoryUndoStamp);
    return;
  }
  state.memoryUndoStamp = result.undo_stamp || "";
  const detailId = state.memoryDetailId || memoryId;
  await openMemoryDetail(detailId, true);
  setMemoryNotice(
    result.running
      ? "Memory saved. Running persona will pick up the updated embedding after the next search or restart."
      : "Memory saved. Embedding will be repaired when the persona starts or searches memory.",
    state.memoryUndoStamp
  );
}

async function deleteMemoryFromEditor(memoryId) {
  if (!state.current || !memoryId) return;
  const ok = await showConfirm(
    `Delete memory #${memoryId}?`,
    "This removes the selected memory row. A one-level undo snapshot will be created first.",
    "Delete",
    "danger"
  );
  if (!ok) return;
  const result = await api().delete_memory(state.current.name, Number(memoryId));
  if (!result.ok) {
    setMemoryNotice(result.error || "Could not delete memory.", state.memoryUndoStamp);
    return;
  }
  state.memoryUndoStamp = result.undo_stamp || "";
  showMemoryList();
  await loadMemoryPage(1);
  setMemoryNotice(`Memory #${memoryId} deleted.`, state.memoryUndoStamp);
}

async function undoMemoryDbEdit() {
  if (!state.current || !state.memoryUndoStamp) return;
  const stamp = state.memoryUndoStamp;
  const result = await api().restore_db_before_image(state.current.name, stamp);
  if (!result.ok) {
    setMemoryNotice(result.error || "Could not undo memory edit.", stamp);
    return;
  }
  state.memoryUndoStamp = "";
  if (state.memoryDetailId === "__add__") {
    showAddMemoryForm();
  } else if (state.memoryDetailId) {
    await openMemoryDetail(state.memoryDetailId);
  } else {
    await loadMemoryPage(1);
  }
  setMemoryNotice("Memory edit undone.");
}

function setMemoryNotice(message, undoStamp = "") {
  setEditorNotice("memoryNotice", message || "Select a memory to review or edit. Journal index memories are edited from Journal.", undoStamp, undoMemoryDbEdit);
}

function setEditorNotice(noticeId, message, undoStamp = "", undoHandler = null) {
  const notice = el(noticeId);
  if (!notice) return;
  notice.innerHTML = `
    <span>${escapeHtml(message || "")}</span>
    ${undoStamp ? `<button class="notice-undo-btn" type="button">Undo</button>` : ""}`;
  const button = notice.querySelector(".notice-undo-btn");
  if (button && undoHandler) button.addEventListener("click", () => { void undoHandler(); });
}

function renderOptions(values, selected) {
  return values.map((value) => {
    const active = value === selected ? "selected" : "";
    return `<option value="${escapeHtml(value)}" ${active}>${escapeHtml(humanizeMemoryBadge(value))}</option>`;
  }).join("");
}

function selectValue(value, allowed, fallback) {
  const candidate = text(value);
  return allowed.includes(candidate) ? candidate : fallback;
}

function renderMemoryDetailSourceNote(memory) {
  if (memory.detail_source === "journal_entry") {
    return `
      <div class="memory-source-note">
        <strong>Journal index memory</strong>
        <span>You clicked memory #${escapeHtml(memory.id)}, which points to ${escapeHtml(memory.journal_file || "a journal entry")}. Showing the linked journal entry content below.</span>
      </div>`;
  }
  if (memory.type === "journal") {
    return `
      <div class="memory-source-note">
        <strong>Journal index memory</strong>
        <span>This memory is a searchable pointer to ${escapeHtml(memory.journal_file || "a journal entry")}. The linked journal entry was not found, so this is the stored memory preview.</span>
      </div>`;
  }
  if (memory.type === "session_log") {
    return `
      <div class="memory-source-note">
        <strong>Chat summary</strong>
        <span>This is a historical conversation summary used for orientation. It is not a raw chat log.</span>
      </div>`;
  }
  return "";
}

function humanizeMemoryBadge(value) {
  if (value === "user_defined") return "Human Defined";
  return text(value)
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function memoryResidentLabel(residentId) {
  const normalized = text(residentId).trim().toLowerCase();
  const persona = state.personas.find((item) => text(item?.name).trim().toLowerCase() === normalized);
  return persona?.display_name || humanizeMemoryBadge(normalized);
}

function renderMemoryResidentBadge(memory) {
  if (!state.memoryBrowse.shared || !memory?.resident_id) return "";
  const label = memoryResidentLabel(memory.resident_id);
  return `<span class="memory-resident-pill" title="Attributed to ${escapeHtml(label)}">${escapeHtml(label)}</span>`;
}

function humanizeMemoryKind(kind) {
  return {
    all: "Memories",
    fact: "Facts",
    journal: "Journal index",
    session_log: "Chat summaries",
  }[kind] || "Memories";
}

function emptyMemoryHint(view, kind) {
  if (view === "archived") {
    return "Archived memories are kept separate so old or retired context does not mingle with current continuity.";
  }
  if (kind === "journal") return "Journal index memories appear when journal entries create companion-searchable summaries.";
  if (kind === "session_log") return "Chat summaries are historical orientation memories. They are useful, but should be handled carefully.";
  return "Try another filter if you expected to see journal index memories or chat summaries.";
}

async function openJournalDialog() {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  state.journalBrowse = { view: "active", type: "open_thread", page: 0, pageSize: 25, total: 0, hasMore: false, items: [] };
  state.journalDetailId = "";
  state.journalBaseline = {};
  state.journalUndoStamp = "";
  setJournalNotice("Select a journal entry to review or edit. Save keeps this window open.");
  el("journalDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  syncJournalTabs();
  showJournalList();
  await loadJournalPage(1);
}

async function hideJournalDialog() {
  if (!(await confirmDiscardJournalEdits())) return;
  el("journalDialog").classList.add("hidden");
  state.journalDetailId = "";
  state.journalBaseline = {};
  state.journalUndoStamp = "";
  document.body.classList.remove("modal-open");
}

async function setJournalView(view) {
  if (!view || view === state.journalBrowse.view) return;
  if (!(await confirmDiscardJournalEdits())) return;
  state.journalBrowse = { ...state.journalBrowse, view, page: 0, total: 0, hasMore: false, items: [] };
  syncJournalTabs();
  showJournalList();
  await loadJournalPage(1);
}

async function setJournalType(type) {
  if (!type || type === state.journalBrowse.type) return;
  if (!(await confirmDiscardJournalEdits())) return;
  state.journalBrowse = { ...state.journalBrowse, type, page: 0, total: 0, hasMore: false, items: [] };
  syncJournalTabs();
  showJournalList();
  await loadJournalPage(1);
}

function syncJournalTabs() {
  el("journalViewTabs").querySelectorAll("[data-journal-view]").forEach((button) => {
    button.classList.toggle("active", button.dataset.journalView === state.journalBrowse.view);
  });
  el("journalTypeTabs").querySelectorAll("[data-journal-type]").forEach((button) => {
    button.classList.toggle("active", button.dataset.journalType === state.journalBrowse.type);
  });
}

function showJournalList() {
  state.journalDetailId = "";
  state.journalBaseline = {};
  el("journalDetail").classList.add("hidden");
  el("journalDetail").innerHTML = "";
  el("journalBody").classList.remove("hidden");
  renderJournalList();
}

async function loadJournalPage(page) {
  if (!state.current || state.current.name === "__base__") return;
  if (page === 1) {
    el("journalBody").innerHTML = `<div class="memory-empty">Loading journal entries...</div>`;
    el("journalLoadMoreBtn").classList.add("hidden");
  }
  const result = await api().list_journal_entries(
    state.current.name,
    state.journalBrowse.view,
    state.journalBrowse.type,
    page,
    state.journalBrowse.pageSize
  );
  if (!result.ok) {
    el("journalSubtitle").textContent = "Could not read journal entries.";
    el("journalBody").innerHTML = `<div class="memory-empty">${escapeHtml(result.error || "Journal browse unavailable.")}</div>`;
    return;
  }
  state.journalBrowse.page = result.page || page;
  state.journalBrowse.total = result.total || 0;
  state.journalBrowse.hasMore = Boolean(result.has_more);
  state.journalBrowse.shared = Boolean(result.shared);
  state.journalBrowse.items = page === 1
    ? (result.items || [])
    : state.journalBrowse.items.concat(result.items || []);
  renderJournalList();
}

function renderJournalList() {
  const browse = state.journalBrowse;
  const viewLabel = humanizeJournalView(browse.view);
  const typeLabel = humanizeJournalType(browse.type);
  el("journalSubtitle").textContent = `${viewLabel} ${typeLabel.toLowerCase()} / showing ${browse.items.length} of ${browse.total}${browse.shared ? " / shared pool" : ""}`;
  if (!browse.items.length) {
    el("journalBody").innerHTML = `
      <div class="memory-empty">
        <strong>No ${viewLabel.toLowerCase()} ${typeLabel.toLowerCase()} found.</strong>
        <span>${escapeHtml(emptyJournalHint(browse.view, browse.type))}</span>
      </div>`;
    el("journalLoadMoreBtn").classList.add("hidden");
    return;
  }
  el("journalBody").innerHTML = browse.items.map(renderJournalCard).join("");
  el("journalBody").querySelectorAll(".journal-card").forEach((card) => {
    card.addEventListener("click", () => { void openJournalDetail(card.dataset.entryId); });
  });
  const loadMore = el("journalLoadMoreBtn");
  loadMore.classList.toggle("hidden", !browse.hasMore);
  loadMore.textContent = `Load More (${browse.items.length}/${browse.total})`;
}

function renderJournalCard(entry) {
  const tags = (entry.tags || []).slice(0, 4).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
  const badges = [
    entry.entry_type,
    entry.status === "reference" ? "" : entry.status,
    entry.pinned ? "pinned" : "",
  ].filter(Boolean);
  const why = entry.why_preview
    ? `<div class="journal-why">Why: ${escapeHtml(entry.why_preview)}</div>`
    : "";
  return `
    <button class="journal-card memory-card" type="button" data-entry-id="${escapeHtml(entry.id)}">
      <div class="memory-card-head">
        <strong>${escapeHtml(entry.id)}</strong>
        <span>${escapeHtml(entry.date_display || "unknown")} / ${escapeHtml(entry.age_label || "unknown age")}</span>
      </div>
      <h3>${escapeHtml(entry.title || "Untitled entry")}</h3>
      <p>${escapeHtml(entry.preview || "")}</p>
      ${why}
      <div class="memory-card-foot">
        <div class="memory-tags">${tags || "<span>untagged</span>"}</div>
        <div class="memory-badges">${badges.map((badge) => `<span>${escapeHtml(humanizeMemoryBadge(badge))}</span>`).join("")}</div>
      </div>
    </button>`;
}

async function openJournalDetail(entryId, force = false) {
  if (!state.current || !entryId) return;
  if (!force && state.journalDetailId && state.journalDetailId !== String(entryId) && !(await confirmDiscardJournalEdits())) return;
  state.journalDetailId = String(entryId);
  state.journalBaseline = {};
  el("journalDetail").classList.remove("hidden");
  el("journalBody").classList.add("hidden");
  el("journalLoadMoreBtn").classList.add("hidden");
  el("journalDetail").innerHTML = `<div class="memory-empty">Loading journal entry ${escapeHtml(entryId)}...</div>`;

  const result = await api().get_journal_entry(state.current.name, entryId);
  if (!result.ok) {
    el("journalDetail").innerHTML = `<div class="memory-empty">${escapeHtml(result.error || "Journal entry unavailable.")}</div>`;
    return;
  }
  const entry = result.entry || {};
  state.journalBaseline = journalBaseline(entry);
  el("journalDetail").innerHTML = `
    <button class="memory-back-btn" type="button">&larr; Back to journal</button>
    ${renderJournalEditor(entry)}`;
  el("journalDetail").querySelector(".memory-back-btn").addEventListener("click", async () => {
    if (await confirmDiscardJournalEdits()) showJournalList();
  });
  el("journalDetail").querySelector("[data-journal-save]").addEventListener("click", saveJournalEditor);
  el("journalDetail").querySelector("[data-journal-delete]").addEventListener("click", deleteJournalFromEditor);
  const editor = el("journalEditor");
  editor.addEventListener("input", syncJournalEditorState);
  editor.addEventListener("change", syncJournalEditorState);
  editor.querySelector('[data-field="entry_type"]').addEventListener("change", syncJournalResolvedField);
  syncJournalResolvedField();
}

function renderJournalEditor(entry) {
  const baseline = journalBaseline(entry);
  const entryType = selectValue(baseline.entry_type, JOURNAL_ENTRY_TYPES, "reflection");
  const tags = (entry.tags || []).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
  return `
    <article class="journal-entry-detail memory-version journal-editor-card">
      <div class="memory-version-head">
        <strong>${escapeHtml(entry.id || "entry")}</strong>
        <span>${escapeHtml(entry.date_display || "unknown")} / ${escapeHtml(entry.age_label || "unknown age")}</span>
      </div>
      <div class="memory-badges journal-detail-badges">
        <span>${escapeHtml(humanizeMemoryBadge(entry.entry_type || "entry"))}</span>
        ${entry.summary_needs_review ? "<span>Summary needs review</span>" : ""}
        ${entry.status === "reference" ? "" : `<span>${escapeHtml(humanizeMemoryBadge(entry.status || "active"))}</span>`}
        ${entry.pinned ? "<span>Pinned</span>" : ""}
      </div>
      <div id="journalEditor" class="memory-editor-grid journal-editor-grid" data-journal-editor="${escapeHtml(entry.id)}">
        <label class="memory-editor-field">
          <span>Title</span>
          <input data-field="title" type="text" value="${escapeHtml(baseline.title)}">
        </label>
        <label class="memory-editor-field">
          <span>Type</span>
          <select data-field="entry_type">${renderOptions(JOURNAL_ENTRY_TYPES, entryType)}</select>
        </label>
        <label class="memory-editor-field">
          <span>Importance</span>
          <input data-field="importance" type="number" min="1" max="10" value="${escapeHtml(baseline.importance)}">
        </label>
        <label class="memory-editor-check">
          <span>Pinned</span>
          <div class="memory-editor-check-box">
            <input data-field="pinned" type="checkbox" ${baseline.pinned ? "checked" : ""}>
          </div>
        </label>
        <label class="memory-editor-check" id="journalResolvedField">
          <span>Resolved</span>
          <div class="memory-editor-check-box">
            <input data-field="resolved" type="checkbox" ${baseline.resolved ? "checked" : ""}>
          </div>
        </label>
        <label class="memory-editor-field wide">
          <span>Content</span>
          <textarea data-field="content" rows="10">${escapeHtml(baseline.content)}</textarea>
        </label>
        <label class="memory-editor-field wide">
          <span>Search Summary</span>
          <textarea data-field="search_summary" rows="3">${escapeHtml(baseline.search_summary)}</textarea>
        </label>
        <label class="memory-editor-field wide">
          <span>Why It Mattered</span>
          <textarea data-field="why_it_mattered" rows="3">${escapeHtml(baseline.why_it_mattered)}</textarea>
        </label>
        <label class="memory-editor-field wide">
          <span>Tags</span>
          <input data-field="tags" type="text" value="${escapeHtml(baseline.tags)}" placeholder="comma, separated, tags">
        </label>
      </div>
      <div class="memory-source-note">
        <strong>Search mirror</strong>
        <span>Saving text or summary changes updates the journal's searchable memory mirror and leaves its embedding queued for engine repair.</span>
      </div>
      <div class="memory-tags">${tags || "<span>untagged</span>"}</div>
      <div class="memory-editor-actions">
        <button class="modal-btn secondary" type="button" data-journal-save>Save Entry</button>
        <button class="modal-btn danger" type="button" data-journal-delete>Delete</button>
      </div>
    </article>`;
}

function journalBaseline(entry) {
  return {
    title: entry.title || "",
    entry_type: selectValue(entry.entry_type, JOURNAL_ENTRY_TYPES, "reflection"),
    content: entry.content || "",
    why_it_mattered: entry.why_it_mattered || "",
    search_summary: entry.search_summary || "",
    tags: (entry.tags || []).join(", "),
    importance: entry.importance === undefined || entry.importance === null ? "" : String(entry.importance),
    pinned: Boolean(entry.pinned),
    resolved: Boolean(entry.resolved),
  };
}

function journalCurrentValues() {
  const editor = el("journalEditor");
  if (!editor) return {};
  return {
    title: editor.querySelector('[data-field="title"]').value,
    entry_type: editor.querySelector('[data-field="entry_type"]').value,
    content: editor.querySelector('[data-field="content"]').value,
    why_it_mattered: editor.querySelector('[data-field="why_it_mattered"]').value,
    search_summary: editor.querySelector('[data-field="search_summary"]').value,
    tags: editor.querySelector('[data-field="tags"]').value,
    importance: editor.querySelector('[data-field="importance"]').value,
    pinned: editor.querySelector('[data-field="pinned"]').checked,
    resolved: editor.querySelector('[data-field="resolved"]').checked,
  };
}

function buildJournalChanges() {
  const baseline = state.journalBaseline || {};
  const current = journalCurrentValues();
  const changes = {};
  Object.keys(current).forEach((key) => {
    if (current[key] !== baseline[key]) changes[key] = current[key];
  });
  return changes;
}

function journalIsDirty() {
  return Boolean(state.journalDetailId) && Object.keys(buildJournalChanges()).length > 0;
}

async function confirmDiscardJournalEdits() {
  if (!journalIsDirty()) return true;
  return showConfirm(
    "Discard unsaved journal edits?",
    "You have unsaved journal changes. Leaving this view will discard them.",
    "Discard",
    "secondary"
  );
}

function syncJournalEditorState() {
  const editor = el("journalEditor");
  if (!editor) return;
  editor.classList.toggle("dirty", journalIsDirty());
}

function syncJournalResolvedField() {
  const editor = el("journalEditor");
  if (!editor) return;
  const type = editor.querySelector('[data-field="entry_type"]').value;
  const resolved = editor.querySelector('[data-field="resolved"]');
  const field = el("journalResolvedField");
  const enabled = type === "open_thread" || type === "follow_up";
  resolved.disabled = !enabled;
  field.classList.toggle("disabled", !enabled);
  if (!enabled) resolved.checked = false;
  syncJournalEditorState();
}

async function saveJournalEditor() {
  if (!state.current || !state.journalDetailId) return;
  const changes = buildJournalChanges();
  if (!Object.keys(changes).length) {
    setJournalNotice("No journal changes to save.", state.journalUndoStamp);
    return;
  }
  const result = await api().update_journal_entry(state.current.name, state.journalDetailId, changes);
  if (!result.ok) {
    setJournalNotice(result.error || "Could not update journal entry.", state.journalUndoStamp);
    return;
  }
  if (!result.changed) {
    setJournalNotice("No journal changes to save.", state.journalUndoStamp);
    return;
  }
  state.journalUndoStamp = result.undo_stamp || "";
  const detailId = state.journalDetailId;
  await openJournalDetail(detailId, true);
  setJournalNotice(
    result.running
      ? "Journal entry saved. The running persona may pick up the updated mirror after the next memory search."
      : "Journal entry saved. Its search mirror will be repaired when the persona starts or searches memory.",
    state.journalUndoStamp
  );
}

async function deleteJournalFromEditor() {
  if (!state.current || !state.journalDetailId) return;
  const entryId = state.journalDetailId;
  const ok = await showConfirm(
    `Delete journal entry ${entryId}?`,
    "This removes the journal entry and its linked memory mirror. A one-level undo snapshot will be created first.",
    "Delete",
    "danger"
  );
  if (!ok) return;
  const result = await api().delete_journal_entry(state.current.name, entryId);
  if (!result.ok) {
    setJournalNotice(result.error || "Could not delete journal entry.", state.journalUndoStamp);
    return;
  }
  state.journalUndoStamp = result.undo_stamp || "";
  showJournalList();
  await loadJournalPage(1);
  setJournalNotice(`Journal entry ${entryId} deleted with its linked mirror.`, state.journalUndoStamp);
}

async function undoJournalDbEdit() {
  if (!state.current || !state.journalUndoStamp) return;
  const stamp = state.journalUndoStamp;
  const result = await api().restore_db_before_image(state.current.name, stamp);
  if (!result.ok) {
    setJournalNotice(result.error || "Could not undo journal edit.", stamp);
    return;
  }
  state.journalUndoStamp = "";
  if (state.journalDetailId) {
    await openJournalDetail(state.journalDetailId, true);
  } else {
    await loadJournalPage(1);
  }
  setJournalNotice("Journal edit undone.");
}

function setJournalNotice(message, undoStamp = "") {
  setEditorNotice("journalNotice", message || "Select a journal entry to review or edit. Save keeps this window open.", undoStamp, undoJournalDbEdit);
}

function humanizeJournalView(view) {
  return {
    active: "Active",
    resolved: "Resolved",
    all: "All",
  }[view] || "Active";
}

function humanizeJournalType(type) {
  return {
    all: "Entries",
    event: "Events",
    preference: "Preferences",
    topic: "Topics",
    tone: "Tone notes",
    open_thread: "Open threads",
    follow_up: "Follow-ups",
    reflection: "Reflections",
  }[type] || "Entries";
}

function emptyJournalHint(view, type) {
  if (view === "resolved") return "Resolved entries are completed follow-ups or closed threads. Active entries stay in the main view.";
  if (type === "open_thread") return "Open threads are unresolved topics the companion may want to return to.";
  if (type === "follow_up") return "Follow-ups appear when the companion writes down something to check later.";
  return "Try another type filter, or check All if you expected older journal context.";
}

async function openCoreDialog(anchorId) {
  if (!state.current || state.current.name === "__base__") {
    setNotice("Choose a persona first.", "warning", NOTICE_WARNING_MS);
    return;
  }
  setCoreNotice("");
  state.currentCoreAnchor = null;
  state.coreBaseline = {};
  el("coreDialog").classList.remove("hidden");
  document.body.classList.add("modal-open");
  el("coreTitle").textContent = coreAnchorLabel(anchorId);
  el("coreSubtitle").textContent = "Loading journal identity anchor...";
  el("coreBody").innerHTML = `<div class="memory-empty">Loading ${escapeHtml(coreAnchorLabel(anchorId).toLowerCase())}...</div>`;

  const result = await api().get_core_anchor(state.current.name, anchorId);
  if (!result.ok) {
    el("coreSubtitle").textContent = "Could not read core anchor.";
    el("coreBody").innerHTML = `<div class="memory-empty">${escapeHtml(result.error || "Core anchor unavailable.")}</div>`;
    return;
  }
  renderCoreAnchor(result.anchor || {}, "Edit pinned identity context, then save. Changes apply on the persona's next turn or heartbeat.");
}

function hideCoreDialog() {
  el("coreDialog").classList.add("hidden");
  setCoreNotice("");
  state.currentCoreAnchor = null;
  state.coreBaseline = {};
  document.body.classList.remove("modal-open");
}

async function closeCoreDialog() {
  if (coreIsDirty()) {
    const ok = await showConfirm(
      "Discard unsaved core edits?",
      "You have unsaved changes to this core anchor. Closing now will discard them.",
      "Discard",
      "secondary"
    );
    if (!ok) return;
  }
  hideCoreDialog();
}

function renderCoreAnchor(anchor, notice = "") {
  state.currentCoreAnchor = anchor;
  setCoreNotice(notice);
  el("coreTitle").textContent = anchor.title || coreAnchorLabel(anchor.id);
  el("coreSubtitle").textContent = `${anchor.id || "anchor"} / journal identity anchor / updated ${anchor.last_updated_display || "unknown"}`;
  const sections = coreEditableSections(anchor);
  state.coreBaseline = {};
  sections.forEach((section) => {
    state.coreBaseline[section.key] = section.value || "";
  });
  el("coreBody").innerHTML = `
    <div class="core-editor-sections">
      ${sections.map(renderCoreEditorSection).join("")}
    </div>`;
}

function coreCurrentValues() {
  const values = {};
  el("coreBody").querySelectorAll("[data-core-section]").forEach((input) => {
    values[input.dataset.coreSection] = input.value;
  });
  return values;
}

function coreIsDirty() {
  if (!state.currentCoreAnchor) return false;
  const baseline = state.coreBaseline || {};
  const current = coreCurrentValues();
  const keys = new Set([...Object.keys(baseline), ...Object.keys(current)]);
  for (const key of keys) {
    if ((baseline[key] || "") !== (current[key] || "")) return true;
  }
  return false;
}

function renderCoreEditorSection(section) {
  return `
    <label class="core-editor-section">
      <span>${escapeHtml(section.label || section.key || "Section")}</span>
      <textarea data-core-section="${escapeHtml(section.key)}" rows="5">${escapeHtml(section.value || "")}</textarea>
    </label>`;
}

async function saveCoreAnchor() {
  const anchor = state.currentCoreAnchor;
  if (!anchor || !state.current) return;
  const sections = coreCurrentValues();
  const result = await api().set_core_anchor(state.current.name, anchor.id, sections);
  if (!result.ok) {
    setCoreLocalNotice(result.error || "Could not update core anchor.");
    return;
  }
  if (!result.changed) {
    setCoreLocalNotice("No core anchor changes to save.");
    return;
  }
  const updatedAnchor = result.anchor || anchor;
  const message = result.running
    ? "Core anchor updated. Running persona may pick it up on the next turn or heartbeat."
    : "Core anchor updated.";
  renderCoreAnchor(updatedAnchor, message);
  setCoreAnchorIndicator(updatedAnchor.id, !updatedAnchor.empty);
}

function setCoreLocalNotice(message) {
  setCoreNotice(message);
}

function setCoreNotice(message) {
  const notice = el("coreNotice");
  if (!notice) return;
  notice.textContent = message || "";
  notice.classList.toggle("hidden", !message);
}

function coreEditableSections(anchor) {
  const sections = Array.isArray(anchor.sections) ? anchor.sections : [];
  return sections.length ? sections : defaultCoreSections(anchor.id);
}

function defaultCoreSections(anchorId) {
  const keys = {
    _self: ["who_i_am", "what_im_like", "my_preferences", "how_i_present_myself", "what_im_working_on", "extra_notes"],
    _user: ["who_they_are", "what_theyre_like", "their_preferences", "how_they_communicate", "extra_notes"],
    _relationship: ["how_we_relate", "our_dynamic", "shared_context", "boundaries_or_norms", "extra_notes"],
  }[anchorId] || ["extra_notes"];
  return keys.map((key) => ({ key, label: coreSectionLabel(key), value: "" }));
}

function coreSectionLabel(key) {
  return {
    what_theyre_like: "What They're Like",
    how_they_communicate: "How They Communicate",
    their_preferences: "Their Preferences",
    who_they_are: "Who They Are",
    what_im_like: "What I'm Like",
    what_im_working_on: "What I'm Working On",
    who_i_am: "Who I Am",
    my_preferences: "My Preferences",
    how_i_present_myself: "How I Present Myself",
    how_we_relate: "How We Relate",
    our_dynamic: "Our Dynamic",
    shared_context: "Shared Context",
    boundaries_or_norms: "Boundaries Or Norms",
    extra_notes: "Extra Notes",
  }[key] || key.replaceAll("_", " ").replace(/\b\w/g, (char) => char.toUpperCase());
}

function setCoreAnchorIndicator(anchorId, hasContent) {
  const button = Array.from(document.querySelectorAll("[data-core-anchor]"))
    .find((candidate) => candidate.dataset.coreAnchor === anchorId);
  if (!button) return;
  button.classList.toggle("has-content", hasContent);
  button.classList.toggle("is-empty", !hasContent);
}

function coreAnchorLabel(anchorId) {
  return {
    _self: "Core Self",
    _user: "Core Human",
    _relationship: "Core Relationship",
  }[anchorId] || "Core Anchor";
}

async function restoreBackup(path) {
  if (!state.current || !path) return;
  hideBackupsDialog();
  const dirtyNote = state.dirty
    ? " Unsaved GUI edits will be discarded."
    : "";
  const ok = await showConfirm(
    "Restore this backup?",
    `This will restore the selected config backup for this persona. A safety backup will be created first.${dirtyNote}`,
    "Restore",
    "secondary"
  );
  if (!ok) return;
  const wasRunning = currentPersonaIsRunning();
  const persona = state.current.name;
  const result = await api().restore_backup(persona, path);
  if (!result.ok) {
    setNotice(result.error || "Restore failed.", "warning");
    return;
  }
  await loadPersona(persona);
  setCanUndo(Boolean(result.changed));
  if (result.changed && wasRunning) {
    setNotice("Restored. Restart the persona for changes to take effect.", "warning", NOTICE_WARNING_MS);
    setFooterNotice("Restart needed: restored changes take effect after restart.");
  } else {
    setNotice(result.changed ? "Restored selected backup." : "Nothing to restore.", "info", NOTICE_INFO_MS);
    setFooterNotice("");
  }
}

function wireSliders() {
  let active = null;

  function pctFromEvent(e, track) {
    const rect = track.getBoundingClientRect();
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
    return Math.min(100, Math.max(0, (x / rect.width) * 100));
  }

  function applySlider(row, pct) {
    const fill = row.querySelector(".slider-fill");
    const handle = row.querySelector(".slider-handle");
    const valEl = row.querySelector(".slider-value");
    fill.style.width = pct + "%";
    handle.style.left = pct + "%";
    const min = parseFloat(row.dataset.min);
    const max = parseFloat(row.dataset.max);
    const fmt = parseInt(row.dataset.fmt, 10);
    const val = min + (pct / 100) * (max - min);
    valEl.textContent = val.toFixed(fmt);
    valEl.classList.remove("default");
  }

  function finishSliderDrag() {
    if (!active) return;
    active = null;
    setDirty(hasEditableChanges());
  }

  document.addEventListener("mousedown", (e) => {
    const track = e.target.closest(".slider-track");
    if (!track) return;
    if (state.current?.name === "__base__") return;
    const row = track.closest(".slider-row");
    if (!row) return;
    active = { row, track };
    applySlider(row, pctFromEvent(e, track));
    e.preventDefault();
  });

  document.addEventListener("mousemove", (e) => {
    if (!active) return;
    applySlider(active.row, pctFromEvent(e, active.track));
  });

  document.addEventListener("mouseup", finishSliderDrag);

  document.addEventListener("touchstart", (e) => {
    const track = e.target.closest(".slider-track");
    if (!track) return;
    if (state.current?.name === "__base__") return;
    const row = track.closest(".slider-row");
    if (!row) return;
    active = { row, track };
    applySlider(row, pctFromEvent(e, track));
  }, { passive: true });

  document.addEventListener("touchmove", (e) => {
    if (!active) return;
    applySlider(active.row, pctFromEvent(e, active.track));
  }, { passive: true });

  document.addEventListener("touchend", finishSliderDrag);

  document.addEventListener("click", (e) => {
    const valEl = e.target.closest(".slider-value");
    if (!valEl || valEl.dataset.editing) return;
    if (state.current?.name === "__base__") return;
    const row = valEl.closest(".slider-row");
    if (!row) return;

    const oldText = valEl.textContent;
    const fmt = parseInt(row.dataset.fmt, 10);
    const min = parseFloat(row.dataset.min);
    const max = parseFloat(row.dataset.max);

    const input = document.createElement("input");
    input.type = "number";
    input.className = "slider-edit";
    input.value = oldText;
    input.step = fmt === 0 ? "1" : "0.01";
    input.min = row.dataset.min;
    input.max = row.dataset.max;
    valEl.replaceWith(input);
    input.focus();
    input.select();

    function commit() {
      const num = parseFloat(input.value);
      const clamped = isNaN(num) ? min : Math.min(max, Math.max(min, num));
      const pct = ((clamped - min) / (max - min)) * 100;

      const span = document.createElement("span");
      span.className = "slider-value";
      span.textContent = clamped.toFixed(fmt);

      const fill = row.querySelector(".slider-fill");
      const handle = row.querySelector(".slider-handle");
      fill.style.width = pct + "%";
      handle.style.left = pct + "%";

      input.replaceWith(span);
      setDirty(hasEditableChanges());
    }

    input.addEventListener("blur", commit);
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); input.blur(); }
      if (ev.key === "Escape") { input.value = oldText; input.blur(); }
    });
  });
}

function showConfirm(title, body, okLabel = "Confirm", okStyle = "danger") {
  return new Promise((resolve) => {
    el("confirmTitle").textContent = title;
    el("confirmBody").innerHTML = body;
    const dialogCard = el("confirmDialog").querySelector(".modal-card");
    const okBtn = el("confirmOk");
    const secondaryBtn = el("confirmSecondary");
    okBtn.textContent = okLabel;
    okBtn.className = "modal-btn " + okStyle;
    secondaryBtn.classList.add("hidden");
    dialogCard.classList.toggle("diff-card", body.includes("diff-block"));
    el("confirmDialog").classList.remove("hidden");
    function cleanup(result) {
      el("confirmDialog").classList.add("hidden");
      dialogCard.classList.remove("diff-card");
      okBtn.replaceWith(okBtn.cloneNode(true));
      secondaryBtn.replaceWith(secondaryBtn.cloneNode(true));
      el("confirmCancel").replaceWith(el("confirmCancel").cloneNode(true));
      resolve(result);
    }
    el("confirmOk").addEventListener("click", () => cleanup(true), { once: true });
    el("confirmCancel").addEventListener("click", () => cleanup(false), { once: true });
    el("confirmDialog").addEventListener("click", (event) => {
      if (confirmBackdropPointerDown && event.target === el("confirmDialog")) cleanup(false);
      confirmBackdropPointerDown = false;
    }, { once: true });
  });
}

function showChoice(title, body, { okLabel, okStyle = "secondary", secondaryLabel, cancelLabel = "Cancel" }) {
  return new Promise((resolve) => {
    el("confirmTitle").textContent = title;
    el("confirmBody").innerHTML = body;
    const dialogCard = el("confirmDialog").querySelector(".modal-card");
    const okBtn = el("confirmOk");
    const secondaryBtn = el("confirmSecondary");
    const cancelBtn = el("confirmCancel");
    okBtn.textContent = okLabel;
    okBtn.className = "modal-btn " + okStyle;
    secondaryBtn.textContent = secondaryLabel;
    secondaryBtn.className = "modal-btn secondary";
    cancelBtn.textContent = cancelLabel;
    dialogCard.classList.toggle("diff-card", body.includes("diff-block"));
    el("confirmDialog").classList.remove("hidden");
    function cleanup(result) {
      el("confirmDialog").classList.add("hidden");
      dialogCard.classList.remove("diff-card");
      okBtn.replaceWith(okBtn.cloneNode(true));
      secondaryBtn.replaceWith(secondaryBtn.cloneNode(true));
      cancelBtn.replaceWith(cancelBtn.cloneNode(true));
      resolve(result);
    }
    el("confirmOk").addEventListener("click", () => cleanup("ok"), { once: true });
    el("confirmSecondary").addEventListener("click", () => cleanup("secondary"), { once: true });
    el("confirmCancel").addEventListener("click", () => cleanup("cancel"), { once: true });
    el("confirmDialog").addEventListener("click", (event) => {
      if (confirmBackdropPointerDown && event.target === el("confirmDialog")) cleanup("cancel");
      confirmBackdropPointerDown = false;
    }, { once: true });
  });
}

function showCloseDialog(personas) {
  const names = personas.map((n) => `<strong>${escapeHtml(n)}</strong>`).join(", ");
  el("closeDialogPersonas").innerHTML = `Pulse is still running for: ${names}`;
  el("closeDialog").classList.remove("hidden");
}

function hideCloseDialog() {
  el("closeDialog").classList.add("hidden");
}

function wireCloseDialog() {
  el("closeCancelBtn").addEventListener("click", hideCloseDialog);
  el("closeKeepBtn").addEventListener("click", async () => {
    hideCloseDialog();
    await api().close_keep_running();
  });
  el("closeStopBtn").addEventListener("click", async () => {
    hideCloseDialog();
    setNotice("Stopping all personas...");
    await api().stop_all_and_close();
  });
}

window.addEventListener("pywebviewready", refreshAll);
window.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  wireSliders();
  wireCloseDialog();
  if (!window.pywebview) refreshAll();
  setInterval(refreshCurrentStatus, 2000);
});
