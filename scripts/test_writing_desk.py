"""Writing desk tests: store, documents skill tools, channel hooks.

Run: python scripts/test_writing_desk.py
"""

import asyncio
import os
import sqlite3
import sys
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace

sys.path.append(os.getcwd())

import numpy as np

from core.desk import AUTOSAVE_KEEP, DeskStore, markdown_to_html, render_reading_copy
from skills.documents import DocumentsSkill


# ── fixtures ────────────────────────────────────────────────

class FakeModel:
    """Bag-of-words embeddings: shared words → high cosine similarity."""
    DIM = 512

    def _vec(self, text):
        v = np.zeros(self.DIM, dtype=np.float32)
        for w in text.lower().split():
            w = "".join(ch for ch in w if ch.isalnum())
            if len(w) > 3:
                v[hash(w) % self.DIM] += 1.0
        return v

    def encode(self, texts):
        if isinstance(texts, str):
            return self._vec(texts)
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.DIM))


def make_skill(tmp: Path, model=None, telegram=True):
    conn = sqlite3.connect(str(tmp / "p.db"))
    conn.row_factory = sqlite3.Row  # like PulseDatabase
    db = SimpleNamespace(conn=conn)
    config = {
        "_db": db,
        "_user_name": "Robin",
        "_persona_name": "Ash",
        "paths": {"database": str(tmp / "p.db")},
        "channels": {"telegram": {"enabled": telegram, "bot_token": "test-token" if telegram else ""}},
    }
    skill = DocumentsSkill(config)
    skill._embedding_model = lambda: model
    return skill


def run(skill, tool, **args):
    return skill.execute(tool, args)


def age_autosaves(skill, minutes=11):
    skill.store.conn.execute(
        "UPDATE desk_versions SET created_at = datetime(created_at, ?) WHERE kind='autosave'",
        (f"-{minutes} minutes",))
    skill.store.conn.commit()


def count_versions(skill, doc_id, kind=None):
    sql = "SELECT COUNT(*) FROM desk_versions WHERE doc_id=?"
    params = [doc_id]
    if kind:
        sql += " AND kind=?"
        params.append(kind)
    return skill.store.conn.execute(sql, params).fetchone()[0]


# ── tests ───────────────────────────────────────────────────

def test_create_open_and_duplicate_titles(tmp):
    s = make_skill(tmp)
    out = run(s, "write_draft", title="The Lighthouse", text="First line.\n\nSecond paragraph.", kind="article")
    assert "Created draft #1" in out, out
    out = run(s, "write_draft", title="the lighthouse", text="again")
    assert "already have" in out and "#1" in out, out
    out = run(s, "open_draft", draft="lighthouse")
    assert "Second paragraph." in out and "[End of draft.]" in out, out
    out = run(s, "write_draft", draft="#1", text="   ")
    assert "left as it is" in out, out


def test_edit_exact_once(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="Salt", text="The sea was grey. The sea was loud.")
    out = run(s, "edit_draft", draft="Salt", old_text="The sea was", new_text="It was")
    assert "appears 2 times" in out, out
    out = run(s, "edit_draft", draft="Salt", old_text="was green", new_text="x")
    assert "No exact match" in out, out
    out = run(s, "edit_draft", draft="Salt", old_text="The sea was loud.", new_text="The sea was loud and close.")
    assert "replaced 1 passage" in out, out
    out = run(s, "edit_draft", draft="Salt", new_text="A new paragraph.")
    assert "appended" in out, out
    body = s.store.get(1)["body"]
    assert body == "The sea was grey. The sea was loud and close.\n\nA new paragraph.", repr(body)
    # trailing-whitespace mismatch fails clearly, no fuzzy match
    out = run(s, "edit_draft", draft="Salt", old_text="A new paragraph. ", new_text="x")
    assert "No exact match" in out, out


def test_autosave_coalesce_and_prune(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="Burst", text="v0")
    for i in range(10):
        run(s, "write_draft", draft="#1", text=f"text {i}")
    assert count_versions(s, 1, "autosave") == 1, count_versions(s, 1, "autosave")
    for i in range(AUTOSAVE_KEEP + 5):
        age_autosaves(s)
        run(s, "write_draft", draft="#1", text=f"later {i}")
    assert count_versions(s, 1, "autosave") == AUTOSAVE_KEEP, count_versions(s, 1, "autosave")


def test_versions_save_compare_restore(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="Ending", text="She left.")
    out = run(s, "draft_versions", draft="#1", action="save", label="the quiet ending")
    assert "Kept v1" in out, out
    run(s, "write_draft", draft="#1", text="She stayed.")
    out = run(s, "draft_versions", draft="#1", action="compare", a=1)
    assert "-She left." in out and "+She stayed." in out, out
    out = run(s, "draft_versions", draft="#1", action="restore", a=1)
    assert "Restored v1" in out, out
    assert s.store.get(1)["body"] == "She left."
    # restore is undoable: the replaced text is an autosave
    autosaves = [v for v in s.store.versions(1) if v["kind"] == "autosave"]
    assert any(s.store.version(1, v["number"])["body"] == "She stayed." for v in autosaves)
    out = run(s, "draft_versions", draft="#1")
    assert "kept \"the quiet ending\"" in out, out


def test_title_lookup(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="Night Garden", text="a")
    run(s, "write_draft", title="Night Train", text="b")
    out = run(s, "open_draft", draft="night")
    assert "Several drafts match" in out and "#1" in out and "#2" in out, out
    out = run(s, "open_draft", draft="garden")
    assert "Night Garden" in out, out
    out = run(s, "open_draft", draft="#99")
    assert "No draft matches" in out, out


def test_non_ascii_roundtrip(tmp):
    s = make_skill(tmp)
    text = "Привет, море. 🌊 Ещё одна строка — «кавычки»."
    run(s, "write_draft", title="Море", text=text)
    run(s, "draft_versions", draft="Море", action="save", label="первая")
    ver = s.store.version(1, 1)
    assert ver["body"] == text
    raw = s.store.conn.execute("SELECT body_z FROM desk_versions").fetchone()[0]
    assert zlib.decompress(raw).decode("utf-8") == text
    assert s.store.get(1)["word_count"] == 6, s.store.get(1)["word_count"]


def test_share_and_reply_feedback(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="Letter", text="# Dear you\n\nHello <script>alert(1)</script> **there**.")
    out = run(s, "share_draft", draft="Letter", note="Is the opening too soft?")
    assert "v1" in out and "with Robin" in out, out
    assert s.store.get(1)["status"] == "with_human"
    assert len(s.pending_files) == 1
    item = s.pending_files[0]
    page = item["data"].decode("utf-8")
    assert "<script>" not in page and "&lt;script&gt;" in page, "raw HTML must be escaped"
    assert "<strong>there</strong>" in page and "A note from Ash" in page
    assert item["filename"] == "Letter v1.html", item["filename"]
    assert s.pending_history_lines() == ['📄 Shared "Letter" v1 with Robin']

    # channel records the sent message; a reply to it becomes a note on v1
    s.on_share_sent(item, 555, "123")
    prefix = s.reply_context(555, "Opening is lovely, the ending drags.")
    assert "replying to the draft" in prefix and "v1" in prefix, prefix
    notes = s.store.notes(1)
    assert notes[0]["author"] == "human" and notes[0]["version"] == 1, notes
    assert s.reply_context(999, "unrelated") == ""

    # context line mentions it's with Robin and her note
    ctx = s.get_context()
    assert "with Robin since" in ctx and "Robin's last note" in ctx, ctx

    # editing moves it to revising
    run(s, "edit_draft", draft="#1", new_text="P.S.")
    assert s.store.get(1)["status"] == "revising"

    # editable copy for the 📝 button is the shared text, not the edited one
    md = s.editable_copy(item["version_id"])
    assert md["filename"] == "Letter v1.md" and b"P.S." not in md["data"], md


def test_plain_chat_feedback_note(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="Essay", text="x")
    run(s, "share_draft", draft="Essay")
    out = run(s, "add_draft_note", draft="Essay", text="Robin: cut the second section", from_human=True)
    assert "about v1" in out, out
    out = run(s, "open_draft", draft="Essay")
    assert "Robin on v1" in out, out


def test_import_revision_and_hint(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="The Lighthouse", text="Line one.\nLine two.")
    run(s, "share_draft", draft="#1")
    s.on_share_sent(s.pending_files[0], 700, "1")
    inbox = tmp / "inbox"
    inbox.mkdir(exist_ok=True)
    (inbox / "The Lighthouse v1.md").write_text("Line one.\nLine two, better.\nLine three.", encoding="utf-8")
    hint = s.revision_hint("The Lighthouse v1.md")
    assert "import_revision(draft=\"#1\"" in hint, hint
    assert "import_revision" in s.revision_hint("whatever.md", replied_message_id=700)
    assert s.revision_hint("unrelated.md") == ""
    out = run(s, "import_revision", draft="#1", filename="The Lighthouse v1.md")
    assert "Brought in Robin's edit" in out and "+Line three." in out, out
    doc = s.store.get(1)
    assert doc["body"].endswith("Line three.") and doc["status"] == "revising"
    kinds = [v["kind"] for v in s.store.versions(1)]
    assert "human_edit" in kinds and "autosave" in kinds, kinds


def test_finish_publish_search(tmp):
    s = make_skill(tmp, model=FakeModel())
    long_body = ("Morning coffee notes. " * 40) + "The keeper climbed the spiral stairs every night. " + ("Filler words here. " * 40)
    run(s, "write_draft", title="The Keeper", text=long_body, kind="article")
    out = run(s, "finish_piece", draft="#1", summary="short")
    assert "real summary" in out, out
    out = run(s, "finish_piece", draft="#1",
              summary="An essay about a lighthouse keeper and the loneliness of routine; written after a rainy week.",
              tags="lighthouse,solitude")
    assert "in your library" in out, out
    assert count_versions(s, 1, "autosave") == 0
    assert s.store.conn.execute("SELECT COUNT(*) FROM desk_chunks WHERE doc_id=1").fetchone()[0] > 1

    out = run(s, "mark_published", piece="#1", venue="Substack", url="substack.com/x")
    assert "https://" in out, out
    out = run(s, "mark_published", piece="#1", venue="Substack", url="https://example.substack.com/p/keeper", date="2026-11-30")
    assert "Recorded" in out, out

    # phrase only in the body (not title/summary) still finds it, with the passage
    out = run(s, "search_library", query="spiral stairs")
    assert "The Keeper" in out and "spiral stairs" in out and "Substack" in out, out
    # semantic-ish: shares words with the summary
    out = run(s, "search_library", query="loneliness routine")
    assert "The Keeper" in out, out
    out = run(s, "search_library", query="volcano")
    assert "Nothing in your library" in out, out
    out = run(s, "search_library")
    assert "Your library (1 piece)" in out, out

    # finished pieces leave the desk, show in context counts
    assert "nothing here yet" in run(s, "list_drafts")
    assert "Library: 1 finished piece (1 published)" in s.get_context()


def test_import_to_library(tmp):
    s = make_skill(tmp)
    inbox = tmp / "inbox"
    inbox.mkdir(exist_ok=True)
    (inbox / "old.md").write_text("An older article about tea.", encoding="utf-8")
    out = run(s, "import_to_library", filename="old.md", title="On Tea",
              summary="A short piece about the ritual of tea and slowing down in the afternoon.",
              venue="Substack", url="https://x.substack.com/p/tea", date="2026-03-02")
    assert "Added \"On Tea\"" in out, out
    doc = s.store.get(1)
    assert doc["finished_at"].startswith("2026-03-02") and doc["published_at"] == "2026-03-02"
    out = run(s, "search_library", query="tea")
    assert "On Tea" in out, out


def test_empty_desk_context_is_silent(tmp):
    s = make_skill(tmp)
    assert s.get_context() == ""
    run(s, "write_draft", title="A", text="x")
    run(s, "set_draft_status", draft="A", status="archived")
    assert s.get_context() == ""
    assert "nothing here yet" in run(s, "list_drafts")
    assert "\"A\"" in run(s, "list_drafts", status="archived")


def test_duplicate(tmp):
    s = make_skill(tmp)
    run(s, "write_draft", title="Take One", text="original")
    out = run(s, "duplicate_draft", draft="Take One", new_title="Take Two")
    assert "#2" in out, out
    run(s, "write_draft", draft="#2", text="changed")
    assert s.store.get(1)["body"] == "original" and s.store.get(2)["copied_from"] == 1


def test_markdown_subset():
    html_out = markdown_to_html("## Title\n\nLine one\nLine two\n\n> quoted *soft*\n\n- a\n- b\n\n---\n\n[link](https://x.y/a_b_c) and [bad](javascript:alert(1))")
    assert "<h2>Title</h2>" in html_out
    assert "Line one<br>\nLine two" in html_out
    assert "<blockquote><p>quoted <em>soft</em></p></blockquote>" in html_out
    assert "<ul><li>a</li><li>b</li></ul>" in html_out and "<hr>" in html_out
    assert '<a href="https://x.y/a_b_c">link</a>' in html_out, html_out
    assert '<a href="javascript' not in html_out, html_out
    page = render_reading_copy("T <b>", "body", "v1 · 1 words")
    assert "T &lt;b&gt;" in page and "prefers-color-scheme: dark" in page


def test_telegram_flush(tmp):
    from channels.telegram import TelegramChannel
    s = make_skill(tmp)
    run(s, "write_draft", title="Flush", text="hello")
    run(s, "share_draft", draft="#1")
    sent = []

    async def fake_send(data, filename, caption="", reply_markup=None, retries=3):
        sent.append((filename, caption, reply_markup))
        return SimpleNamespace(message_id=4242)

    registry = SimpleNamespace(get_skill=lambda name: s if name == "documents" else None)
    fake_self = SimpleNamespace(_engine=SimpleNamespace(skill_registry=registry),
                                send_document_bytes=fake_send, chat_id="77")
    n = asyncio.run(TelegramChannel.flush_desk_files(fake_self))
    assert n == 1 and not s.pending_files
    filename, caption, markup = sent[0]
    assert filename == "Flush v1.html" and caption.startswith("📄 Flush — v1")
    assert markup.inline_keyboard[0][0].callback_data.startswith("desk_md:")
    assert s.store.share_for_message(4242)["doc_id"] == 1


def test_documents_skill_store_is_persona_db(tmp):
    """Desks are private: the skill uses _db, never _shared_db."""
    conn = sqlite3.connect(str(tmp / "own.db"))
    shared = sqlite3.connect(str(tmp / "shared.db"))
    skill = DocumentsSkill({"_db": SimpleNamespace(conn=conn), "_shared_db": SimpleNamespace(conn=shared),
                            "paths": {"database": str(tmp / "own.db")}})
    assert skill.store.conn is conn


def test_desk_service_reads_and_writes(tmp):
    from core import desk_service

    db = tmp / "p.db"
    # A DB without a desk reads as empty and isn't modified
    sqlite3.connect(str(db)).close()
    assert desk_service.overview(db) == {"drafts": [], "library": [], "archived": []}
    conn = sqlite3.connect(str(db))
    assert not conn.execute("SELECT name FROM sqlite_master WHERE name='desk_documents'").fetchone()
    conn.close()

    s = make_skill(tmp)  # same p.db
    run(s, "write_draft", title="Lighthouse", text="One.\nTwo.")
    run(s, "add_draft_note", draft="#1", text="next: three")
    run(s, "share_draft", draft="#1")
    run(s, "write_draft", title="Old", text="x")
    run(s, "set_draft_status", draft="Old", status="archived")

    ov = desk_service.overview(db)
    assert [d["title"] for d in ov["drafts"]] == ["Lighthouse"] and len(ov["archived"]) == 1, ov
    d = ov["drafts"][0]
    assert d["last_note"]["text"] == "next: three" and d["last_shared"]["number"] == 1, d

    det = desk_service.detail(db, 1)
    assert det["doc"]["body"] == "One.\nTwo." and det["versions"][0]["kind"] == "shared"

    note = desk_service.add_note(db, 1, "Lovely, but the end drags.")
    assert note["version"] == 1, note
    assert s.store.notes(1)[0]["author"] == "human"

    base = desk_service.detail(db, 1)["doc"]["updated_at"]
    res = desk_service.import_edit(db, 1, "One.\nTwo, better.\nThree.", base)
    assert res["changed"] and not res["conflict"] and res["stats"]["lines_added"] == 2, res
    assert s.store.get(1)["status"] == "revising"
    kinds = [v["kind"] for v in s.store.versions(1)]
    assert kinds.count("human_edit") == 1 and "autosave" in kinds, kinds

    # The companion edits while the human has an older copy open → conflict flagged, still imported
    s.store.update_fields(1, updated_at="2099-01-01 00:00:00")
    res = desk_service.import_edit(db, 1, "Different text.", base)
    assert res["conflict"] and res["changed"], res

    diff = desk_service.diff(db, 1, 1)
    assert diff["to"] == "current text" and "+Different text." in diff["diff"], diff
    try:
        desk_service.import_edit(db, 1, "   ")
        raise AssertionError("empty import should fail")
    except desk_service.DeskError:
        pass
    try:
        desk_service.detail(db, 99)
        raise AssertionError("missing draft should fail")
    except desk_service.DeskError:
        pass


def test_share_without_telegram(tmp):
    """No Telegram: nothing is queued, and the companion is told where the human finds it."""
    s = make_skill(tmp, telegram=False)
    run(s, "write_draft", title="Quiet", text="Some words.")
    out = run(s, "share_draft", draft="Quiet", note="Is the ending too soft?")
    assert "nothing was sent" in out and "Writing Desk" in out and "v1" in out, out
    assert s.pending_files == [] and s.pending_history_lines() == []
    doc = s.store.get(1)
    assert doc["status"] == "with_human"
    assert s.store.versions(1)[0]["kind"] == "shared"
    note = s.store.notes(1)[0]
    assert note["author"] == "self" and note["text"] == "Is the ending too soft?" and note["version"] == 1
    # enabled without a token counts as no Telegram, like pulse.py
    s2 = make_skill(tmp)
    s2.config["channels"]["telegram"]["bot_token"] = ""
    assert DocumentsSkill(s2.config)._telegram is False


def test_delete_and_restore_note(tmp):
    from core import desk_service

    db = tmp / "p.db"
    s = make_skill(tmp)
    run(s, "write_draft", title="Salt", text="one")
    run(s, "share_draft", draft="#1")
    run(s, "add_draft_note", draft="#1", text="his own note")
    desk_service.add_note(db, 1, "my typo'd note")
    notes = desk_service.detail(db, 1)["notes"]
    mine = next(n for n in notes if n["author"] == "human")
    his = next(n for n in notes if n["author"] == "self")

    try:
        desk_service.delete_note(db, 1, his["id"])
        raise AssertionError("the companion's notes must not be deletable")
    except desk_service.DeskError:
        pass

    deleted = desk_service.delete_note(db, 1, mine["id"])["deleted"]
    assert [n["author"] for n in desk_service.detail(db, 1)["notes"]] == ["self"]
    assert desk_service.overview(db)["drafts"][0]["human_notes"] is None

    restored = desk_service.restore_note(db, 1, deleted)
    assert restored["note_id"] == mine["id"], restored
    back = next(n for n in desk_service.detail(db, 1)["notes"] if n["author"] == "human")
    assert back["text"] == "my typo'd note" and back["version"] == 1 and back["created_at"] == mine["created_at"], back

    # restoring twice never overwrites: the second copy gets a fresh id
    again = desk_service.restore_note(db, 1, deleted)
    assert again["note_id"] != mine["id"]
    try:
        desk_service.restore_note(db, 1, {**deleted, "author": "self"})
        raise AssertionError("only human notes can be restored")
    except desk_service.DeskError:
        pass


def test_overview_note_status(tmp):
    """Cards say whether the companion revised the draft since the human's latest note."""
    from core import desk_service

    db = tmp / "p.db"
    s = make_skill(tmp)
    run(s, "write_draft", title="Salt", text="one")
    assert desk_service.overview(db)["drafts"][0]["human_notes"] is None

    def backdate(table, minutes):
        s.store.conn.execute(f"UPDATE {table} SET created_at = datetime(created_at, ?)", (f"-{minutes} minutes",))
        if table == "desk_documents":
            s.store.conn.execute("UPDATE desk_documents SET updated_at = datetime(updated_at, ?)", (f"-{minutes} minutes",))
        s.store.conn.commit()

    backdate("desk_documents", 30)
    desk_service.add_note(db, 1, "first note")
    desk_service.add_note(db, 1, "second note")
    hn = desk_service.overview(db)["drafts"][0]["human_notes"]
    assert hn["count"] == 2 and hn["revised_since"] is False, hn

    backdate("desk_notes", 20)
    run(s, "edit_draft", draft="#1", new_text="two")  # the companion revises
    assert desk_service.overview(db)["drafts"][0]["human_notes"]["revised_since"] is True

    # A fresh note, then the human's own GUI edit: still "not revised yet"
    backdate("desk_documents", 15)
    backdate("desk_versions", 15)
    desk_service.add_note(db, 1, "third note")
    s.store.conn.execute("UPDATE desk_notes SET created_at = datetime(created_at, '-1 minutes') WHERE text='third note'")
    s.store.conn.commit()
    desk_service.import_edit(db, 1, "one\n\ntwo, edited by the human")
    hn = desk_service.overview(db)["drafts"][0]["human_notes"]
    assert hn["count"] == 3 and hn["revised_since"] is False, hn


def test_gui_editor_roundtrip(tmp):
    """PulseAPI's desk methods for a local persona, editor launch stubbed out."""
    from gui.api import PulseAPI

    root = tmp / "root"
    (root / "personas" / "ash").mkdir(parents=True)
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "personas" / "ash" / "persona.yaml").write_text("name: Ash\nuser_name: Robin\n", encoding="utf-8")
    gui = PulseAPI(root)
    opened = []
    gui._open_path = lambda path: opened.append(Path(path))

    db_path = gui._persona_database_path("ash")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    store = DeskStore(conn)
    store.create("Море и маяк", "Первая строка.\nВторая.", "poem")
    conn.close()

    ov = gui.desk_overview("ash")
    assert ov["ok"] and ov["drafts"][0]["title"] == "Море и маяк", ov
    assert not gui.desk_detail("ash", 1)["editing"]

    res = gui.desk_edit_open("ash", 1)
    assert res["ok"] and opened and opened[0].name == "Море и маяк.md", (res, opened)
    assert opened[0].read_text(encoding="utf-8") == "Первая строка.\nВторая."
    assert gui.desk_edit_status("ash", 1)["editing"]["changed"] is False

    # Editors on Windows may add a BOM and CRLF line endings
    opened[0].write_bytes("﻿Первая строка.\r\nВторая, лучше.\r\nТретья.".encode("utf-8"))
    state = gui.desk_edit_status("ash", 1)["editing"]
    assert state["changed"] and state["words_now"] == 5, state

    res = gui.desk_edit_import("ash", 1)
    assert res["ok"] and res["changed"] and res["version"], res
    det = gui.desk_detail("ash", 1)
    assert det["doc"]["body"] == "Первая строка.\nВторая, лучше.\nТретья.", repr(det["doc"]["body"])
    assert det["editing"] is None and not opened[0].exists()

    note = gui.desk_add_note("ash", 1, "Красиво.")
    assert note["ok"], note
    assert gui.desk_add_note("ash", 1, "  ")["ok"] is False
    deleted = gui.desk_delete_note("ash", 1, note["note_id"])
    assert deleted["ok"] and not gui.desk_detail("ash", 1)["notes"], deleted
    assert gui.desk_restore_note("ash", 1, deleted["deleted"])["ok"]
    assert gui.desk_detail("ash", 1)["notes"][0]["text"] == "Красиво."

    # Discard leaves the draft alone
    gui.desk_edit_open("ash", 1)
    opened[-1].write_text("throwaway", encoding="utf-8")
    gui.desk_edit_discard("ash", 1)
    assert gui.desk_detail("ash", 1)["doc"]["body"].startswith("Первая")

    # A persona marked remote while remote mode is off is never edited from its backup copy
    (root / "personas" / "ash" / "remote.json").write_text("{}", encoding="utf-8")
    assert gui.desk_overview("ash")["ok"] is False


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            try:
                if fn.__code__.co_argcount:
                    fn(Path(d))
                else:
                    fn()
                print(f"ok   {name}")
            except Exception as e:
                failed += 1
                print(f"FAIL {name}: {e!r}")
            finally:
                import gc
                gc.collect()  # release sqlite handles before Windows deletes the dir
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
