import html
import json
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Chat", layout="centered")

st.markdown(
    """
    <style>
      /* tighter, quieter sidebar buttons */
      section[data-testid="stSidebar"] button[kind="secondary"] {
          padding: 0.2rem 0.5rem;
          font-size: 0.85rem;
          border: none;
          background: transparent;
          text-align: left;
      }
      section[data-testid="stSidebar"] button[kind="secondary"]:hover {
          background: rgba(128,128,128,0.14);
      }
      div[data-testid="stHorizontalBlock"] { align-items: center; }

      /* Claude-style message layout */
      .msg-user {
          display: flex;
          justify-content: flex-end;
          margin: 1.1rem 0 0.4rem 0;
      }
      .msg-user .bubble {
          background: rgba(128,128,128,0.16);
          border-radius: 14px 14px 3px 14px;
          padding: 0.6rem 0.9rem;
          max-width: 78%;
          white-space: pre-wrap;
          line-height: 1.5;
      }
      .msg-assistant { margin: 0.4rem 0 1.4rem 0; }

      .section-label {
          font-size: 0.72rem;
          opacity: 0.55;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          margin: 0.9rem 0 0.3rem 0;
      }
      .doc-row { padding: 0.3rem 0; line-height: 1.4; }
      .empty-state {
          text-align: center;
          opacity: 0.45;
          padding: 4rem 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def auth_headers():
    return {"Authorization": f"Bearer {st.session_state.token}"}


# ───────────────────────── login gate ─────────────────────────
if "token" not in st.session_state:
    st.title("RAG over documents")
    st.caption("Ask questions about your PDFs and notes.")

    tab_login, tab_register = st.tabs(["Log in", "Register"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in", use_container_width=True)
        if submitted:
            r = requests.post(
                f"{API}/auth/login", data={"username": email, "password": password}
            )
            if r.status_code == 200:
                st.session_state.token = r.json()["access_token"]
                st.session_state.email = email
                st.rerun()
            else:
                st.error("Incorrect email or password")

    with tab_register:
        with st.form("register_form"):
            new_email = st.text_input("Email", key="rg_email")
            new_password = st.text_input(
                "Password", type="password", help="At least 8 characters"
            )
            created = st.form_submit_button("Create account", use_container_width=True)
        if created:
            r = requests.post(
                f"{API}/auth/register",
                json={"email": new_email, "password": new_password},
            )
            if r.status_code == 200:
                st.success("Account created — log in on the other tab.")
            else:
                st.error(r.json().get("detail", r.text))

    st.stop()


# ───────────────────────── session state ─────────────────────────
st.session_state.setdefault("conv_id", None)
st.session_state.setdefault("messages", [])
st.session_state.setdefault("view", "chat")

if "profile" not in st.session_state:
    r = requests.get(f"{API}/auth/me", headers=auth_headers())
    st.session_state.profile = r.json() if r.status_code == 200 else {}


def new_conversation():
    st.session_state.conv_id = None
    st.session_state.messages = []
    st.session_state.view = "chat"


def open_conversation(cid):
    st.session_state.conv_id = cid
    st.session_state.messages = requests.get(
        f"{API}/conversations/{cid}/messages", headers=auth_headers()
    ).json()
    st.session_state.view = "chat"


# ───────────────────────── sidebar ─────────────────────────
with st.sidebar:
    if st.button("New chat", use_container_width=True, type="primary",
                 icon=":material/add:"):
        new_conversation()
        st.rerun()

    if st.button("Documents", use_container_width=True,
                 icon=":material/folder:"):
        st.session_state.view = "documents"
        st.rerun()

    st.divider()

    convs = requests.get(f"{API}/conversations", headers=auth_headers()).json()
    if convs:
        st.markdown("<div class='section-label'>Recent</div>", unsafe_allow_html=True)

    for c in convs:
        active = c["id"] == st.session_state.conv_id
        label = (c["title"] or "Untitled")[:30]
        col_open, col_del = st.columns([8, 1], gap="small")
        if col_open.button(label, key=c["id"], use_container_width=True,
                           type="primary" if active else "secondary"):
            open_conversation(c["id"])
            st.rerun()
        if col_del.button("", key=f"del_{c['id']}", icon=":material/close:",
                          help="Delete conversation"):
            requests.delete(f"{API}/conversations/{c['id']}", headers=auth_headers())
            if st.session_state.conv_id == c["id"]:
                new_conversation()
            st.rerun()


# ───────────────────────── profile header ─────────────────────────
name = st.session_state.email.split("@")[0]
head_l, head_r = st.columns([6, 1], gap="small")
head_l.markdown(f"### {name}")

with head_r.popover("", icon=":material/account_circle:", use_container_width=True):
    st.markdown(f"**{name}**")
    st.caption(st.session_state.email)
    since = st.session_state.profile.get("created_at")
    if since:
        st.caption(f"Member since {since[:10]}")
    st.divider()
    if st.button("Log out", use_container_width=True, icon=":material/logout:"):
        st.session_state.clear()
        st.rerun()


# ───────────────────────── documents view ─────────────────────────
def render_documents():
    st.markdown("#### Documents")

    with st.expander("Upload a document"):
        uploaded = st.file_uploader(
            "PDF, TXT, CSV or DOCX",
            type=["pdf", "txt", "csv", "docx"],
            label_visibility="collapsed",
        )
        if uploaded is not None and st.button("Ingest", type="primary"):
            with st.spinner(f"Ingesting {uploaded.name}..."):
                r = requests.post(
                    f"{API}/documents",
                    files={"file": (uploaded.name, uploaded.getvalue())},
                    headers=auth_headers(),
                    timeout=300,
                )
            if r.status_code == 200:
                d = r.json()
                st.success(f"{d['filename']} — {d['chunk_count']} chunks")
                st.rerun()
            else:
                st.error(f"{r.status_code}: {r.text}")

    docs = requests.get(f"{API}/documents", headers=auth_headers()).json()
    if not docs:
        st.caption("No documents yet.")
        return

    groups = (
        ("Your documents", [d for d in docs if d["is_mine"]]),
        ("Shared with you", [d for d in docs if not d["is_mine"] and not d["is_base"]]),
        ("Available to everyone", [d for d in docs if d["is_base"]]),
    )

    for heading, group in groups:
        if not group:
            continue
        st.markdown(f"<div class='section-label'>{heading}</div>",
                    unsafe_allow_html=True)

        for d in group:
            col_name, col_share, col_del = st.columns([8, 1, 1], gap="small")
            col_name.markdown(
                f"<div class='doc-row'>{html.escape(d['filename'])}"
                f"<span style='opacity:0.45'> &middot; {d['chunk_count']} chunks</span></div>",
                unsafe_allow_html=True,
            )
            if not d["is_mine"]:
                continue

            with col_share.popover("", icon=":material/share:", help="Share"):
                st.markdown(f"**{d['filename']}**")
                with st.form(f"share_{d['id']}", clear_on_submit=True):
                    email = st.text_input(
                        "Email", label_visibility="collapsed",
                        placeholder="colleague@example.com",
                    )
                    sent = st.form_submit_button("Share", use_container_width=True)
                if sent:
                    r = requests.post(
                        f"{API}/documents/{d['id']}/share",
                        json={"email": email},
                        headers=auth_headers(),
                    )
                    if r.status_code == 200:
                        st.success(f"Shared with {email}")
                    else:
                        st.error(r.json().get("detail", r.text))

                shares = requests.get(
                    f"{API}/documents/{d['id']}/shares", headers=auth_headers()
                ).json()
                if shares:
                    st.divider()
                    for s in shares:
                        c1, c2 = st.columns([5, 1], gap="small")
                        c1.caption(s["email"])
                        if c2.button("", key=f"rv_{d['id']}_{s['user_id']}",
                                     icon=":material/close:", help="Revoke"):
                            requests.delete(
                                f"{API}/documents/{d['id']}/share/{s['user_id']}",
                                headers=auth_headers(),
                            )
                            st.rerun()

            if col_del.button("", key=f"docdel_{d['id']}",
                              icon=":material/delete:", help="Delete document"):
                r = requests.delete(f"{API}/documents/{d['id']}",
                                    headers=auth_headers())
                if r.status_code != 200:
                    st.error(f"{r.status_code}: {r.text}")
                else:
                    st.rerun()


# ───────────────────────── chat view ─────────────────────────
def show_sources(sources):
    if not sources:
        return
    with st.expander(f"{len(sources)} sources"):
        for s in sources:
            page = f" - p.{s['page']}" if s.get("page") is not None else ""
            with st.popover(f"{s['file']}{page} — {s['score']:.3f}"):
                st.text(s.get("text", ""))


def render_user_message(text):
    st.markdown(
        f"<div class='msg-user'><div class='bubble'>{html.escape(text)}</div></div>",
        unsafe_allow_html=True,
    )


def stream_answer(conv_id, question):
    """Yields answer text; stashes sources in session state as they arrive."""
    st.session_state.pending_sources = []
    with requests.post(
        f"{API}/conversations/{conv_id}/messages/stream",
        json={"question": question},
        headers=auth_headers(),
        stream=True,
        timeout=300,
    ) as r:
        if r.status_code != 200:
            yield f"**{r.status_code}** — {r.text}"
            return
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "token":
                yield event["text"]
            elif event["type"] == "sources":
                st.session_state.pending_sources = event["sources"]
            elif event["type"] == "done":
                return


def render_chat():
    if not st.session_state.messages:
        st.markdown(
            "<div class='empty-state'>Ask a question about your documents "
            "to get started.</div>",
            unsafe_allow_html=True,
        )

    for m in st.session_state.messages:
        if m["role"] == "user":
            render_user_message(m["content"])
        else:
            st.markdown(m["content"])
            show_sources(m.get("sources"))

    if question := st.chat_input("Ask about your documents"):
        if st.session_state.conv_id is None:
            st.session_state.conv_id = requests.post(
                f"{API}/conversations", headers=auth_headers()
            ).json()["conversation_id"]

        st.session_state.messages.append({"role": "user", "content": question})
        render_user_message(question)

        answer = st.write_stream(stream_answer(st.session_state.conv_id, question))
        sources = st.session_state.get("pending_sources", [])
        show_sources(sources)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        st.rerun()


if st.session_state.view == "documents":
    render_documents()
else:
    render_chat()