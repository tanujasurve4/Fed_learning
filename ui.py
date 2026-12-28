import bcrypt
import streamlit as st

ICONS = {"Dashboard": "📊", "Upload data": "📤", "My training": "🧠", "Approvals": "✅", "Training": "🔁",
         "Flower results": "🌸", "Ledger": "⛓️", "Event log": "📝", "Prediction": "🩺",
         "Compliance": "🛡️", "My profile": "👤"}

CSS = """<style>
.block-container{max-width:1150px;padding:3.5rem 1.5rem 3rem}
.hero{background:linear-gradient(125deg,#4c1d95,#7c3aed 55%,#db2777);color:#fff;padding:1.4rem 1.6rem;border-radius:22px;margin-bottom:1rem}
.hero h2{color:#fff;margin:0;padding:0;font-size:1.6rem}
.hero p{margin:.4rem 0 0;opacity:.92}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.8rem;margin:.5rem 0 1rem}
.card{border:1px solid rgba(128,128,128,.28);border-top:5px solid #8b5cf6;border-radius:16px;padding:.9rem 1rem}
.card small{opacity:.75}.card b{display:block;font-size:1.8rem}
.step{border-left:4px solid #db2777;padding:.35rem .8rem;margin:.5rem 0;border-radius:6px;background:rgba(139,92,246,.10)}
[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.28);border-radius:16px;padding:.8rem 1rem}
.stButton button,.stFormSubmitButton button{border-radius:999px;min-height:2.7rem;font-weight:600}
[data-testid="stForm"]{border-radius:20px}
@media(max-width:640px){.block-container{padding-left:.7rem;padding-right:.7rem}.hero{padding:1rem}.hero h2{font-size:1.2rem}
.card b{font-size:1.4rem}.stButton button,.stFormSubmitButton button{width:100%}}
[data-testid="stSidebar"]{background:#1e1b3a}
[data-testid="stSidebar"] *{color:#f3f1ff}
[data-testid="stSidebar"] .stButton button{width:100%;justify-content:flex-start;border:0;background:transparent;border-radius:12px}
[data-testid="stSidebar"] .stButton button>div{justify-content:flex-start}
[data-testid="stSidebar"] .stButton button:hover{background:rgba(167,139,250,.22)}
[data-testid="stSidebar"] .stButton button[kind="primary"]{background:#7c3aed}
.brand{font-size:1.4rem;font-weight:800;margin-bottom:1rem}
.kicker{font-size:.75rem;font-weight:700;letter-spacing:.18em;opacity:.65}
.stat{display:flex;justify-content:space-between;align-items:flex-start;gap:.5rem}
.icon{font-size:1.2rem;background:rgba(139,92,246,.16);border-radius:50%;padding:.35rem .55rem}
</style>"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, text):
    st.markdown(f'<div class="hero"><h2>{title}</h2><p>{text}</p></div>', unsafe_allow_html=True)


def cards(items):
    body = "".join(f'<div class="card"><small>{n}</small><b>{v}</b><small>{s}</small></div>' for n, v, s in items)
    st.markdown(f'<div class="cards">{body}</div>', unsafe_allow_html=True)


def title(page, text):
    st.markdown(f'<div class="kicker">WORKSPACE</div><h1 style="padding:0">{page}</h1><p>{text}</p>', unsafe_allow_html=True)


def stats(items):
    body = "".join(f'<div class="card stat"><div><small>{n}</small><b>{v}</b><small>{s}</small></div><span class="icon">{i}</span></div>'
                   for i, n, v, s in items)
    st.markdown(f'<div class="cards">{body}</div>', unsafe_allow_html=True)


def go(page):
    st.session_state["page"] = page


def sidebar(pages):
    if st.session_state.get("page") not in pages:
        st.session_state["page"] = pages[0]
    with st.sidebar:
        st.markdown('<div class="brand">✦ SecureFL</div><div class="kicker">WORKSPACE</div>', unsafe_allow_html=True)
        for p in pages:
            if p == "My profile":
                st.markdown('<div class="kicker">GENERAL</div>', unsafe_allow_html=True)
            st.button(label(p), key=f"nav_{p}", on_click=go, args=(p,),
                      type="primary" if st.session_state["page"] == p else "secondary")
    return st.session_state["page"]


def steps(items):
    st.markdown("".join(f'<div class="step">{i}. {t}</div>' for i, t in enumerate(items, 1)), unsafe_allow_html=True)


def label(page):
    return f"{ICONS.get(page, '•')}  {page}"


def hashed(password):
    return bcrypt.hashpw(password.encode()[:72], bcrypt.gensalt())


def forgot_password(db, stamp):
    with st.expander("🔑 Forgot password?"):
        st.caption("Your new password works only after the admin approves it.")
        with st.form("forgot_form", clear_on_submit=True):
            name = st.text_input("Your username").strip().lower()
            new = st.text_input("New password (8 or more characters)", type="password", max_chars=50)
            again = st.text_input("Type the new password again", type="password", max_chars=50)
            if st.form_submit_button("Send request to admin"):
                if len(new) < 8 or new != again:
                    st.error("Use 8 or more characters, and type the same password twice")
                else:
                    db["users"].update_one(
                        {"_id": name, "status": "approved", "reset": {"$exists": False}},
                        {"$set": {"reset": {"password": hashed(new), "time": stamp()}}})
                    st.success("Request noted. Ask the admin to approve it. If it was rejected, send it again.")


def reset_requests(db, log):
    st.subheader("Password reset requests")
    waiting = list(db["users"].find({"reset": {"$exists": True}}))
    if not waiting:
        st.info("No password reset requests.")
    else:
        st.warning("Confirm with the person before you approve.")
    for u in waiting:
        name, yes, no = st.columns([3, 1, 1])
        name.write(f"**{u['_id']}** ({u['role']}), asked at {u['reset']['time']}")
        if yes.button("Approve reset", key=f"reset_yes_{u['_id']}"):
            db["users"].update_one({"_id": u["_id"]}, {"$set": {"password": u["reset"]["password"]}, "$unset": {"reset": ""}})
            log(f"Approved password reset for {u['_id']}")
            st.rerun()
        if no.button("Reject reset", key=f"reset_no_{u['_id']}"):
            db["users"].update_one({"_id": u["_id"]}, {"$unset": {"reset": ""}})
            log(f"Rejected password reset for {u['_id']}")
            st.rerun()


def profile(db, log):
    st.header("My profile")
    name, role = st.session_state["user"], st.session_state["role"]
    u = db["users"].find_one({"_id": name})
    a, b, c = st.columns(3)
    a.metric("Username", name)
    b.metric("Role", role)
    c.metric("Hospital", st.session_state.get("hospital") or (name if role == "Hospital" else "-"))
    if not u:
        st.info("The admin password is changed in Streamlit Secrets.")
        return
    with st.form("password_form", clear_on_submit=True):
        old = st.text_input("Old password", type="password")
        new = st.text_input("New password (8 or more characters)", type="password", max_chars=50)
        if st.form_submit_button("Change password"):
            if not bcrypt.checkpw(old.encode()[:72], u["password"]) or len(new) < 8:
                st.error("Old password is wrong, or the new one is too short")
            else:
                db["users"].update_one({"_id": name}, {"$set": {"password": hashed(new)}})
                log("Changed password")
                st.success("Password changed")


def signature(db):
    s = db["fl_state"].find_one({"_id": "current"}) or {}
    return (s.get("started"), s.get("round"), s.get("status"), db["updates"].count_documents({}))


def live(db):
    """Refresh the page by itself when training moves forward."""
    st.session_state["sig"] = signature(db)

    @st.fragment(run_every="5s")
    def watch():
        if signature(db) != st.session_state["sig"]:
            st.rerun()

    watch()


def progress(db):
    s = db["fl_state"].find_one({"_id": "current"})
    if s:
        done = s["total"] if s["status"] == "finished" else s["round"] - 1
        st.progress(done / s["total"], text=f"Training: {done} of {s['total']} rounds complete")
