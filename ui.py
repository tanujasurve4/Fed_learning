import hashlib
import secrets
import smtplib
import time
from email.message import EmailMessage

import bcrypt
import streamlit as st

ICONS = {"Dashboard": "📊", "Upload data": "📤", "My training": "🧠", "Approvals": "✅", "Training": "🔁",
         "Flower results": "🌸", "Ledger": "⛓️", "Event log": "📝", "Prediction": "🩺",
         "Compliance": "🛡️", "My profile": "👤"}

CSS = """<style>
.block-container{max-width:1100px;padding-top:3.5rem}
.hero{background:linear-gradient(120deg,#0f766e,#1d4ed8);color:#fff;padding:1.2rem 1.4rem;border-radius:18px;margin-bottom:1rem}
.hero h2{color:#fff;margin:0;padding:0;font-size:1.5rem}
.hero p{margin:.3rem 0 0;opacity:.9}
[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.25);border-radius:14px;padding:.8rem 1rem}
.stButton button,.stFormSubmitButton button{border-radius:12px;min-height:2.8rem;font-weight:600}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.45rem .6rem;border-radius:10px;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(29,78,216,.12)}
@media(max-width:640px){.block-container{padding-left:.8rem;padding-right:.8rem}.hero h2{font-size:1.15rem}
.stButton button,.stFormSubmitButton button{width:100%}}
</style>"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, text):
    st.markdown(f'<div class="hero"><h2>{title}</h2><p>{text}</p></div>', unsafe_allow_html=True)


def label(page):
    return f"{ICONS.get(page, '•')}  {page}"


def digest(code):
    return hashlib.sha256(code.encode()).hexdigest()


def hashed(password):
    return bcrypt.hashpw(password.encode()[:72], bcrypt.gensalt())


def send_mail(to, code):
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = "Your password reset code", st.secrets["EMAIL_ADDRESS"], to
    msg.set_content(f"Your code is {code}. It is valid for 10 minutes. If you did not ask for it, ignore this email.")
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
        server.login(st.secrets["EMAIL_ADDRESS"], st.secrets["EMAIL_APP_PASSWORD"])
        server.send_message(msg)


def forgot_password(db, stamp):
    users = db["users"]
    with st.expander("🔑 Forgot password?"):
        name = st.text_input("Your username", key="fp_user").strip().lower()
        if st.button("Send code to my email"):
            u = users.find_one({"_id": name})
            if u and u.get("email") and time.time() - u.get("otp_sent", 0) > 60:
                code = f"{secrets.randbelow(10**6):06d}"
                try:
                    send_mail(u["email"], code)
                    users.update_one({"_id": name}, {"$set": {"otp": digest(code), "otp_sent": time.time(), "otp_tries": 0}})
                except Exception:
                    st.error("Email could not be sent. Check the email settings in Secrets.")
                    return
            st.info("If this account has an email, a code was sent. Check Spam too.")
        code = st.text_input("6 digit code", max_chars=6, key="fp_code")
        new = st.text_input("New password (8 or more characters)", type="password", max_chars=50, key="fp_new")
        if st.button("Change password"):
            u = users.find_one({"_id": name})
            if len(new) < 8:
                st.error("Password needs 8 or more characters")
                return
            if not u or "otp" not in u or time.time() - u["otp_sent"] > 600 or u["otp_tries"] >= 5:
                st.error("Code is wrong or expired. Ask for a new code.")
                return
            users.update_one({"_id": name}, {"$inc": {"otp_tries": 1}})
            if not secrets.compare_digest(digest(code), u["otp"]):
                st.error("Code is wrong or expired. Ask for a new code.")
                return
            users.update_one({"_id": name}, {"$set": {"password": hashed(new)}, "$unset": {"otp": "", "otp_tries": ""}})
            db["events"].insert_one({"Time": stamp(), "User": name, "Role": u["role"], "Action": "Reset password by email"})
            st.success("Password changed. Log in with the new password.")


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
    with st.form("email_form"):
        email = st.text_input("Email (used for Forgot password)", u.get("email", "")).strip().lower()
        current = st.text_input("Current password", type="password")
        if st.form_submit_button("Save email"):
            if not bcrypt.checkpw(current.encode()[:72], u["password"]):
                st.error("Current password is wrong")
            elif "@" not in email or "." not in email.split("@")[-1]:
                st.error("Enter a valid email")
            else:
                db["users"].update_one({"_id": name}, {"$set": {"email": email}, "$unset": {"otp": ""}})
                log("Updated email")
                st.success("Email saved")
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
