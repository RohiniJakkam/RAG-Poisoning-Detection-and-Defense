"""Streamlit authentication screens and administrator account management."""
import streamlit as st

from auth import authenticate_user, create_user, list_users, set_user_active


def render_login() -> dict | None:
    if st.session_state.get("authenticated_user"):
        return st.session_state["authenticated_user"]

    st.markdown("<div style='text-align:center;font-size:3rem'>🛡️</div>", unsafe_allow_html=True)
    st.title("RAG Poisoning Detection & Defense")
    st.caption("Secure access to the retrieval-augmented generation research platform")
    left, center, right = st.columns([1, 1.2, 1])
    with center:
        with st.container(border=True):
            st.subheader("Sign in")
            with st.form("login_form", clear_on_submit=False):
                username = st.text_input("Username", autocomplete="username")
                password = st.text_input("Password", type="password", autocomplete="current-password")
                submitted = st.form_submit_button("Login", type="primary", use_container_width=True)
            if submitted:
                user = authenticate_user(username, password)
                if user:
                    st.session_state["authenticated_user"] = user
                    st.session_state.pop("login_error", None)
                    st.rerun()
                st.error("Login failed. Check your credentials or try again after the account lockout period.")
            st.caption("Accounts are created by an administrator. Public registration is disabled.")
    return None


def render_user_management(current_user: dict) -> None:
    st.subheader("Account management")
    st.write("Administrators can create and deactivate user accounts.")
    with st.expander("Create a user account", expanded=False):
        with st.form("create_user_form", clear_on_submit=True):
            username = st.text_input("Username", key="create_username")
            email = st.text_input("Email", key="create_email")
            password = st.text_input("Temporary password (12+ characters)", type="password", key="create_password")
            confirm = st.text_input("Confirm password", type="password", key="create_confirm")
            submitted = st.form_submit_button("Create user", type="primary")
        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                ok, message = create_user(username, email, password, role="user")
                (st.success if ok else st.error)(message)

    users = list_users()
    if not users:
        st.info("No user accounts found.")
        return
    st.dataframe(users, use_container_width=True, hide_index=True)
    st.markdown("**Change account access**")
    manageable = [u for u in users if u["id"] != current_user["id"]]
    if manageable:
        labels = {f"{u['username']} ({u['role']}) — {'active' if u['is_active'] else 'inactive'}": u for u in manageable}
        selected_label = st.selectbox("Select account", list(labels))
        selected = labels[selected_label]
        desired = st.toggle("Account active", value=bool(selected["is_active"]), key=f"active_{selected['id']}")
        if desired != bool(selected["is_active"]):
            if st.button("Save account status"):
                ok, message = set_user_active(selected["id"], desired, current_user["id"])
                (st.success if ok else st.error)(message)
                if ok:
                    st.rerun()
    else:
        st.caption("No other accounts are available to manage.")
