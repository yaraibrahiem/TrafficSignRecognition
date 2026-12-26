import io

import streamlit as st

STATE_KEY = "shared_image"
IMAGE_TYPES = ["png", "jpg", "jpeg", "ppm", "bmp"]


def shared_uploader(key, label="Upload a traffic sign image", types=None):
    new_file = st.file_uploader(label, type=types or IMAGE_TYPES, key=key)
    if new_file is not None:
        st.session_state[STATE_KEY] = {
            "name": new_file.name,
            "bytes": new_file.getvalue(),
        }

    saved = st.session_state.get(STATE_KEY)
    if saved is None:
        return None

    if new_file is None:
        st.caption(
            f"Using the image you uploaded earlier: **{saved['name']}**. "
            "Upload another image above to replace it."
        )
        if st.button("Remove image", key=f"{key}_remove"):
            del st.session_state[STATE_KEY]
            st.rerun()

    shared = io.BytesIO(saved["bytes"])
    shared.name = saved["name"]
    return shared
