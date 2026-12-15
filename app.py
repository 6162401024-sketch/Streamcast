"""StreamCast: aplikasi peramalan dan simulasi jumlah streaming harian.

Jalankan dengan:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="StreamCast", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

from views import analisis, common, dashboard, pemodelan, perbandingan, sim_state, simulator, tentang  # noqa: E402

ROUTES = {
    "Dashboard": dashboard.render,
    "Analisis Data Aktual": analisis.render,
    "Pemodelan dan Peramalan": pemodelan.render,
    "Simulator": simulator.render,
    "Perbandingan Model dan Skenario": perbandingan.render,
    "Tentang Aplikasi": tentang.render,
}


def sidebar() -> common.AppContext:
    with st.sidebar:
        st.markdown("## StreamCast")
        st.caption("Peramalan dan simulasi jumlah streaming harian")
        st.radio("Menu", common.MENU, key="p_menu", label_visibility="collapsed")
        st.divider()
        with st.expander("Sumber data"):
            st.file_uploader("Gunakan file Excel lain (.xlsx, sheet StreamCast)", type=["xlsx"], key="up_file")
        ctx = common.load_context()
        if ctx.ok:
            st.caption(f"Data aktif: {ctx.source_label}  \n{len(ctx.series)} observasi harian")
        else:
            st.error("Data aktual belum dapat diproses. Lihat halaman Dashboard untuk rinciannya.")
        st.caption("Proyek Analisis Deret Waktu")
    return ctx


def main() -> None:
    common.inject_css()
    common.ss_default("p_menu", common.MENU[0])
    sim_state.init_sim_state()
    common.persist_state()
    ctx = sidebar()
    ROUTES[st.session_state["p_menu"]](ctx)


main()
