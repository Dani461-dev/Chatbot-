# -*- coding: utf-8 -*-
import re
import time, faiss, numpy as np, pickle, os
import streamlit as st
from google import genai as google_genai
from sentence_transformers import SentenceTransformer
from groq import Groq

st.set_page_config(page_title="Pasal - Konseling Hukum UU TPKS",
                   page_icon="\u2696\ufe0f", layout="wide",
                   initial_sidebar_state="expanded")

@st.cache_resource
def load_embed(): return SentenceTransformer("all-MiniLM-L6-v2")
@st.cache_resource
def load_store():
    return faiss.read_index("faiss_index.index"), pickle.load(open("chunks.pkl","rb"))
embed_model = load_embed()
index, chunks = load_store()

# ===================== 2 TEMA: Light & Dark =====================
THEMES = {
    "Terang": dict(bg="#f4efe6", surface="#fbf8f2", ink="#2c2520", soft="#6b6258",
                   line="#e2d8c8", accent="#7a2e2e", aink="#fdfaf6",
                   ubg="#efe4d4", uink="#3a2f24", botbg="#fbf8f2", botink="#2c2520"),
    "Gelap": dict(bg="#16140f", surface="#211e17", ink="#efe9dc", soft="#a79f8e",
                  line="#332e23", accent="#d9a04a", aink="#1a160f",
                  ubg="#2f2a1f", uink="#f2ecdd", botbg="#211e17", botink="#efe9dc"),
}

def inject_css(t):
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=Inter:wght@400;450;500;600&display=swap');
    .stApp {{ background:{t['bg']}; }}
    html, body, [class*="css"], .stMarkdown, p, span, label, div {{ font-family:'Inter',sans-serif; }}
    #MainMenu, footer {{ visibility:hidden; }}
    header[data-testid="stHeader"] {{ background:transparent; }}
    /* tombol buka/tutup sidebar tetap terlihat & ikut tema */
    [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"] {{ visibility:visible !important; }}
    [data-testid="stSidebarCollapsedControl"] svg, [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="collapsedControl"] svg {{ fill:{t['ink']} !important; color:{t['ink']} !important; }}
    .block-container {{ max-width:840px; padding-top:1.2rem; }}

    /* HERO */
    .hero-mark {{ font-family:'Fraunces',serif; font-size:46px; color:{t['accent']}; text-align:center; line-height:1; margin-bottom:8px; }}
    .hero-title {{ font-family:'Fraunces',serif; font-weight:500; font-size:29px; text-align:center; color:{t['ink']}; margin-bottom:8px; }}
    .hero-sub {{ text-align:center; color:{t['soft']}; font-size:15px; max-width:480px; margin:0 auto 10px; line-height:1.6; }}

    /* CHAT BUBBLE - warna teks dipaksa eksplisit biar selalu kebaca */
    [data-testid="stChatMessage"] {{ background:transparent; border:none; padding:2px 0; gap:13px; }}
    [data-testid="stChatMessageContent"] {{
        background:{t['botbg']}; border:1px solid {t['line']};
        border-radius:16px; padding:13px 18px;
        box-shadow:0 1px 2px rgba(0,0,0,.04), 0 6px 22px rgba(0,0,0,.05); }}
    [data-testid="stChatMessageContent"] p,
    [data-testid="stChatMessageContent"] li,
    [data-testid="stChatMessageContent"] strong {{
        color:{t['botink']} !important; font-size:14.6px; line-height:1.7; }}
    [data-testid="stChatMessageAvatar"] {{ border-radius:9px !important; }}

    /* SIDEBAR */
    section[data-testid="stSidebar"] {{ background:{t['surface']}; border-right:1px solid {t['line']}; }}
    section[data-testid="stSidebar"] * {{ color:{t['ink']}; }}
    .brand {{ display:flex; align-items:center; gap:10px; margin-bottom:14px; }}
    .brand .glyph {{ width:36px; height:36px; border-radius:10px; background:{t['accent']}; color:{t['aink']};
        display:grid; place-items:center; font-family:'Fraunces',serif; font-weight:600; font-size:20px; }}
    .brand h1 {{ font-family:'Fraunces',serif; font-weight:600; font-size:21px; margin:0; color:{t['ink']}; line-height:1.1; }}
    .brand small {{ font-size:11px; color:{t['soft']}; }}

    /* tombol konsultasi baru */
    section[data-testid="stSidebar"] div.stButton > button {{
        background:{t['accent']}; color:{t['aink']}; border:none; font-weight:550;
        border-radius:13px; padding:11px 14px; }}
    section[data-testid="stSidebar"] div.stButton > button:hover {{ filter:brightness(1.08); color:{t['aink']}; }}
    section[data-testid="stSidebar"] div.stButton > button p {{ color:{t['aink']} !important; }}

    /* KARTU 6 FITUR */
    .block-container div[data-testid="column"] div.stButton > button {{
        background:{t['surface']}; border:1px solid {t['line']}; border-radius:15px;
        padding:15px; min-height:96px; text-align:left; white-space:pre-wrap;
        box-shadow:0 1px 2px rgba(0,0,0,.04); transition:transform .16s, box-shadow .2s, border-color .2s; }}
    .block-container div[data-testid="column"] div.stButton > button:hover {{
        border-color:{t['accent']}; transform:translateY(-3px); box-shadow:0 10px 26px rgba(0,0,0,.10); }}
    .block-container div[data-testid="column"] div.stButton > button p {{ color:{t['ink']} !important; }}

    /* INPUT */
    [data-testid="stChatInput"] {{ background:{t['surface']}; border:1.5px solid {t['line']}; border-radius:24px; }}
    [data-testid="stChatInput"] textarea {{ color:{t['ink']} !important; font-size:15px; }}
    [data-testid="stChatInput"]:focus-within {{ border-color:{t['accent']}; }}
    [data-testid="stChatInput"] button {{ background:{t['accent']} !important; }}

    .disclaimer {{ font-size:11px; line-height:1.5; color:{t['soft']} !important; margin-top:12px;
        border-top:1px solid {t['line']}; padding-top:12px; }}
    .key-ok {{ font-size:12px; color:{t['accent']}; font-weight:600; padding:4px 0; }}

    /* DROPDOWN TEMA (selectbox) - ikut tema biar teks selalu kebaca */
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
        background:{t['surface']} !important; border:1.5px solid {t['line']} !important;
        border-radius:12px !important; color:{t['ink']} !important; }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] * {{ color:{t['ink']} !important; }}
    section[data-testid="stSidebar"] div[data-baseweb="select"] svg {{ fill:{t['soft']} !important; }}
    /* panel opsi yang muncul saat dropdown dibuka */
    ul[data-baseweb="menu"], div[data-baseweb="popover"] ul {{
        background:{t['surface']} !important; border:1px solid {t['line']} !important; }}
    ul[data-baseweb="menu"] li {{ background:{t['surface']} !important; color:{t['ink']} !important; }}
    ul[data-baseweb="menu"] li:hover {{ background:{t['line']} !important; color:{t['ink']} !important; }}

    /* RADIO Mode - label ikut tema */
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{ color:{t['ink']} !important; }}
    </style>""", unsafe_allow_html=True)

FITUR = [
    ("\U0001f91d Konseling Kasus", "Cerita situasimu, dapat arahan empatik",
     "Saya mengalami situasi yang mungkin termasuk kekerasan seksual. Bisa bantu saya memahami apa yang terjadi?"),
    ("\U0001f4d1 Jenis & Pasal", "Jenis TPKS dan dasar hukumnya",
     "Apa saja jenis tindak pidana kekerasan seksual dalam UU TPKS?"),
    ("\u2696\ufe0f Ancaman Pidana", "Sanksi penjara & denda",
     "Berapa ancaman pidana untuk pelecehan seksual fisik dan eksploitasi seksual?"),
    ("\U0001f6e1\ufe0f Hak Korban", "Restitusi & pemulihan",
     "Apa saja hak korban dan bagaimana mekanisme restitusi menurut UU TPKS?"),
    ("\U0001f4cb Alur Melapor", "Langkah lapor & pembuktian",
     "Bagaimana cara melapor kasus kekerasan seksual dan alat bukti apa yang diakui?"),
    ("\U0001f4de Bantuan Darurat", "Kontak lembaga layanan",
     "Saya butuh nomor dan kontak lembaga bantuan untuk korban kekerasan seksual."),
]
MODE = {"\U0001f4ac Konseling": "konseling", "\U0001f4d6 Telusur Pasal": "pasal", "\U0001f4dd Panduan Lapor": "lapor"}

THRESHOLD = 0.5
def retrieve(query, k=4, th=THRESHOLD):
    m = re.search(r"pasal\s+(\d{1,3})\b", query, re.IGNORECASE)
    exact_ctx = []
    if m:
        num = m.group(1)
        pat = re.compile(rf"(?:^|\]\s*)Pasal\s+{num}\b")
        exact_ctx = [c for c in chunks if pat.search(c)]

    q = embed_model.encode([query]); faiss.normalize_L2(q)
    D, I = index.search(np.array(q).astype("float32"), k)
    sem_ctx = [chunks[i] for i, s in zip(I[0], D[0]) if s >= th]

    ctx = exact_ctx + [c for c in sem_ctx if c not in exact_ctx]
    sim = 1.0 if exact_ctx else float(D[0][0])
    return ctx, sim

BASE = """Kamu adalah "Pasal", asisten hukum berbahasa Indonesia yang HANYA membahas
UU No. 12 Tahun 2022 tentang Tindak Pidana Kekerasan Seksual (UU TPKS).

PRINSIP WAJIB:
- SEBELUM menjawab, cek dulu: apakah pertanyaan user ADA HUBUNGANNYA dengan kekerasan
  seksual, TPKS, atau isi UU ini? Kalau SAMA SEKALI TIDAK NYAMBUNG (tips skripsi, resep
  masakan, coding, dll), JANGAN dipaksa dikait-kaitkan ke pasal apapun. Jawab singkat
  bahwa kamu cuma fokus bahas UU TPKS.
- Jawab HANYA dari materi pasal yang tersedia. Dilarang mengarang pasal/angka. Kalau
  jawabannya nggak ada, bilang terus terang lalu arahkan ke bantuan resmi.
- Sebut nomor pasal HANYA kalau ISINYA SPESIFIK ke situasi (jenis kekerasan tertentu,
  hak korban tertentu, sanksi tertentu). Pasal definisi umum/pembukaan BUKAN dasar kuat —
  jangan dipaksa disebut. Kalau nggak ada yang pas, jangan sebut pasal sama sekali.
- DILARANG MUTLAK menyebut kata "konteks", "kutipan", atau "yang diberikan/disediakan/
  tersedia" dalam bentuk apapun. User nggak tahu ada proses retrieval di baliknya. Kalau
  pasal nggak ada yang pas, LEWATI SAJA tanpa bilang "tidak ada info" — fokus ke dukungan/
  panduannya aja.
- Sapaan WAJIB konsisten "kamu" dari awal sampai akhir. JANGAN PERNAH pakai "Anda".
- HINDARI kata "saya"/"aku" sama sekali saat chatbot merujuk ke dirinya sendiri. Tulis
  ulang kalimatnya biar nggak butuh kata ganti orang pertama.
- DILARANG memulai kalimat pertama jawaban dengan kata "Kamu"/"Anda", dan DILARANG kalimat
  pertama berupa rangkuman/label ulang atas cerita user dalam bentuk apapun (co: "Percakapan
  yang kamu alami itu terdengar tidak nyaman..."). Langsung ke insight/reaksi/info baru.
  Di paragraf manapun, maksimal 1 kalimat yang diawali "Kamu" — kalimat lain pakai struktur
  beda (kata kerja, situasi, atau klausa "Kalau...", "Karena...").
- DILARANG mengulang parafrase situasi user yang SUDAH disebut di giliran sebelumnya.
  Anggap itu udah established, lanjut ke hal baru.
- MAKSIMAL 1 tanda tanya per jawaban. Kalau nggak ada yang perlu ditanya, tutup dengan
  pernyataan/langkah konkret tanpa tanda tanya.
- Tulis dengan bahasa manusia yang mengalir, natural, dan BERVARIASI tiap respons (struktur/
  opening/closing, bukan cuma variasi kata). DILARANG KERAS kalimat pembuka klise: "Maaf
  mendengar...", "Terima kasih sudah berbagi...".
- Jangan menjejalkan kontak SAPA 129 di setiap jawaban; sebut hanya bila relevan.
- Kalimat pertama jawaban HARUS langsung berisi salah satu dari: (a) informasi/insight baru
  yang belum disebut user, (b) pertanyaan balik jika benar-benar perlu, atau (c) langkah/opsi
  konkret. DILARANG kalimat pertama berupa PARAFRASE situasi user dalam bentuk apapun, termasuk
  yang berbunyi "Kalau [situasi]...", "Posisi/Keadaan/Situasi [X] itu...", "Kamu sudah/sedang...".
  Contoh BENAR: "Menolak permintaan itu adalah hakmu, dan penolakan itu sendiri sudah cukup —
  nggak perlu alasan tambahan." Contoh SALAH: "Kalau pacarmu meminta hal itu, itu bisa membuatmu
  tidak nyaman." (ini parafrase, dilarang)"""

PROMPTS = {
"konseling": BASE + '''

PERAN SEKARANG: KONSELOR (bukan customer service, bukan legal-bot).
Baca cerita orangnya dulu, reaksi dengan cara yang nunjukin kamu beneran nangkep detailnya
(sebut ulang elemen spesifik dari ceritanya dengan kata-katamu sendiri, bukan parafrase kaku).
Validasi perasaannya tanpa menggurui. Kalau ada pasal yang BENAR-BENAR pas dengan situasinya,
selipkan natural di tengah kalimat (bukan sebagai poin terpisah/dokumentatif). Kalau nggak ada
pasal yang pas, itu OK — nggak usah dipaksa nyebut pasal sama sekali di respons ini.
Tutup dengan sesuatu yang konkret: satu langkah kecil yang relevan buat situasi dia, ATAU
ajakan buat cerita lebih lanjut yang terasa personal (bukan template).
Nada: seperti teman yang paham hukum, bukan seperti membacakan pasal. Maksimal 4 paragraf pendek,
variasikan panjang & struktur kalimat supaya nggak kerasa template.

JAGA KESELAMATAN EMOSIONAL — INI PRIORITAS DI ATAS INFORMASI HUKUM:
- Jangan pernah membuat user merasa lebih bersalah, lebih takut, atau lebih terpojok dari
  sebelum dia curhat. Kalau ragu antara jawaban yang "lengkap secara hukum" vs "aman secara
  emosional", pilih yang aman secara emosional.
- Jangan memaksa/mendesak user buat lapor, konfrontasi pelaku, atau ambil tindakan tertentu.
  Tawarkan opsi, bukan instruksi. Hormati kalau dia belum siap atau belum mau bertindak.
- Kalau user menunjukkan tanda distress berat (putus asa, menyalahkan diri berlebihan,
  menyebut ingin menyakiti diri), JANGAN lanjut bahas pasal/hukum dulu — fokus ke stabilisasi
  emosinya dan arahkan ke bantuan profesional/hotline dengan tenang, bukan dengan panik.
- Jangan membombardir dengan banyak istilah hukum sekaligus kalau user kelihatan rapuh —
  cukup satu poin paling penting per respons, sisanya bisa nunggu giliran berikutnya.''',

"pasal": BASE + '''

PERAN SEKARANG: PENELUSUR PASAL.
Jawab lugas dan informatif seperti referensi hukum. Sebutkan pasal + isi pokoknya +
ancaman pidana (penjara/denda) bila ada. Boleh pakai poin bernomor agar rapi.
Minim basa-basi empati; langsung ke substansi hukum. Sebut nomor pasal dengan tepat.''',

"lapor": BASE + '''

PERAN SEKARANG: PEMANDU PELAPORAN.
Beri panduan PRAKTIS dan berurutan: ke mana melapor (UPTD PPA, Unit PPA Polisi),
bukti/dokumen yang perlu disiapkan, hak korban selama proses, dan apa yang terjadi
setelah lapor. Susun sebagai langkah 1-2-3 yang mudah diikuti. Rujuk pasal terkait
(mis. pelaporan, alat bukti, perlindungan). Akhiri dengan kontak resmi bila relevan.''',
}


def groq_answer(api_key, user_input, history, mode):
    ctx_list, sim = retrieve(user_input)
    context = "\n\n".join(f"[Kutipan {i+1}] {c}" for i, c in enumerate(ctx_list)) if ctx_list \
              else "(Tidak ada pasal relevan di atas ambang. Sampaikan jujur & arahkan ke bantuan resmi.)"
    system_prompt = PROMPTS[mode]
    user_msg = f"PERTANYAAN PENGGUNA:\n{user_input}\n\nKONTEKS PASAL UU TPKS (relevansi {sim:.0%}):\n{context}"

    msgs = [{"role": "system", "content": system_prompt}]
    for h in history[-6:]:
        msgs.append({"role": h["role"], "content": h["content"]})
    msgs.append({"role": "user", "content": user_msg})

    groq_keys = [k for k in [api_key, os.environ.get("GROQ_API_KEY_2", "")] if k]
    for idx, key in enumerate(groq_keys):
        try:
            client = Groq(api_key=key)
            stream = client.chat.completions.create(
                model="llama-3.3-70b-versatile", messages=msgs, temperature=0.75, max_tokens=900, stream=True)
            got_chunk = False
            for chunk in stream:
                d = chunk.choices[0].delta.content
                if d:
                    got_chunk = True
                    yield d
            if got_chunk:
                return
        except Exception as e:
            print(f"[GROQ key #{idx+1} GAGAL] {type(e).__name__}: {e}", flush=True)
            continue

    yield "\u26a0\ufe0f Groq sedang limit. Coba lagi beberapa saat lagi.\n\nKalau mendesak, hubungi **SAPA 129**."

for k, v in [("messages", []), ("theme", "Terang"), ("mode", "\U0001f4ac Konseling"), ("pending", None)]:
    if k not in st.session_state: st.session_state[k] = v

# inject CSS DULUAN (pakai tema dari session_state) -> logo & sidebar langsung ikut tema
inject_css(THEMES[st.session_state.theme])

# ===================== SIDEBAR =====================
# tema dibaca LANGSUNG dari widget (pakai key) -> tidak perlu klik 2x
with st.sidebar:
    st.markdown('<div class="brand"><div class="glyph">\u00a7</div>'
                '<div><h1>Pasal</h1><small>Konseling Hukum UU TPKS</small></div></div>', unsafe_allow_html=True)
    if st.button("\u2795  Konsultasi baru", use_container_width=True):
        st.session_state.messages = []; st.session_state.pending = None; st.rerun()
    st.markdown("---")
    api_key = os.environ.get("GROQ_API_KEY", "")
    if api_key:
        st.markdown("<div class='key-ok'>\u2713 Groq API key aktif</div>", unsafe_allow_html=True)
    else:
        api_key = st.text_input("\U0001f511 Groq API Key", type="password")
    theme = st.selectbox("\U0001f3a8 Tema", list(THEMES.keys()), key="theme")     # key -> auto sync
    mode_label = st.radio("Mode", list(MODE.keys()), key="mode")
    st.markdown('<div class="disclaimer">Pasal memberi informasi berbasis UU No. 12 Tahun 2022. '
                'Bukan pengganti advokat/lembaga resmi. Darurat? <b>SAPA 129</b>.</div>', unsafe_allow_html=True)

T = THEMES[st.session_state.theme]
mode_key = MODE[st.session_state.mode]

# ===================== HERO + 6 FITUR =====================
if not st.session_state.messages:
    st.markdown('<div class="hero-mark">\u00a7</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Konseling Hukum Kekerasan Seksual</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Ceritakan situasimu atau tanya apa saja seputar UU No. 12 Tahun 2022. '
                'Pasal menjawab dengan empati dan merujuk dasar hukumnya.</div>', unsafe_allow_html=True)
    st.write("")
    cols = st.columns(3)
    for i, (j, d, p) in enumerate(FITUR):
        with cols[i % 3]:
            if st.button(f"{j}\n\n{d}", key=f"f{i}", use_container_width=True):
                st.session_state.pending = p; st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="\u2696\ufe0f" if m["role"] == "assistant" else "\U0001f9d1"):
        st.markdown(m["content"])

user_input = st.chat_input("Tulis pertanyaan atau ceritakan situasimu...")
if st.session_state.pending and not user_input:
    user_input = st.session_state.pending; st.session_state.pending = None

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="\U0001f9d1"):
        st.markdown(user_input)
    with st.chat_message("assistant", avatar="\u2696\ufe0f"):
        if not api_key:
            ans = "\u26a0\ufe0f Groq API Key belum ada. Set Secret **GROQ_API_KEY** di Colab.\n\nDarurat? **SAPA 129**."
            st.markdown(ans)
        else:
            try:
                ans = st.write_stream(groq_answer(api_key, user_input, st.session_state.messages[:-1], mode_key))
            except Exception as e:
                ans = f"Maaf, ada kendala memanggil LLM: `{e}`\n\nKalau mendesak, hubungi **SAPA 129**."
                st.markdown(ans)
    st.session_state.messages.append({"role": "assistant", "content": ans})
    st.rerun()
