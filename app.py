"""Interface web du traducteur fon -> français (Gradio 6).

Lancement : python app.py, puis ouvrir http://127.0.0.1:7860
Mode sombre : suit le réglage du système ; bouton lune/soleil en haut à droite pour forcer l'un ou l'autre.
"""
import os
import re
import time
import traceback

import gradio as gr

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from src.translate import default_backend, translate_batch

BACKEND = default_backend()  # NLLB affiné s'il est présent dans models/, sinon BiLSTM
MODEL_LABEL = "NLLB-200 affiné" if BACKEND == "nllb" else "BiLSTM + attention"

MAX_CHARS = 1500
MAX_SENTENCES = 12

# Lettres et tons du fon absents des claviers français
FON_KEYS = ["ɖ", "ɔ", "ɛ", "Ɖ", "Ɔ", "Ɛ", "ɔ́", "ɔ̀", "ɛ́", "ɛ̀", "ǎ", "ě", "ǐ", "ǒ", "ǔ", "ɔ̌", "ɛ̌", "ɔ̂", "ɛ̂", "ŋ"]

EXAMPLES = [
    "Wǔ kú mi tàwùn.",
    "É nyí yaya ǎ.",
    "Yě ɖɔ gbɔn fíbì.",
    "Kajukwín gbákpé Europe kpódó États-Unis kpán bǐ mɛ̀ dín.",
    "Azɔ̌watɛ̀n è è hun lɛ́ɛ kàn azɔ̌ ɛnɛ̀.",
]


# ---------------------------------------------------------------------------
# Traduction
# ---------------------------------------------------------------------------

def split_sentences(text):
    """Le modèle a été entraîné sur des phrases isolées : on découpe le texte avant de traduire."""
    parts = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            parts.extend(p.strip() for p in re.split(r"(?<=[.!?…])\s+", line) if p.strip())
    return parts


def status(text, kind="info"):
    return f'<div class="status status-{kind}">{text}</div>'


def traduire(texte):
    if not texte or not texte.strip():
        return "", status("Saisissez une phrase en fon pour commencer.")
    if len(texte) > MAX_CHARS:
        return "", status(f"Texte trop long : {len(texte)} caractères (limite : {MAX_CHARS}).", "warn")

    sentences = split_sentences(texte)
    note = ""
    if len(sentences) > MAX_SENTENCES:
        sentences = sentences[:MAX_SENTENCES]
        note = f" · seules les {MAX_SENTENCES} premières phrases ont été traduites"

    t0 = time.time()
    try:
        results = translate_batch(sentences, "fon2fr", backend=BACKEND)
    except Exception:
        traceback.print_exc()
        return "", status("Une erreur est survenue pendant la traduction. Réessayez avec un texte plus court.", "error")

    n = len(sentences)
    duree = f"{time.time() - t0:.1f}".replace(".", ",")
    return " ".join(results), status(f"{n} phrase{'s' if n > 1 else ''} traduite{'s' if n > 1 else ''} en {duree} s{note}", "ok")


def compter(texte):
    n = len(texte or "")
    return f'<span class="{"over" if n > MAX_CHARS else ""}">{n} / {MAX_CHARS}</span>'


# ---------------------------------------------------------------------------
# Thème : mêmes couleurs que la première version (vert forêt, ocre, papier crème), décliné en sombre
# ---------------------------------------------------------------------------

theme = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#fbf5ea", c100="#f5e6c8", c200="#ecd09a", c300="#e3b96c", c400="#dca54c",
        c500="#d99a38", c600="#b87d25", c700="#8f601d", c800="#664415", c900="#3d290d", c950="#261a08",
    ),
    neutral_hue=gr.themes.Color(
        c50="#f7f3e9", c100="#efe9da", c200="#e6e0d3", c300="#d2cab8", c400="#a8a291",
        c500="#6b756f", c600="#4f5a54", c700="#33403a", c800="#1f2b26", c900="#16211d", c950="#0e1714",
    ),
    font=[gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont("Noto Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#f7f3e9",
    body_background_fill_dark="#0e1714",
    body_text_color="#173f35",
    body_text_color_dark="#ece6d8",
    body_text_color_subdued="#6b756f",
    body_text_color_subdued_dark="#9aa59f",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#16211d",
    background_fill_secondary="#fbf9f3",
    background_fill_secondary_dark="#1b2823",
    block_background_fill="#ffffff",
    block_background_fill_dark="#16211d",
    block_border_color="#e6e0d3",
    block_border_color_dark="#2a3832",
    block_label_text_color="#6b756f",
    block_label_text_color_dark="#9aa59f",
    border_color_primary="#e6e0d3",
    border_color_primary_dark="#2a3832",
    input_background_fill="#fffdf8",
    input_background_fill_dark="#121c18",
    input_border_color="#e6e0d3",
    input_border_color_dark="#2a3832",
    input_border_color_focus="#d99a38",
    input_border_color_focus_dark="#e8ae55",
    button_primary_background_fill="#173f35",
    button_primary_background_fill_dark="#e8ae55",
    button_primary_background_fill_hover="#1f5446",
    button_primary_background_fill_hover_dark="#f0c27a",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#10201b",
    button_primary_border_color="#173f35",
    button_primary_border_color_dark="#e8ae55",
    button_secondary_background_fill="transparent",
    button_secondary_background_fill_dark="transparent",
    button_secondary_background_fill_hover="#efe9da",
    button_secondary_background_fill_hover_dark="#22312b",
    button_secondary_text_color="#173f35",
    button_secondary_text_color_dark="#ece6d8",
    button_secondary_border_color="#d2cab8",
    button_secondary_border_color_dark="#33403a",
    color_accent_soft="#f5e6c8",
    color_accent_soft_dark="#2b2617",
    link_text_color="#b87d25",
    link_text_color_dark="#e8ae55",
    button_border_width="1px",
    block_shadow="none",
    block_shadow_dark="none",
)

CSS = """
:root {
  --ink: #173f35; --muted: #6b756f; --line: #e6e0d3; --paper: #f7f3e9; --card: #ffffff;
  --accent: #d99a38; --accent-ink: #8f601d; --accent-soft: #f5e6c8;
  --ok: #2f7d5b; --warn: #a86a12; --error: #b3412e;
  --card-shadow: 0 1px 2px rgba(23,63,53,.06), 0 10px 30px rgba(23,63,53,.07);
  --field: #fffdf8;
}
.dark {
  --ink: #ece6d8; --muted: #9aa59f; --line: #2a3832; --paper: #0e1714; --card: #16211d;
  --accent: #e8ae55; --accent-ink: #f0c27a; --accent-soft: #2b2617;
  --ok: #6cc49a; --warn: #e8ae55; --error: #ef8a74;
  --card-shadow: 0 1px 2px rgba(0,0,0,.4), 0 10px 30px rgba(0,0,0,.35);
  --field: #111b17;
}

.gradio-container { max-width: 1080px !important; width: 100% !important; min-width: 0 !important;
  box-sizing: border-box !important; margin: 0 auto !important; padding: 0 16px !important; }
.gradio-container .main, .gradio-container .app { min-width: 0 !important; max-width: 100% !important; padding-left: 0 !important; padding-right: 0 !important; }
#about .table-wrap, #about table { border: 0 !important; overflow-x: auto; }
footer { display: none !important; }

/* En-tête */
#hero { padding: 40px 0 22px; position: relative; }
#hero .eyebrow { display: inline-flex; gap: 8px; align-items: center; font-size: 13px; font-weight: 600;
  letter-spacing: .08em; text-transform: uppercase; color: var(--accent-ink); }
#hero .eyebrow .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); }
#hero h1 { font-family: 'Fraunces', Georgia, serif; font-weight: 600; font-size: clamp(32px, 5vw, 48px);
  line-height: 1.05; margin: 12px 0 10px; color: var(--ink); letter-spacing: -.01em; }
#hero h1 em { font-style: italic; color: var(--accent-ink); }
#hero p { margin: 0; max-width: 620px; color: var(--muted); font-size: 16px; line-height: 1.55; }
#hero .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
#hero .badge { font-size: 12.5px; padding: 5px 11px; border-radius: 999px; border: 1px solid var(--line);
  background: var(--card); color: var(--muted); }
#hero .badge b { color: var(--ink); font-weight: 600; }
#theme-toggle { position: absolute; top: 40px; right: 0; width: 40px; height: 40px; border-radius: 50%;
  border: 1px solid var(--line); background: var(--card); color: var(--ink); cursor: pointer;
  display: grid; place-items: center; font-size: 18px; transition: transform .2s; }
#theme-toggle:hover { transform: rotate(-15deg); border-color: var(--accent); }
#theme-toggle .sun { display: none; } .dark #theme-toggle .sun { display: inline; } .dark #theme-toggle .moon { display: none; }

/* Carte de traduction */
#translator { gap: 0 !important; border: 1px solid var(--line); border-radius: 20px; overflow: hidden;
  background: var(--card); box-shadow: var(--card-shadow); }
#translator > .column { padding: 18px 20px 16px; gap: 10px; justify-content: flex-start; }
#translator > .column > * { flex-grow: 0 !important; }
#translator > .column + .column { border-left: 1px solid var(--line); background: var(--background-fill-secondary); }
@media (max-width: 760px) { #translator > .column + .column { border-left: 0; border-top: 1px solid var(--line); } }
.lang-head { display: flex; align-items: baseline; justify-content: space-between; }
.lang-head .lang { font-family: 'Fraunces', Georgia, serif; font-size: 20px; font-weight: 600; color: var(--ink); }
.lang-head .code { font-size: 12px; color: var(--muted); letter-spacing: .06em; text-transform: uppercase; }
#translator .form { background: transparent !important; border: 0 !important; box-shadow: none !important; }
#src, #out { border: 0 !important; background: transparent !important; padding: 0 !important; }
#src textarea, #out textarea { font-size: 18px !important; line-height: 1.6 !important; min-height: 190px;
  font-family: 'Noto Sans', 'Inter', system-ui, sans-serif !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; border-radius: 14px !important; box-shadow: none !important;
  background: var(--field) !important; padding: 12px 14px !important; resize: vertical; transition: border-color .15s; }
#src textarea:focus { border-color: var(--accent) !important; outline: none !important;
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--accent) 18%, transparent) !important; }
#out textarea { background: transparent !important; border-style: dashed !important; }
#out textarea:not(:placeholder-shown) { border-style: solid !important; background: var(--field) !important; }
#src textarea::placeholder, #out textarea::placeholder { color: var(--muted) !important; opacity: .75; }

/* Clavier fon */
#fon-keys { gap: 6px !important; flex-wrap: wrap !important; }
#fon-keys button { min-width: 38px !important; max-width: 46px; height: 34px; padding: 0 !important; flex: 0 0 auto !important;
  font-family: 'Noto Sans', system-ui, sans-serif !important; font-size: 17px !important; border-radius: 9px !important; }
.keys-label { font-size: 12px; color: var(--muted); margin-bottom: -2px; }

#actions { gap: 10px !important; align-items: center; }
#actions { flex-wrap: nowrap !important; }
#actions > *, #actions button { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
#translate-btn { padding: 0 22px !important; font-weight: 600 !important; height: 42px; }
#counter { margin-left: auto !important; font-size: 12.5px; color: var(--muted); text-align: right;
  white-space: nowrap; min-width: 0 !important; flex: 0 0 auto !important; }
@media (max-width: 760px) { #hero { padding-right: 52px; } #hero .badges { margin-right: -52px; } }
#counter .over { color: var(--error); font-weight: 600; }
.hint { font-size: 12px; color: var(--muted); }
kbd { font-family: inherit; font-size: 11px; padding: 1px 6px; border-radius: 5px; border: 1px solid var(--line);
  background: var(--card); color: var(--ink); }

.status { font-size: 13px; padding: 8px 12px; border-radius: 10px; border: 1px solid var(--line); color: var(--muted); }
.status-ok { color: var(--ok); border-color: color-mix(in srgb, var(--ok) 35%, transparent);
  background: color-mix(in srgb, var(--ok) 8%, transparent); }
.status-warn { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 40%, transparent);
  background: color-mix(in srgb, var(--warn) 10%, transparent); }
.status-error { color: var(--error); border-color: color-mix(in srgb, var(--error) 40%, transparent);
  background: color-mix(in srgb, var(--error) 8%, transparent); }

/* Exemples */
.section-title { font-family: 'Fraunces', Georgia, serif; font-size: 22px; font-weight: 600; color: var(--ink); margin: 34px 0 4px; }
.section-sub { color: var(--muted); font-size: 14px; margin: 0 0 12px; }
#examples { gap: 8px !important; flex-wrap: wrap !important; }
#examples button { flex: 0 1 auto !important; min-width: 0 !important; border-radius: 999px !important;
  font-family: 'Noto Sans', system-ui, sans-serif !important; font-weight: 400 !important; padding: 6px 14px !important;
  font-size: 14.5px !important; white-space: normal; text-align: left; }
#examples button:hover { border-color: var(--accent) !important; }

/* À propos */
#about { margin-top: 30px; border-radius: 16px !important; }
#about table { width: 100%; border-collapse: collapse; font-size: 14px; margin: 6px 0 12px; border: 0 !important; }
#about th, #about td { padding: 9px 10px; border: 0 !important; border-bottom: 1px solid var(--line) !important;
  text-align: left; background: transparent !important; color: var(--ink); }
#about th { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); font-weight: 600; }
#about td.num, #about th.num { text-align: right; font-variant-numeric: tabular-nums; }
#about tr.best td { color: var(--accent-ink); font-weight: 600; }
#about p, #about li { color: var(--muted); font-size: 14px; line-height: 1.6; }
#about strong { color: var(--ink); }

#foot { text-align: center; color: var(--muted); font-size: 13px; padding: 36px 0 28px; }
#foot .rule { width: 56px; height: 3px; border-radius: 3px; background: var(--accent); margin: 0 auto 14px; }
"""

# Fraunces pour les titres (chargée ici : le thème ne charge que les polices de texte)
HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,600;1,9..144,600&display=swap">
<script>
  // Gradio choisit le thème avec le paramètre d'URL ?__theme=light|dark, sinon il suit le système.
  // Le bouton lune / soleil mémorise le choix et recharge la page avec ce paramètre.
  (function () {
    try {
      var u = new URL(location.href), t = localStorage.getItem('fonfr-theme');
      if (t && !u.searchParams.get('__theme')) { u.searchParams.set('__theme', t); location.replace(u.toString()); }
    } catch (e) {}
  })();
  function fonfrToggleTheme() {
    var next = document.body.classList.contains('dark') ? 'light' : 'dark';
    try { localStorage.setItem('fonfr-theme', next); } catch (e) {}
    var u = new URL(location.href); u.searchParams.set('__theme', next); location.href = u.toString();
  }
  // Ctrl+Entrée (ou Cmd+Entrée) pour traduire
  document.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && e.target.closest && e.target.closest('#src')) {
      e.preventDefault();
      var b = document.querySelector('#translate-btn'); if (b) b.click();
    }
  });
</script>
"""

HERO = f"""
<div id="hero">
  <button id="theme-toggle" onclick="fonfrToggleTheme()" title="Basculer clair / sombre" aria-label="Basculer clair / sombre">
    <span class="moon">☾</span><span class="sun">☀</span>
  </button>
  <div class="eyebrow"><span class="dot"></span>Fɔngbè → Français</div>
  <h1>Traduire le <em>fon</em>,<br>une phrase à la fois.</h1>
  <p>Un modèle de traduction automatique du fon, langue parlée par plusieurs millions de personnes au Bénin,
     vers le français. Entraîné sur le corpus MAFAND.</p>
  <div class="badges">
    <span class="badge">Modèle <b>{MODEL_LABEL}</b></span>
    <span class="badge">BLEU <b>10,9</b> · chrF++ <b>31,2</b></span>
    <span class="badge">Test officiel MAFAND · <b>1 579</b> phrases</span>
  </div>
</div>
"""

ABOUT = """
<p>Scores sur le test officiel MAFAND fr-fon (1 579 phrases), calculés avec SacreBLEU. Plus c'est haut, mieux c'est.</p>
<table>
  <thead><tr><th>Modèle</th><th class="num">BLEU</th><th class="num">chrF++</th></tr></thead>
  <tbody>
    <tr><td>BiLSTM + attention, entraîné de zéro</td><td class="num">0,69</td><td class="num">15,43</td></tr>
    <tr><td>NLLB-200 600M, sans affinage</td><td class="num">6,17</td><td class="num">24,33</td></tr>
    <tr><td>NLLB-200 600M, affiné sur MAFAND</td><td class="num">9,26</td><td class="num">29,38</td></tr>
    <tr class="best"><td>NLLB-200 600M, affiné sur MAFAND + FFR Daily Dialogues</td><td class="num">10,87</td><td class="num">31,18</td></tr>
  </tbody>
</table>
<p><strong>À savoir.</strong> Le modèle a appris sur environ 34 000 exemples (MAFAND, surtout de la presse, et des dialogues du quotidien).
Les traductions restent approximatives : elles retrouvent souvent le thème et une partie du sens, rarement la phrase exacte.
Ne vous y fiez pas pour un usage important.</p>
<p><strong>Conseils.</strong> Écrivez le fon avec ses lettres propres (ɖ, ɔ, ɛ) et, si possible, ses tons : le clavier
sous la zone de saisie les insère à l'endroit du curseur. Le texte est découpé en phrases, traduites une à une.</p>
"""


def insert_js(ch):
    """Insère un caractère à la position du curseur dans la zone de saisie (côté navigateur)."""
    return f"""(t) => {{
      const ta = document.querySelector('#src textarea'); t = t || '';
      const s = ta ? ta.selectionStart : t.length, e = ta ? ta.selectionEnd : t.length;
      const v = t.slice(0, s) + {ch!r} + t.slice(e);
      if (ta) setTimeout(() => {{ ta.focus(); ta.setSelectionRange(s + {len(ch)}, s + {len(ch)}); }}, 0);
      return v;
    }}"""


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

with gr.Blocks(title="Traducteur fon - français") as demo:
    gr.HTML(HERO)

    with gr.Row(elem_id="translator", equal_height=True):
        with gr.Column():
            gr.HTML('<div class="lang-head"><span class="lang">Fon</span><span class="code">fon</span></div>')
            src = gr.Textbox(
                elem_id="src", show_label=False, lines=7, max_lines=16,
                placeholder="Écrivez ou collez un texte en fon…  ex. : Wǔ kú mi tàwùn.",
            )
            gr.HTML('<div class="keys-label">Lettres du fon</div>')
            with gr.Row(elem_id="fon-keys"):
                key_buttons = [(gr.Button(k, size="sm", variant="secondary"), k) for k in FON_KEYS]
            with gr.Row(elem_id="actions"):
                btn = gr.Button("Traduire", variant="primary", elem_id="translate-btn")
                clear = gr.Button("Effacer", variant="secondary")
                counter = gr.HTML(compter(""), elem_id="counter")

        with gr.Column():
            gr.HTML('<div class="lang-head"><span class="lang">Français</span><span class="code">fra</span></div>')
            out = gr.Textbox(
                elem_id="out", show_label=False, lines=7, max_lines=16, interactive=False,
                placeholder="La traduction apparaîtra ici.", buttons=["copy"],
            )
            info = gr.HTML(status('Appuyez sur « Traduire » ou <kbd>Ctrl</kbd> + <kbd>Entrée</kbd>.'))

    gr.HTML('<div class="section-title">Essayer avec un exemple</div>'
            '<p class="section-sub">Phrases tirées du corpus MAFAND. Cliquez pour les traduire.</p>')
    with gr.Row(elem_id="examples"):
        example_buttons = [(gr.Button(e, size="sm", variant="secondary"), e) for e in EXAMPLES]

    with gr.Accordion("À propos du modèle", open=False, elem_id="about"):
        gr.HTML(ABOUT)

    gr.HTML("""<div id="foot"><div class="rule"></div>
      Projet de hackathon en traitement automatique du langage naturel · fon → français<br>
      Données : MAFAND-MT (Adelani et al., 2022)</div>""")

    # Événements
    btn.click(traduire, inputs=src, outputs=[out, info])
    src.change(compter, inputs=src, outputs=counter, show_progress="hidden", queue=False)
    clear.click(lambda: ("", "", status("Saisissez une phrase en fon pour commencer."), compter("")),
                outputs=[src, out, info, counter], queue=False)
    for b, k in key_buttons:
        b.click(None, inputs=src, outputs=src, js=insert_js(k))
    for b, e in example_buttons:
        b.click(lambda e=e: e, outputs=src, queue=False).then(traduire, inputs=src, outputs=[out, info])


# Charge le modèle au démarrage pour que le premier clic ne soit pas lent
try:
    translate_batch(["Wǔ kú mi tàwùn."], "fon2fr", backend=BACKEND)
    print(f"Modèle chargé ({MODEL_LABEL}).")
except Exception:
    traceback.print_exc()
    print(f"ATTENTION : le modèle {BACKEND} n'a pas pu être chargé. Voir la section « Poids du modèle » du README.")


if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS, head=HEAD)
